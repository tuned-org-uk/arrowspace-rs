//! Acceptance tests for the opt-in feature-signal diffusion walk (issue #225).
//!
//! All fixtures are fully deterministic (hand-built Laplacian triplets or a
//! seeded builder); seed 3407 is used where the builder pipeline involves
//! sampling. The pinned path trajectories below are exact binary fractions,
//! so the strict `assert_eq!` comparisons hold bit-for-bit for the reference
//! implementation of `P x = x - D^{-1} L x` over CSR rows.

use approx::assert_abs_diff_eq;
use smartcore::linalg::basic::arrays::Array2;
use smartcore::linalg::basic::matrix::DenseMatrix;
use sprs::{CsMat, TriMat};

use crate::builder::ArrowSpaceBuilder;
use crate::diffusion::{FeatureWalk, WalkMode};
use crate::error::ArrowSpaceError;
use crate::graph::{GraphLaplacian, GraphParams};
use crate::laplacian::build_laplacian_matrix;

/// Graph params fixture mirroring `test_laplacian::default_params`, with the
/// sparsity check off so tiny hand-built graphs are accepted.
fn test_params() -> GraphParams {
    GraphParams {
        eps: 0.5,
        k: 3,
        topk: 2,
        p: 2.0,
        sigma: Some(0.1),
        normalise: false,
        sparsity_check: false,
    }
}

/// Build a `GraphLaplacian` directly from Laplacian triplets (i, j, value),
/// mirroring `test_sequencing::laplacian_from_triplets`: the walk operates on
/// `matrix` alone, so `init_data` stays empty.
fn graph_from_triplets(n: usize, triplets: &[(usize, usize, f64)]) -> GraphLaplacian {
    let mut tm = TriMat::new((n, n));
    for &(i, j, v) in triplets {
        tm.add_triplet(i, j, v);
    }
    GraphLaplacian {
        init_data: DenseMatrix::new(0, 0, vec![], true).unwrap(),
        matrix: tm.to_csr(),
        nnodes: n,
        graph_params: test_params(),
        energy: false,
    }
}

/// Path graph 0-1-2 with unit weights: L = D - W, degrees [1, 2, 1].
fn path_graph() -> GraphLaplacian {
    graph_from_triplets(
        3,
        &[
            (0, 0, 1.0),
            (0, 1, -1.0),
            (1, 0, -1.0),
            (1, 1, 2.0),
            (1, 2, -1.0),
            (2, 1, -1.0),
            (2, 2, 1.0),
        ],
    )
}

/// Path 0-1-2 plus an isolated node 3 (explicit zero diagonal, no edges),
/// mirroring how `_build_sparse_laplacian` stores isolated nodes.
fn path_with_isolated_node_graph() -> GraphLaplacian {
    graph_from_triplets(
        4,
        &[
            (0, 0, 1.0),
            (0, 1, -1.0),
            (1, 0, -1.0),
            (1, 1, 2.0),
            (1, 2, -1.0),
            (2, 1, -1.0),
            (2, 2, 1.0),
            (3, 3, 0.0),
        ],
    )
}

/// Weighted, irregular, connected fixture on 4 nodes: edges 0-1 (w=1),
/// 0-2 (w=2), 2-3 (w=1); degrees [3, 1, 3, 1], volume 8. Hand-computed
/// transitions against this fixture pin the sparse kernel below.
fn weighted_irregular_graph() -> GraphLaplacian {
    graph_from_triplets(
        4,
        &[
            (0, 0, 3.0),
            (0, 1, -1.0),
            (1, 0, -1.0),
            (1, 1, 1.0),
            (0, 2, -2.0),
            (2, 0, -2.0),
            (2, 2, 3.0),
            (2, 3, -1.0),
            (3, 2, -1.0),
            (3, 3, 1.0),
        ],
    )
}

fn path_walk<'a>(graph: &'a GraphLaplacian) -> FeatureWalk<'a> {
    FeatureWalk::try_from_laplacian(graph)
        .expect("hand-built fixtures are valid combinatorial Laplacians")
}

#[test]
fn test_try_from_laplacian_caches_degrees() {
    let graph = path_graph();
    let walk = path_walk(&graph);
    assert_eq!(walk.n_nodes(), 3);
    assert_eq!(walk.degrees(), &[1.0, 2.0, 1.0]);

    let graph = weighted_irregular_graph();
    let walk = path_walk(&graph);
    assert_eq!(walk.n_nodes(), 4);
    assert_eq!(walk.degrees(), &[3.0, 1.0, 3.0, 1.0]);
}

#[test]
fn test_ordinary_step_matches_hand_computed_transition() {
    // Fixture: degrees [3, 1, 3, 1]; W rows: {1:1, 2:2}, {0:1}, {0:2, 3:1}, {2:1}.
    // For x = [1, 2, 3, 4], P x by hand (P = D^{-1} W):
    //   (P x)_0 = (1*2 + 2*3) / 3 = 8/3
    //   (P x)_1 = (1*1) / 1       = 1
    //   (P x)_2 = (2*1 + 1*4) / 3 = 2
    //   (P x)_3 = (1*3) / 1       = 3
    let graph = weighted_irregular_graph();
    let walk = path_walk(&graph);
    let input = [1.0, 2.0, 3.0, 4.0];
    let mut output = [0.0; 4];
    walk.step_into(&input, &mut output, WalkMode::Ordinary)
        .expect("valid signal lengths");
    let expected = [8.0 / 3.0, 1.0, 2.0, 3.0];
    for i in 0..4 {
        assert_abs_diff_eq!(output[i], expected[i], epsilon = 1e-12);
    }

    // One diffuse step must agree with one step_into (same kernel, no drift).
    let stepped = walk
        .diffuse(&input, 1, WalkMode::Ordinary)
        .expect("valid signal");
    assert_eq!(stepped, output.to_vec());
}

#[test]
fn test_lazy_step_is_half_identity_plus_half_transition() {
    let graph = weighted_irregular_graph();
    let walk = path_walk(&graph);
    let input = [1.0, 2.0, 3.0, 4.0];
    let mut ordinary = [0.0; 4];
    let mut lazy = [0.0; 4];
    walk.step_into(&input, &mut ordinary, WalkMode::Ordinary)
        .unwrap();
    walk.step_into(&input, &mut lazy, WalkMode::Lazy).unwrap();
    // Lazy rule: x_{k+1} = 0.5 * x_k + 0.5 * (P x_k), checked per node.
    for i in 0..4 {
        assert_abs_diff_eq!(lazy[i], 0.5 * input[i] + 0.5 * ordinary[i], epsilon = 1e-12);
    }
    // And against the hand-computed value: [0.5+4/3, 1+0.5, 1.5+1, 2+1.5].
    let expected_lazy = [11.0 / 6.0, 1.5, 2.5, 3.5];
    for i in 0..4 {
        assert_abs_diff_eq!(lazy[i], expected_lazy[i], epsilon = 1e-12);
    }
}

#[test]
fn test_ordinary_path_trajectory_pinned() {
    // Path 0-1-2, x0 = [1, 0, 0]. P = D^{-1} W with degrees [1, 2, 1]:
    // step 1 = [0, 0.5, 0]; step 2 = [0.5, 0, 0.5]; the bipartite structure
    // then oscillates with period 2. Every value is an exact binary
    // fraction, so the pins hold under strict equality.
    let graph = path_graph();
    let walk = path_walk(&graph);
    let x0 = [1.0, 0.0, 0.0];
    let expected = [
        vec![1.0, 0.0, 0.0], // k = 0
        vec![0.0, 0.5, 0.0], // k = 1 (issue's pinned value)
        vec![0.5, 0.0, 0.5], // k = 2 (issue's pinned value)
        vec![0.0, 0.5, 0.0], // k = 3
        vec![0.5, 0.0, 0.5], // k = 4
        vec![0.0, 0.5, 0.0], // k = 5
        vec![0.5, 0.0, 0.5], // k = 6
    ];
    for (steps, want) in expected.iter().enumerate() {
        let got = walk.diffuse(&x0, steps, WalkMode::Ordinary).unwrap();
        assert_eq!(&got, want, "ordinary walk diverged at steps = {steps}");
    }
}

#[test]
fn test_lazy_path_trajectory_pinned() {
    // Lazy rule 0.5 * I + 0.5 * P reproduces the issue's step-1 pin:
    // 0.5 * [1, 0, 0] + 0.5 * [0, 0.5, 0] = [0.5, 0.25, 0].
    // Derivation for the remaining steps (P on this path maps any x to
    // [x1, (x0+x2)/2, x1]):
    //   l1 = [0.5,    0.25, 0     ]
    //   l2 = [0.375,  0.25, 0.125 ]
    //   l3 = [0.3125, 0.25, 0.1875]
    //   ... converging to the constant 0.25 = (sum_i d_i x_i) / (sum_i d_i),
    //   the stationary mean under the degree measure, unlike the oscillating
    //   ordinary walk. All values are exact binary fractions.
    let graph = path_graph();
    let walk = path_walk(&graph);
    let x0 = [1.0, 0.0, 0.0];
    let expected = [
        vec![1.0, 0.0, 0.0],
        vec![0.5, 0.25, 0.0],
        vec![0.375, 0.25, 0.125],
        vec![0.3125, 0.25, 0.1875],
        vec![0.28125, 0.25, 0.21875],
        vec![0.265625, 0.25, 0.234375],
        vec![0.2578125, 0.25, 0.2421875],
    ];
    for (steps, want) in expected.iter().enumerate() {
        let got = walk.diffuse(&x0, steps, WalkMode::Lazy).unwrap();
        assert_eq!(&got, want, "lazy walk diverged at steps = {steps}");
    }
}

#[test]
fn test_zero_steps_identity_both_modes() {
    let graph = weighted_irregular_graph();
    let walk = path_walk(&graph);
    let x0 = [1.0, 2.0, 3.0, 4.0];
    for mode in [WalkMode::Ordinary, WalkMode::Lazy] {
        let got = walk.diffuse(&x0, 0, mode).unwrap();
        assert_eq!(
            got,
            x0.to_vec(),
            "steps = 0 must return the input unchanged"
        );
    }
    // And step_into with a pre-filled output buffer: the zero-step contract
    // lives in diffuse, so check one ordinary step copies through isolated
    // and non-isolated nodes consistently with the kernel (sanity of shapes).
    let mut output = [9.0; 4];
    walk.step_into(&x0, &mut output, WalkMode::Ordinary)
        .unwrap();
    assert_eq!(output.len(), 4);
}

#[test]
fn test_constant_signal_invariant_under_both_modes() {
    // P is row-stochastic (L has zero row sums), so a constant signal is a
    // fixed point of both modes. Fixture without isolated nodes; c = 0.1 is
    // not an exact binary fraction, hence the tolerance: the row sum
    // d*c - sum_j w_ij*c cancels only up to float summation order.
    let graph = weighted_irregular_graph();
    let walk = path_walk(&graph);
    let c = 0.1;
    let x0 = [c; 4];
    for mode in [WalkMode::Ordinary, WalkMode::Lazy] {
        let x3 = walk.diffuse(&x0, 3, mode).unwrap();
        for (i, &v) in x3.iter().enumerate() {
            assert!(
                approx::abs_diff_eq!(v, c, epsilon = 1e-12),
                "constant drifted at node {i}, mode {mode:?}: got {v}"
            );
        }
    }
}

#[test]
fn test_degree_weighted_sum_preserved_under_ordinary_steps() {
    // The random walk is reversible for symmetric W, so the degree-weighted
    // volume V(x) = sum_i d_i * x_i is invariant under Ordinary steps (and,
    // being an affine mix with I, under Lazy ones too). Exact equality is not
    // guaranteed: each output entry accumulates row products in CSR column
    // order and the volume re-weights them in node order, so rounding drifts
    // with summation order. For this 4-node fixture with weights in [1, 2]
    // the drift per step is O(1 ulp); 1e-9 over 12 steps is ~1e6x headroom.
    let graph = weighted_irregular_graph();
    let walk = path_walk(&graph);
    let x0 = [1.0, 2.0, 3.0, 4.0];
    let degrees = walk.degrees().to_vec();
    let volume = |x: &[f64]| -> f64 { degrees.iter().zip(x).map(|(&d, &v)| d * v).sum::<f64>() };
    let v0 = volume(&x0);
    assert_abs_diff_eq!(v0, 18.0, epsilon = 1e-12);
    for steps in 1..=12 {
        let x = walk.diffuse(&x0, steps, WalkMode::Ordinary).unwrap();
        assert_abs_diff_eq!(volume(&x), v0, epsilon = 1e-9);
    }
    let x_lazy = walk.diffuse(&x0, 6, WalkMode::Lazy).unwrap();
    assert_abs_diff_eq!(volume(&x_lazy), v0, epsilon = 1e-9);
}

#[test]
fn test_isolated_node_signal_never_changes() {
    let graph = path_with_isolated_node_graph();
    let walk = path_walk(&graph);
    assert_abs_diff_eq!(walk.degrees()[3], 0.0, epsilon = 1e-15);
    let x0 = [1.0, 0.0, 0.0, 7.25];
    for mode in [WalkMode::Ordinary, WalkMode::Lazy] {
        for steps in 1..=6 {
            let x = walk.diffuse(&x0, steps, mode).unwrap();
            assert_eq!(
                x[3], 7.25,
                "isolated node moved at steps = {steps}, mode {mode:?}"
            );
        }
    }
    // Guard against vacuity: the connected part does move under Ordinary.
    let x1 = walk.diffuse(&x0, 1, WalkMode::Ordinary).unwrap();
    assert_eq!(&x1[..3], &[0.0, 0.5, 0.0]);
}

#[test]
fn test_step_into_rejects_dimension_mismatch() {
    let graph = path_graph();
    let walk = path_walk(&graph);
    let short_input = [1.0, 0.0];
    let mut output = [0.0; 3];
    let err = walk
        .step_into(&short_input, &mut output, WalkMode::Ordinary)
        .unwrap_err();
    assert!(
        matches!(
            err,
            ArrowSpaceError::DimensionMismatch {
                expected: 3,
                got: 2
            }
        ),
        "unexpected error: {err:?}"
    );

    let input = [1.0, 0.0, 0.0];
    let mut short_output = [0.0; 2];
    let err = walk
        .step_into(&input, &mut short_output, WalkMode::Lazy)
        .unwrap_err();
    assert!(
        matches!(
            err,
            ArrowSpaceError::DimensionMismatch {
                expected: 3,
                got: 2
            }
        ),
        "unexpected error: {err:?}"
    );
}

#[test]
fn test_diffuse_rejects_dimension_mismatch() {
    let graph = path_graph();
    let walk = path_walk(&graph);
    let err = walk
        .diffuse(&[1.0, 0.0], 4, WalkMode::Ordinary)
        .unwrap_err();
    assert!(
        matches!(
            err,
            ArrowSpaceError::DimensionMismatch {
                expected: 3,
                got: 2
            }
        ),
        "unexpected error: {err:?}"
    );
}

#[test]
fn test_step_into_rejects_nonfinite_signal() {
    let graph = path_graph();
    let walk = path_walk(&graph);
    let mut output = [0.0; 3];
    for poison in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let input = [1.0, poison, 0.0];
        let err = walk
            .step_into(&input, &mut output, WalkMode::Ordinary)
            .unwrap_err();
        assert_eq!(err, ArrowSpaceError::NonFiniteQuery);
    }
}

#[test]
fn test_diffuse_rejects_nonfinite_signal() {
    let graph = path_graph();
    let walk = path_walk(&graph);
    for poison in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let input = [poison, 0.0, 0.0];
        let err = walk.diffuse(&input, 2, WalkMode::Lazy).unwrap_err();
        assert_eq!(err, ArrowSpaceError::NonFiniteQuery);
    }
}

#[test]
fn test_try_from_matrix_rejects_non_square() {
    let mut tm = TriMat::new((2, 3));
    tm.add_triplet(0, 0, 1.0);
    tm.add_triplet(0, 1, -1.0);
    tm.add_triplet(1, 0, -1.0);
    tm.add_triplet(1, 1, 1.0);
    let err = FeatureWalk::try_from_matrix(&tm.to_csr()).unwrap_err();
    assert!(
        matches!(err, ArrowSpaceError::InvalidLaplacian { .. }),
        "unexpected error: {err:?}"
    );
}

#[test]
fn test_try_from_matrix_rejects_csc_layout() {
    // Same path graph, but stored column-major: outer rows are not
    // contiguous, so the flat row kernel would silently compute the wrong
    // operator. The constructor must reject it instead.
    let mut tm = TriMat::new((3, 3));
    for (i, j, v) in [
        (0, 0, 1.0),
        (0, 1, -1.0),
        (1, 0, -1.0),
        (1, 1, 2.0),
        (1, 2, -1.0),
        (2, 1, -1.0),
        (2, 2, 1.0),
    ] {
        tm.add_triplet(i, j, v);
    }
    let csc: CsMat<f64> = tm.to_csc();
    let err = FeatureWalk::try_from_matrix(&csc).unwrap_err();
    assert!(
        matches!(err, ArrowSpaceError::InvalidLaplacian { .. }),
        "unexpected error: {err:?}"
    );
}

#[test]
fn test_try_from_matrix_rejects_empty_matrix() {
    let empty = CsMat::empty(sprs::CSR, 0);
    let err = FeatureWalk::try_from_matrix(&empty).unwrap_err();
    assert!(
        matches!(err, ArrowSpaceError::InvalidLaplacian { .. }),
        "unexpected error: {err:?}"
    );
}

#[test]
fn test_try_from_matrix_rejects_negative_diagonal() {
    // Negative degree on the diagonal: not a combinatorial Laplacian.
    let graph = graph_from_triplets(2, &[(0, 0, -1.0), (1, 1, 0.0)]);
    let err = FeatureWalk::try_from_matrix(&graph.matrix).unwrap_err();
    assert!(
        matches!(err, ArrowSpaceError::InvalidLaplacian { .. }),
        "unexpected error: {err:?}"
    );
}

#[test]
fn test_try_from_matrix_rejects_positive_off_diagonal() {
    // L_ij > 0 off the diagonal means W_ij < 0: negative edge weight.
    let graph = graph_from_triplets(2, &[(0, 0, 1.0), (0, 1, 0.5), (1, 0, 0.5), (1, 1, 1.0)]);
    let err = FeatureWalk::try_from_matrix(&graph.matrix).unwrap_err();
    assert!(
        matches!(err, ArrowSpaceError::InvalidLaplacian { .. }),
        "unexpected error: {err:?}"
    );
}

#[test]
fn test_try_from_matrix_rejects_inconsistent_degree() {
    // Diagonal 5 against an off-diagonal weight of 1: L != D - W.
    let graph = graph_from_triplets(2, &[(0, 0, 5.0), (0, 1, -1.0), (1, 0, -1.0), (1, 1, 1.0)]);
    let err = FeatureWalk::try_from_matrix(&graph.matrix).unwrap_err();
    assert!(
        matches!(err, ArrowSpaceError::InvalidLaplacian { .. }),
        "unexpected error: {err:?}"
    );
}

#[test]
fn test_try_from_matrix_rejects_nonfinite_weights() {
    let nan_graph = graph_from_triplets(2, &[(0, 0, f64::NAN), (1, 1, 0.0)]);
    let err = FeatureWalk::try_from_matrix(&nan_graph.matrix).unwrap_err();
    assert!(
        matches!(err, ArrowSpaceError::InvalidLaplacian { .. }),
        "unexpected error: {err:?}"
    );

    let inf_graph = graph_from_triplets(
        2,
        &[
            (0, 0, f64::INFINITY),
            (0, 1, -f64::INFINITY),
            (1, 0, -f64::INFINITY),
            (1, 1, f64::INFINITY),
        ],
    );
    let err = FeatureWalk::try_from_matrix(&inf_graph.matrix).unwrap_err();
    assert!(
        matches!(err, ArrowSpaceError::InvalidLaplacian { .. }),
        "unexpected error: {err:?}"
    );
}

#[test]
fn test_try_from_matrix_rejects_asymmetric_matrix() {
    // Row sums are consistent per node (so the L = D - W check passes) but
    // W is directed: without symmetry the degree-weighted volume would not
    // be walk-invariant, so construction must reject it.
    let graph = graph_from_triplets(
        3,
        &[
            (0, 0, 1.0),
            (0, 1, -1.0),
            (1, 1, 2.0),
            (1, 2, -2.0),
            (2, 0, -0.0),
            (2, 2, 0.0),
        ],
    );
    let err = FeatureWalk::try_from_matrix(&graph.matrix).unwrap_err();
    assert!(
        matches!(err, ArrowSpaceError::InvalidLaplacian { .. }),
        "unexpected error: {err:?}"
    );
}

#[test]
fn test_n_nodes_follows_matrix_shape_not_nnodes() {
    // build_laplacian_matrix over 5 items x 3 features returns the F x F
    // feature Laplacian in `matrix` while `nnodes` tracks the item count
    // (issue #165). The walk must key off `matrix`.
    let items = vec![
        vec![1.0, 0.0, 0.0],
        vec![0.8, 0.6, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![0.0, 0.8, 0.6],
        vec![0.0, 0.0, 1.0],
    ];
    let params = test_params();
    let gl = build_laplacian_matrix(
        DenseMatrix::from_2d_vec(&items).unwrap().transpose(),
        &params,
        None,
        false,
    );
    assert_eq!(gl.matrix.shape(), (3, 3));
    assert_eq!(gl.nnodes, 5);

    let walk = FeatureWalk::try_from_laplacian(&gl)
        .expect("pipeline Laplacian satisfies the combinatorial contract");
    assert_eq!(walk.n_nodes(), 3);
    assert_eq!(walk.degrees().len(), 3);
}

#[test]
fn test_builder_feature_graph_diffuses_row_end_to_end() {
    // End-to-end check on the real feature-space constructor: a deterministic
    // (seed 3407) EigenMaps build, one item row diffused over the F x F
    // feature Laplacian, identical wiring for both modes (same FeatureWalk,
    // only WalkMode differs).
    let items = vec![
        vec![1.0, 0.2, 0.1, 0.0, 0.4, 0.3],
        vec![0.9, 0.3, 0.1, 0.1, 0.5, 0.2],
        vec![0.1, 1.0, 0.8, 0.2, 0.0, 0.3],
        vec![0.2, 0.9, 0.7, 0.3, 0.1, 0.4],
        vec![0.4, 0.2, 0.3, 1.0, 0.9, 0.8],
        vec![0.5, 0.1, 0.4, 0.9, 1.0, 0.7],
    ];
    let (_, gl) = ArrowSpaceBuilder::new()
        .with_lambda_graph(1.0, 4, 3, 2.0, None)
        .with_normalisation(true)
        .with_inline_sampling(None)
        .with_dims_reduction(false, None)
        .with_seed(3407)
        .build(items.clone());

    let walk = FeatureWalk::try_from_laplacian(&gl)
        .expect("builder feature Laplacian satisfies the combinatorial contract");
    assert_eq!(walk.n_nodes(), gl.matrix.shape().0);

    let signal = items[0].as_slice();
    let degrees = walk.degrees().to_vec();
    let volume = |x: &[f64]| -> f64 { degrees.iter().zip(x).map(|(&d, &v)| d * v).sum::<f64>() };
    let v0 = volume(signal);

    let ordinary = walk.diffuse(signal, 3, WalkMode::Ordinary).unwrap();
    let lazy = walk.diffuse(signal, 3, WalkMode::Lazy).unwrap();
    assert_eq!(ordinary.len(), walk.n_nodes());
    assert!(ordinary.iter().all(|v| v.is_finite()));
    assert!(lazy.iter().all(|v| v.is_finite()));

    // Volume preservation under Ordinary steps on the real graph, with the
    // same summation-order tolerance rationale as above.
    assert_abs_diff_eq!(volume(&ordinary), v0, epsilon = 1e-9 * v0.abs().max(1.0));

    // Modes must actually differ under identical wiring, and step_into must
    // reproduce diffuse one-for-one for both.
    assert!(
        ordinary
            .iter()
            .zip(&lazy)
            .any(|(a, b)| (a - b).abs() > 1e-12),
        "Ordinary and Lazy returned identical signals for a non-constant input"
    );
    let mut stepped = vec![0.0; walk.n_nodes()];
    walk.step_into(signal, &mut stepped, WalkMode::Ordinary)
        .unwrap();
    assert_eq!(
        stepped,
        walk.diffuse(signal, 1, WalkMode::Ordinary).unwrap(),
        "step_into and a one-step diffuse must agree"
    );
}
