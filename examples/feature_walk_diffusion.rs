//! Feature-signal random walk and diffusion over the feature Laplacian
//! (issue #225).
//!
//! Run with:
//!
//! ```text
//! cargo run --features feature-diffusion --example feature_walk_diffusion
//! ```
//!
//! Part 1 walks a signal on the path graph 0-1-2 (degrees [1, 2, 1]) from
//! the initial condition [1, 0, 0], printing both walk modes for steps 0-6
//! and asserting the values pinned by the issue: ordinary step 1 is
//! [0, 0.5, 0], ordinary step 2 is [0.5, 0, 0.5] and lazy step 1 is
//! [0.5, 0.25, 0].
//!
//! Part 2 builds a real feature graph with the pipeline's feature-space
//! constructor (the EigenMaps build; `graph.matrix` is the F x F Laplacian
//! over feature dimensions, see issue #165) from a small deterministic item
//! matrix (clustering seed 3407), then diffuses one item row over that graph
//! under identical wiring -- the same `FeatureWalk`, only the `WalkMode`
//! changes.

use arrowspace::builder::ArrowSpaceBuilder;
use arrowspace::diffusion::{FeatureWalk, WalkMode};
use arrowspace::graph::{GraphLaplacian, GraphParams};
use smartcore::linalg::basic::matrix::DenseMatrix;
use sprs::TriMat;

/// Combinatorial Laplacian L = D - W of the unit-weight path 0-1-2, wrapped
/// in a GraphLaplacian so the example enters through
/// FeatureWalk::try_from_laplacian like a pipeline build would.
fn path_graph() -> GraphLaplacian {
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
    GraphLaplacian {
        init_data: DenseMatrix::new(0, 0, vec![], true).unwrap(),
        matrix: tm.to_csr(),
        nnodes: 3,
        graph_params: GraphParams {
            eps: 0.5,
            k: 3,
            topk: 2,
            p: 2.0,
            sigma: Some(0.1),
            normalise: false,
            sparsity_check: false,
        },
        energy: false,
    }
}

/// Diffuse `x0` for `steps` steps in `mode`, printing each iterate.
fn print_trajectory(walk: &FeatureWalk, x0: &[f64], steps: usize, mode: WalkMode) {
    let label = match mode {
        WalkMode::Ordinary => "ordinary",
        WalkMode::Lazy => "lazy",
    };
    println!("  mode {label}:");
    for k in 0..=steps {
        let x = walk
            .diffuse(x0, k, mode)
            .expect("deterministic fixtures take valid signals");
        let row: Vec<String> = x.iter().map(|v| format!("{v:.6}")).collect();
        println!("    step {k}: [{}]", row.join(", "));
    }
}

fn main() {
    println!("== Part 1: path graph 0-1-2, initial signal [1, 0, 0] ==");
    let graph = path_graph();
    let walk = FeatureWalk::try_from_laplacian(&graph)
        .expect("hand-built path Laplacian satisfies the combinatorial contract");
    assert_eq!(walk.degrees(), &[1.0, 2.0, 1.0]);
    let x0 = [1.0, 0.0, 0.0];
    print_trajectory(&walk, &x0, 6, WalkMode::Ordinary);
    print_trajectory(&walk, &x0, 6, WalkMode::Lazy);

    // Pins from the issue (exact binary fractions, so strict equality).
    assert_eq!(
        walk.diffuse(&x0, 1, WalkMode::Ordinary).unwrap(),
        vec![0.0, 0.5, 0.0]
    );
    assert_eq!(
        walk.diffuse(&x0, 2, WalkMode::Ordinary).unwrap(),
        vec![0.5, 0.0, 0.5]
    );
    assert_eq!(
        walk.diffuse(&x0, 1, WalkMode::Lazy).unwrap(),
        vec![0.5, 0.25, 0.0]
    );
    println!("  pinned step-1/step-2 trajectory values verified");

    println!();
    println!("== Part 2: feature graph from the pipeline constructor ==");
    // Small deterministic item matrix (6 items x 6 features).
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
    println!(
        "feature Laplacian: {} x {} over feature-space nodes (nnodes reports {} items, issue #165)",
        gl.matrix.shape().0,
        gl.matrix.shape().1,
        gl.nnodes,
    );

    // Identical wiring for both modes: one FeatureWalk, only WalkMode changes.
    let walk = FeatureWalk::try_from_laplacian(&gl)
        .expect("builder feature Laplacian satisfies the combinatorial contract");
    let signal = items[0].as_slice();
    println!("  initial node signal (item row 0): {:?}", signal);
    println!("  degrees: {:?}", walk.degrees());
    print_trajectory(&walk, signal, 6, WalkMode::Ordinary);
    print_trajectory(&walk, signal, 6, WalkMode::Lazy);

    // Sanity: zero steps is the identity and the degree-weighted volume is
    // invariant under Ordinary steps (up to float summation order).
    assert_eq!(walk.diffuse(signal, 0, WalkMode::Ordinary).unwrap(), signal);
    let volume = |x: &[f64]| -> f64 {
        walk.degrees()
            .iter()
            .zip(x)
            .map(|(&d, &v)| d * v)
            .sum::<f64>()
    };
    let diffused = walk.diffuse(signal, 6, WalkMode::Ordinary).unwrap();
    println!(
        "degree-weighted volume: initial {:.9}, after 6 ordinary steps {:.9}",
        volume(signal),
        volume(&diffused),
    );
}
