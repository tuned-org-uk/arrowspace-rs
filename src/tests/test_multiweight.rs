//! Multi-weight search tests (issue #198).
//!
//! The contract under test is **exact equivalence**: scoring the same query at
//! several blend weights in one call must return, for every weight, the same
//! indices and the same score bits as the existing single-weight entry point
//! called once per weight. The single-weight methods stay the reference.
//!
//! Every test compares the new `*_multi` API against `try_search_lambda_aware`
//! / `search_lambda_aware_hybrid` on finite fixtures, covering weight order,
//! duplicate weights, `k = 0` / `k = 1` / `k >= nitems`, exact ties, the
//! projected build, degenerate lambdas, zero-norm queries and the validation
//! matrix. Seed 3407 wherever randomness is involved, so the suite is
//! deterministic and carries no tolerance-based slack: score equality is
//! asserted on `f64::to_bits()`.
//!
//! # Tiers
//!
//! - Tier 1 (default `cargo test`): everything above, on fixtures of 5 to a
//!   few hundred rows. The whole tier runs in a couple of seconds in debug.
//! - Tier 2 (`#[ignore = "ci-long: ..."]`): the same contract at
//!   production-ish sizes - a 20k x 384 parity sweep, a determinism check under
//!   Rayon's larger chunk splits, and the full entry-point x k x weight matrix
//!   over three build variants. CI runs them with
//!   `cargo test --release --all-features -- --include-ignored`.

use crate::builder::ArrowSpaceBuilder;
use crate::core::{ArrowItem, ArrowSpace};
use crate::error::ArrowSpaceError;
use crate::graph::GraphLaplacian;
use crate::maps::energymaps::{EnergyMapsBuilder, EnergyParams};
use crate::search::multiweight::MultiSearchResults;
use crate::tests::init;
use crate::tests::test_data::{make_energy_test_dataset, make_gaussian_hd, make_moons_hd};

/// Eigen-mode index, no projection, deterministic seed.
fn fixture_plain(n_items: usize) -> (ArrowSpace, GraphLaplacian) {
    let data = make_gaussian_hd(n_items, 0.6);
    ArrowSpaceBuilder::default()
        .with_lambda_graph(1.0, 5, 2, 2.0, None)
        .with_normalisation(true)
        .with_sparsity_check(false)
        .with_dims_reduction(false, None)
        .with_seed(3407)
        .build(data)
}

/// Eigen-mode index built with the JL projection path active: the query is
/// prepared through `project_query` while items stay full-dimensional.
fn fixture_projected(n_items: usize) -> (ArrowSpace, GraphLaplacian) {
    let data = make_gaussian_hd(n_items, 0.6);
    ArrowSpaceBuilder::default()
        .with_lambda_graph(1.0, 6, 2, 2.0, None)
        .with_normalisation(true)
        .with_sparsity_check(false)
        .with_dims_reduction(true, Some(0.4))
        .with_seed(3407)
        .build(data)
}

/// Prepared query item for a fixture (falls back to a hand-set lambda when the
/// build maps the query to a degenerate lambda, which the permissive hybrid
/// entry point accepts).
fn query_item(aspace: &ArrowSpace, gl: &GraphLaplacian, raw: &[f64]) -> ArrowItem {
    match aspace.try_prepare_query_item(raw, gl) {
        Ok(lambda) => ArrowItem::new(raw, lambda),
        Err(_) => ArrowItem::new(raw, 0.5),
    }
}

/// Compare two result sets index-wise with **bit-level** score equality: the
/// multi-weight path must not even shift the last bit of the blend.
fn assert_bitwise_equal(actual: &[(usize, f64)], expected: &[(usize, f64)], what: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{what}: result count differs ({} vs {})",
        actual.len(),
        expected.len()
    );
    for (rank, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(a.0, e.0, "{what}: rank {rank} index differs");
        assert_eq!(
            a.1.to_bits(),
            e.1.to_bits(),
            "{what}: rank {rank} index {} score bits differ ({:?} vs {:?})",
            a.0,
            a.1,
            e.1
        );
    }
}

/// Reference: call the single-weight scan entry point once per weight.
fn reference_scan(
    aspace: &ArrowSpace,
    query: &ArrowItem,
    alphas: &[f64],
    k: usize,
) -> MultiSearchResults {
    alphas
        .iter()
        .map(|&a| aspace.try_search_lambda_aware(query, k, a).unwrap())
        .collect()
}

/// Reference: call the single-weight hybrid entry point once per weight.
fn reference_hybrid(
    aspace: &ArrowSpace,
    query: &ArrowItem,
    alphas: &[f64],
    k: usize,
) -> MultiSearchResults {
    alphas
        .iter()
        .map(|&a| aspace.search_lambda_aware_hybrid(query, k, a))
        .collect()
}

/// Assert one `MultiSearchResults` equals the repeated-call reference, bitwise.
fn assert_matches_reference(
    actual: &MultiSearchResults,
    expected: &MultiSearchResults,
    alphas: &[f64],
    what: &str,
) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{what}: one result set per requested weight"
    );
    for (w, alpha) in alphas.iter().enumerate() {
        assert_bitwise_equal(&actual[w], &expected[w], &format!("{what} alpha={alpha}"));
    }
}

// ------------------------------------------------------------------
// Exactness: scan entry point
// ------------------------------------------------------------------

#[test]
fn test_multi_scan_matches_repeated_single_weight_calls() {
    init();
    let (aspace, gl) = fixture_plain(99);
    let raw = make_gaussian_hd(107, 0.6)[100].clone();
    let query = query_item(&aspace, &gl, &raw);

    let alphas = [0.0, 0.25, 0.5, 0.75, 1.0];
    let k = 10;

    let actual = aspace
        .try_search_lambda_aware_multi(&query, k, &alphas)
        .expect("multi scan");
    let expected = reference_scan(&aspace, &query, &alphas, k);

    assert_matches_reference(&actual, &expected, &alphas, "scan/plain");
}

#[test]
fn test_multi_scan_preserves_weight_order_and_duplicates() {
    init();
    let (aspace, gl) = fixture_plain(99);
    let raw = make_gaussian_hd(107, 0.6)[101].clone();
    let query = query_item(&aspace, &gl, &raw);

    // Caller order is not sorted, and 0.3 appears twice: each request must get
    // its own result set in the requested position.
    let alphas = [0.9, 0.3, 0.1, 0.3];
    let k = 7;

    let actual = aspace
        .try_search_lambda_aware_multi(&query, k, &alphas)
        .expect("multi scan");
    let expected = reference_scan(&aspace, &query, &alphas, k);
    assert_matches_reference(&actual, &expected, &alphas, "scan/order");

    // Duplicate weights: positions 1 and 3 carry the same blend and must agree.
    assert_eq!(actual[1].len(), actual[3].len());
    for (a, b) in actual[1].iter().zip(actual[3].iter()) {
        assert_eq!((a.0, a.1.to_bits()), (b.0, b.1.to_bits()));
    }
    // Position 0 must answer alpha = 0.9, not alpha = 0.3 (order preserved).
    let first = aspace
        .try_search_lambda_aware(&query, k, 0.9)
        .expect("single scan");
    assert_bitwise_equal(&actual[0], &first, "scan/order first slot");
}

#[test]
fn test_multi_scan_k_limits() {
    init();
    let (aspace, gl) = fixture_plain(40);
    let raw = make_gaussian_hd(44, 0.6)[41].clone();
    let query = query_item(&aspace, &gl, &raw);
    let alphas = [0.0, 0.5, 1.0];

    for k in [0usize, 1, 2, 39, 40, 41, 100] {
        let actual = aspace
            .try_search_lambda_aware_multi(&query, k, &alphas)
            .expect("multi scan");
        let expected = reference_scan(&aspace, &query, &alphas, k);
        assert_matches_reference(&actual, &expected, &alphas, &format!("scan/k={k}"));
        for (w, set) in actual.iter().enumerate() {
            assert_eq!(set.len(), k.min(aspace.nitems), "k limit at weight {w}");
        }
    }
}

#[test]
fn test_multi_scan_single_weight_matches_existing_api() {
    // The W = 1 fallback must be the fused path, not a different algorithm.
    init();
    let (aspace, gl) = fixture_plain(99);
    let raw = make_gaussian_hd(107, 0.6)[103].clone();
    let query = query_item(&aspace, &gl, &raw);

    let actual = aspace
        .try_search_lambda_aware_multi(&query, 12, &[0.7])
        .expect("multi scan");
    assert_eq!(actual.len(), 1);
    assert_bitwise_equal(
        &actual[0],
        &aspace.try_search_lambda_aware(&query, 12, 0.7).unwrap(),
        "scan/W=1",
    );
}

#[test]
fn test_multi_scan_projection_path() {
    init();
    let (aspace, gl) = fixture_projected(99);
    assert!(aspace.projection_matrix.is_some(), "fixture must project");

    let raw = make_gaussian_hd(107, 0.6)[102].clone();
    let query = query_item(&aspace, &gl, &raw);
    let alphas = [0.1, 0.6, 0.6, 1.0];
    let k = 8;

    let actual = aspace
        .try_search_lambda_aware_multi(&query, k, &alphas)
        .expect("multi scan projected");
    let expected = reference_scan(&aspace, &query, &alphas, k);
    assert_matches_reference(&actual, &expected, &alphas, "scan/projected");
}

#[test]
fn test_multi_scan_exact_ties_keep_ascending_index_order() {
    init();
    // Identical rows: equal cosine and equal lambda, so every score ties and
    // the entry point's tie policy (index ascending) decides the ranking.
    let rows = vec![vec![1.0, 0.0, 0.0]; 12];
    let aspace = ArrowSpace::from_items_default(rows);
    let query = ArrowItem::new(vec![1.0, 0.0, 0.0].as_ref(), 0.4);

    let alphas = [0.0, 0.5, 1.0];
    let actual = aspace
        .try_search_lambda_aware_multi(&query, 5, &alphas)
        .expect("multi scan ties");
    let expected = reference_scan(&aspace, &query, &alphas, 5);
    assert_matches_reference(&actual, &expected, &alphas, "scan/ties");

    for (w, set) in actual.iter().enumerate() {
        let indices: Vec<usize> = set.iter().map(|(i, _)| *i).collect();
        assert_eq!(indices, vec![0, 1, 2, 3, 4], "weight {w}: tie order");
    }
}

#[test]
fn test_multi_scan_degenerate_lambdas() {
    init();
    // `from_items_default` stores lambda 0.0 for every item: the lambda
    // component collapses to a constant and ranking rests on cosine alone.
    let rows: Vec<Vec<f64>> = vec![
        vec![1.0, 0.0],
        vec![0.0, 1.0],
        vec![1.0, 1.0],
        vec![2.0, 0.0],
        vec![0.5, 0.5],
    ];
    let aspace = ArrowSpace::from_items_default(rows);
    assert!(aspace.lambdas().iter().all(|&l| l == 0.0));

    let query = ArrowItem::new(vec![1.0, 0.2].as_ref(), 0.3);
    let alphas = [0.0, 0.5, 1.0];
    let actual = aspace
        .try_search_lambda_aware_multi(&query, 5, &alphas)
        .expect("multi scan degenerate");
    let expected = reference_scan(&aspace, &query, &alphas, 5);
    assert_matches_reference(&actual, &expected, &alphas, "scan/degenerate-lambdas");

    // alpha = 0 is pure lambda proximity: every item scores the same, so the
    // ordering must be the index-ascending tie policy.
    assert_eq!(
        actual[0].iter().map(|(i, _)| *i).collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4]
    );
}

#[test]
fn test_multi_scan_zero_norm_query_matches_reference() {
    init();
    let (aspace, _gl) = fixture_plain(60);
    // Zero-norm query: `cosine_similarity` guards the divide and returns 0.0,
    // so the blend degrades to the lambda component. Defined behaviour, not an
    // error - and it must match the reference exactly.
    let query = ArrowItem::new(vec![0.0; aspace.nfeatures].as_ref(), 0.5);

    let alphas = [0.0, 0.5, 1.0];
    let actual = aspace
        .try_search_lambda_aware_multi(&query, 6, &alphas)
        .expect("multi scan zero norm");
    let expected = reference_scan(&aspace, &query, &alphas, 6);
    assert_matches_reference(&actual, &expected, &alphas, "scan/zero-norm-query");

    // Cosine dropped out: score = (1 - alpha) * sim_lambda, so the alpha = 1
    // slot is all-zero and every slot agrees with the reference.
    assert!(
        actual[2].iter().all(|(_, s)| *s == 0.0),
        "alpha = 1 on a zero-norm query is pure cosine: all scores 0.0"
    );
}

// ------------------------------------------------------------------
// Exactness: hybrid entry point
// ------------------------------------------------------------------

#[test]
fn test_multi_hybrid_matches_repeated_single_weight_calls() {
    init();
    let (aspace, gl) = fixture_plain(99);
    let raw = make_gaussian_hd(107, 0.6)[104].clone();
    let query = query_item(&aspace, &gl, &raw);

    let alphas = [0.0, 0.35, 0.7, 1.0];
    let k = 10;

    let actual = aspace
        .try_search_lambda_aware_hybrid_multi(&query, k, &alphas)
        .expect("multi hybrid");
    let expected = reference_hybrid(&aspace, &query, &alphas, k);
    assert_matches_reference(&actual, &expected, &alphas, "hybrid/plain");
}

#[test]
fn test_multi_hybrid_preserves_candidate_union_semantics() {
    init();
    // Near-duplicate rows guarantee that the cosine-based recall passes are
    // actually reached: indices 0 and 1 have cosine 1.0 against the query and
    // land above SEMANTIC_THRESHOLD.
    let rows = vec![
        vec![1.0, 0.0, 0.0],
        vec![1.0, 0.0, 0.0],
        vec![0.9, 0.1, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![0.0, 0.0, 1.0],
        vec![0.2, 0.2, 0.9],
        vec![0.4, 0.8, 0.0],
        vec![0.6, 0.0, 0.6],
    ];
    let mut aspace = ArrowSpace::from_items_default(rows);
    // Varied lambdas so the blend, not a constant lambda term, drives the walk.
    aspace.update_lambdas(vec![0.05, 0.05, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75]);
    let query = ArrowItem::new(vec![1.0, 0.0, 0.0].as_ref(), 0.75);

    let alphas = [0.2, 0.8];
    let k = 4;
    let actual = aspace
        .try_search_lambda_aware_hybrid_multi(&query, k, &alphas)
        .expect("multi hybrid union");
    let expected = reference_hybrid(&aspace, &query, &alphas, k);
    assert_matches_reference(&actual, &expected, &alphas, "hybrid/union");

    // Near-duplicates must carry the blended score, never the raw cosine
    // (#187): item 0 has cosine 1.0 and lambda proximity 0.3, so at alpha 0.2
    // its score is 0.44 - a leaked cosine would report 1.0.
    let dup = actual[0]
        .iter()
        .find(|(idx, _)| *idx == 0)
        .or_else(|| expected[0].iter().find(|(idx, _)| *idx == 0));
    if let Some((_, score)) = dup {
        assert!(
            *score < 1.0,
            "near-duplicate reported {score}; raw cosine leaked past the blend"
        );
    }

    // Post-#187 the union members are re-scored with the same blend, so the
    // hybrid output is the scan output on non-degenerate input: the union
    // changes which candidates are examined, not the score scale. The fused
    // paths must keep agreeing with each other exactly as the references do.
    let scan = aspace
        .try_search_lambda_aware_multi(&query, k, &alphas)
        .expect("multi scan");
    for (w, alpha) in alphas.iter().enumerate() {
        let bits = |v: &[(usize, f64)]| -> Vec<(usize, u64)> {
            v.iter().map(|(i, s)| (*i, s.to_bits())).collect()
        };
        let single_hybrid = aspace.search_lambda_aware_hybrid(&query, k, *alpha);
        let single_scan = aspace.try_search_lambda_aware(&query, k, *alpha).unwrap();
        assert_eq!(
            bits(&single_hybrid),
            bits(&single_scan),
            "reference policies already agree at alpha={alpha} on this fixture"
        );
        assert_eq!(
            bits(&scan[w]),
            bits(&actual[w]),
            "fused policies must agree at alpha={alpha}"
        );
    }
}

#[test]
fn test_multi_hybrid_k_limits_and_duplicates() {
    init();
    let (aspace, gl) = fixture_plain(50);
    let raw = make_gaussian_hd(55, 0.6)[51].clone();
    let query = query_item(&aspace, &gl, &raw);

    let alphas = [0.5, 0.5, 0.9];
    for k in [0usize, 1, 3, 50, 64] {
        let actual = aspace
            .try_search_lambda_aware_hybrid_multi(&query, k, &alphas)
            .expect("multi hybrid");
        let expected = reference_hybrid(&aspace, &query, &alphas, k);
        assert_matches_reference(&actual, &expected, &alphas, &format!("hybrid/k={k}"));
        for set in &actual {
            assert!(set.len() <= k, "hybrid honours k");
        }
    }
}

#[test]
fn test_multi_hybrid_projection_path() {
    init();
    let (aspace, gl) = fixture_projected(99);
    let raw = make_gaussian_hd(107, 0.6)[105].clone();
    let query = query_item(&aspace, &gl, &raw);

    let alphas = [0.05, 0.5, 0.95];
    let actual = aspace
        .try_search_lambda_aware_hybrid_multi(&query, 9, &alphas)
        .expect("multi hybrid projected");
    let expected = reference_hybrid(&aspace, &query, &alphas, 9);
    assert_matches_reference(&actual, &expected, &alphas, "hybrid/projected");
}

#[test]
fn test_multi_hybrid_degenerate_lambda_query() {
    init();
    // Energy-mode index: the subcentroid read-out can legitimately hand back
    // lambda 0.0, which `search_lambda_aware_hybrid` accepts (it validates
    // nothing). The multi form must keep that permissive policy, otherwise the
    // hybrid FFI path would gain an error it does not have today.
    let rows = make_energy_test_dataset(60, 32, 3407);
    let mut builder = ArrowSpaceBuilder::new()
        .with_seed(3407)
        .with_lambda_graph(0.25, 5, 1, 2.0, None)
        .with_dims_reduction(true, Some(0.3))
        .with_inline_sampling(None);
    let (aspace, gl_energy) = builder.build_energy(rows.clone(), EnergyParams::new(&builder));

    // Take the vector from the index itself so the query length matches
    // `nfeatures` (energy builds keep their rows in the build space) while the
    // lambda stays the degenerate 0.0 the reference hybrid tolerates.
    let row = aspace.get_item(0).item;
    let query = ArrowItem::new(row.as_slice(), 0.0);
    assert_eq!(aspace.lambdas().len(), aspace.nitems);
    assert!(gl_energy.nnodes > 0);

    let alphas = [0.2, 0.6, 1.0];
    let actual = aspace
        .try_search_lambda_aware_hybrid_multi(&query, 5, &alphas)
        .expect("multi hybrid lambda 0");
    let expected = reference_hybrid(&aspace, &query, &alphas, 5);
    assert_matches_reference(&actual, &expected, &alphas, "hybrid/lambda-0");
}

#[test]
fn test_multi_hybrid_exact_ties_keep_ascending_index_order() {
    init();
    let rows = vec![vec![1.0, 0.0, 0.0]; 9];
    let aspace = ArrowSpace::from_items_default(rows);
    let query = ArrowItem::new(vec![1.0, 0.0, 0.0].as_ref(), 0.4);

    let alphas = [0.0, 0.5, 1.0];
    let actual = aspace
        .try_search_lambda_aware_hybrid_multi(&query, 4, &alphas)
        .expect("multi hybrid ties");
    let expected = reference_hybrid(&aspace, &query, &alphas, 4);
    assert_matches_reference(&actual, &expected, &alphas, "hybrid/ties");
    for (w, set) in actual.iter().enumerate() {
        assert_eq!(
            set.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
            vec![0, 1, 2, 3],
            "weight {w}: hybrid tie order"
        );
    }
}

// ------------------------------------------------------------------
// Prepared handle
// ------------------------------------------------------------------

#[test]
fn test_prepared_handle_matches_direct_multi_calls() {
    init();
    let (aspace, gl) = fixture_plain(99);
    let raw = make_gaussian_hd(107, 0.6)[106].clone();

    let prepared = aspace
        .try_prepare_multi_search(&raw, &gl)
        .expect("prepare multi");
    let alphas = [0.0, 0.4, 0.8];
    let k = 10;

    let scan = prepared
        .try_search_multi(k, &alphas)
        .expect("prepared scan");
    let hybrid = prepared
        .try_search_hybrid_multi(k, &alphas)
        .expect("prepared hybrid");

    assert_matches_reference(
        &scan,
        &reference_scan(&aspace, prepared.query_item(), &alphas, k),
        &alphas,
        "prepared/scan",
    );
    assert_matches_reference(
        &hybrid,
        &reference_hybrid(&aspace, prepared.query_item(), &alphas, k),
        &alphas,
        "prepared/hybrid",
    );

    // The handle lambda is the one `try_prepare_query_item` produced.
    assert_eq!(
        prepared.lambda().to_bits(),
        aspace.try_prepare_query_item(&raw, &gl).unwrap().to_bits()
    );
}

#[test]
fn test_prepared_handle_reuses_lambda_across_weights_and_policies() {
    init();
    let (aspace, gl) = fixture_plain(99);
    let raw = make_gaussian_hd(107, 0.6)[98].clone();

    let prepared = aspace
        .try_prepare_multi_search(&raw, &gl)
        .expect("prepare multi");

    // Several calls on one handle: results are stable and identical to a fresh
    // handle (no shared mutable scratch leaking between calls).
    let first = prepared.try_search_multi(5, &[0.3, 0.6]).unwrap();
    let again = prepared.try_search_multi(5, &[0.3, 0.6]).unwrap();
    assert_matches_reference(&first, &again, &[0.3, 0.6], "prepared/repeat");

    let fresh = aspace
        .try_prepare_multi_search(&raw, &gl)
        .expect("prepare multi");
    let from_fresh = fresh.try_search_multi(5, &[0.3, 0.6]).unwrap();
    assert_matches_reference(&first, &from_fresh, &[0.3, 0.6], "prepared/fresh");

    // The query item carried by the handle is what the single-weight API
    // produces for the same raw query.
    let lambda = aspace.try_prepare_query_item(&raw, &gl).unwrap();
    let direct = ArrowItem::new(raw.as_slice(), lambda);
    let direct_results = reference_scan(&aspace, &direct, &[0.3, 0.6], 5);
    assert_matches_reference(&first, &direct_results, &[0.3, 0.6], "prepared/reference");
}

#[test]
fn test_prepared_handle_invalid_query_surfaces_typed_error() {
    init();
    let (aspace, gl) = fixture_plain(99);

    // Non-finite query: reported by the existing prepare rules.
    let mut bad = vec![0.0; aspace.nfeatures];
    bad[2] = f64::NAN;
    assert!(matches!(
        aspace.try_prepare_multi_search(&bad, &gl),
        Err(ArrowSpaceError::NonFiniteQuery)
    ));

    // Wrong dimension.
    let short = vec![1.0; aspace.nfeatures + 3];
    assert!(matches!(
        aspace.try_prepare_multi_search(&short, &gl),
        Err(ArrowSpaceError::DimensionMismatch { .. })
    ));
}

#[test]
fn test_multi_search_reflects_index_mutation() {
    init();
    // The compile-fail doctest on `PreparedSearch` pins the lifetime rule: a
    // prepared handle cannot outlive a mutation. What is testable at runtime is
    // that nothing is cached on the index: after the lambda vector changes, a
    // fresh multi-weight call scores the new state and still matches the
    // single-weight reference for that state.
    let (mut aspace, _gl) = fixture_plain(60);
    let raw = make_gaussian_hd(64, 0.6)[60].clone();
    let query = ArrowItem::new(raw.as_slice(), 0.4);
    let alphas = [0.2, 0.7];

    let before = aspace
        .try_search_lambda_aware_multi(&query, 5, &alphas)
        .unwrap();

    let original = aspace.lambdas().to_vec();
    let shifted: Vec<f64> = original
        .iter()
        .map(|&l| (l * 0.5).clamp(0.0, 1.0))
        .collect();
    assert_ne!(original, shifted, "fixture must change the lambda vector");
    aspace.update_lambdas(shifted);
    // `update_lambdas` renormalises the stored vector, so read the values back
    // from the index rather than reusing the input.
    let stored = aspace.lambdas().to_vec();

    let after = aspace
        .try_search_lambda_aware_multi(&query, 5, &alphas)
        .unwrap();
    let expected = reference_scan(&aspace, &query, &alphas, 5);
    assert_matches_reference(&after, &expected, &alphas, "scan/after-mutation");

    // Scores track the new lambdas: every blend uses the mutated vector.
    for (w, &alpha) in alphas.iter().enumerate() {
        for (rank, (idx, score)) in after[w].iter().enumerate() {
            let lambda_sim = 1.0 - (query.lambda - stored[*idx]).abs().min(1.0);
            let cosine = query.cosine_similarity(&aspace.get_item(*idx).item);
            let expected_score = alpha * cosine + (1.0 - alpha) * lambda_sim;
            assert!(
                (score - expected_score).abs() <= 1e-12,
                "weight {w} rank {rank} idx {idx}: {score} vs {expected_score}"
            );
        }
    }
    assert_eq!(before.len(), after.len());
}

// ------------------------------------------------------------------
// Validation matrix
// ------------------------------------------------------------------

#[test]
fn test_multi_rejects_out_of_range_alpha() {
    init();
    let (aspace, gl) = fixture_plain(40);
    let raw = make_gaussian_hd(44, 0.6)[42].clone();
    let query = query_item(&aspace, &gl, &raw);

    for bad in [0.0 - f64::EPSILON, 1.0 + f64::EPSILON, -1.0, 2.0] {
        let scan = aspace.try_search_lambda_aware_multi(&query, 5, &[bad]);
        assert!(
            matches!(scan, Err(ArrowSpaceError::InvalidAlpha { alpha }) if alpha == bad),
            "scan alpha {bad}: {scan:?}"
        );
        let hybrid = aspace.try_search_lambda_aware_hybrid_multi(&query, 5, &[bad]);
        assert!(
            matches!(hybrid, Err(ArrowSpaceError::InvalidAlpha { alpha }) if alpha == bad),
            "hybrid alpha {bad}: {hybrid:?}"
        );
    }

    // The endpoints themselves stay valid.
    assert!(
        aspace
            .try_search_lambda_aware_multi(&query, 5, &[0.0, 1.0])
            .is_ok()
    );
}

#[test]
fn test_multi_rejects_non_finite_alpha() {
    init();
    let (aspace, gl) = fixture_plain(40);
    let raw = make_gaussian_hd(44, 0.6)[43].clone();
    let query = query_item(&aspace, &gl, &raw);

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let scan = aspace.try_search_lambda_aware_multi(&query, 5, &[bad]);
        assert!(
            matches!(scan, Err(ArrowSpaceError::InvalidAlpha { alpha }) if alpha.is_nan() == bad.is_nan()),
            "scan alpha {bad}: {scan:?}"
        );
        assert!(
            aspace
                .try_search_lambda_aware_hybrid_multi(&query, 5, &[bad])
                .is_err()
        );
    }
}

#[test]
fn test_multi_invalid_alpha_in_any_position_is_rejected() {
    init();
    let (aspace, gl) = fixture_plain(40);
    let raw = make_gaussian_hd(44, 0.6)[40].clone();
    let query = query_item(&aspace, &gl, &raw);

    let scan = aspace.try_search_lambda_aware_multi(&query, 5, &[0.5, 1.5]);
    assert!(matches!(scan, Err(ArrowSpaceError::InvalidAlpha { alpha }) if alpha == 1.5));
    let hybrid = aspace.try_search_lambda_aware_hybrid_multi(&query, 5, &[-0.5, 0.5]);
    assert!(
        matches!(hybrid, Err(ArrowSpaceError::InvalidAlpha { alpha }) if alpha == -0.5),
        "{hybrid:?}"
    );
}

#[test]
fn test_multi_empty_alpha_list_returns_no_result_sets() {
    init();
    let (aspace, gl) = fixture_plain(40);
    let raw = make_gaussian_hd(44, 0.6)[41].clone();
    let query = query_item(&aspace, &gl, &raw);

    let scan = aspace
        .try_search_lambda_aware_multi(&query, 5, &[])
        .expect("empty alphas");
    assert!(scan.is_empty(), "one result set per requested weight");

    let hybrid = aspace
        .try_search_lambda_aware_hybrid_multi(&query, 5, &[])
        .expect("empty alphas");
    assert!(hybrid.is_empty());

    let prepared = aspace.try_prepare_multi_search(&raw, &gl).expect("prepare");
    assert!(prepared.try_search_multi(5, &[]).unwrap().is_empty());
    assert!(prepared.try_search_hybrid_multi(5, &[]).unwrap().is_empty());
}

#[test]
fn test_multi_scan_validation_matches_single_weight_rules() {
    init();
    let (aspace, _gl) = fixture_plain(40);
    let raw = make_gaussian_hd(44, 0.6)[40].clone();
    let alphas = [0.5];

    // Unprepared query (lambda 0.0): same typed error as the single path.
    let unprepared = ArrowItem::new(raw.as_slice(), 0.0);
    let single = aspace.try_search_lambda_aware(&unprepared, 5, 0.5);
    let multi = aspace.try_search_lambda_aware_multi(&unprepared, 5, &alphas);
    assert!(matches!(
        single,
        Err(ArrowSpaceError::DegenerateLambda { .. })
    ));
    assert!(matches!(
        multi,
        Err(ArrowSpaceError::DegenerateLambda { .. })
    ));

    // Dimension mismatch: same typed error as the single path.
    let short = ArrowItem::new(vec![1.0; aspace.nfeatures - 4].as_slice(), 0.5);
    let single = aspace.try_search_lambda_aware(&short, 5, 0.5);
    let multi = aspace.try_search_lambda_aware_multi(&short, 5, &alphas);
    assert!(matches!(
        single,
        Err(ArrowSpaceError::DimensionMismatch { .. })
    ));
    assert_eq!(
        multi.err().map(|e| e.to_string()),
        Some(
            ArrowSpaceError::DimensionMismatch {
                expected: aspace.nfeatures,
                got: aspace.nfeatures - 4,
            }
            .to_string()
        )
    );
}

#[test]
fn test_multi_hybrid_rejects_dimension_mismatch_without_panicking() {
    init();
    // The single-weight hybrid has no validation and panics inside the dot
    // product on a mismatched query. The multi form reports a typed error
    // instead: same results for valid input, no panic across the FFI.
    let (aspace, _gl) = fixture_plain(40);
    let short = ArrowItem::new(vec![1.0; aspace.nfeatures + 2].as_slice(), 0.5);

    let result = aspace.try_search_lambda_aware_hybrid_multi(&short, 5, &[0.5]);
    assert!(matches!(
        result,
        Err(ArrowSpaceError::DimensionMismatch { .. })
    ));
}

#[test]
fn test_multi_zero_norm_query_is_not_an_error() {
    init();
    let (aspace, _gl) = fixture_plain(40);
    let query = ArrowItem::new(vec![0.0; aspace.nfeatures].as_slice(), 0.5);

    let scan = aspace
        .try_search_lambda_aware_multi(&query, 5, &[0.0, 0.5, 1.0])
        .expect("zero-norm query blends lambda only");
    assert_eq!(scan.len(), 3);
    assert_eq!(scan[0].len(), 5);
    // alpha = 1 (pure cosine) yields all-zero scores but still returns k rows.
    assert!(scan[2].iter().all(|(_, s)| *s == 0.0));

    let hybrid = aspace
        .try_search_lambda_aware_hybrid_multi(&query, 5, &[0.0, 1.0])
        .expect("zero-norm query hybrid");
    assert_eq!(hybrid.len(), 2);
}

#[test]
fn test_multi_is_deterministic_across_repeated_calls() {
    init();
    let (aspace, gl) = fixture_plain(99);
    let raw = make_gaussian_hd(107, 0.6)[99].clone();
    let query = query_item(&aspace, &gl, &raw);
    let alphas = [0.15, 0.5, 0.85, 0.5];

    let first = aspace
        .try_search_lambda_aware_multi(&query, 12, &alphas)
        .unwrap();
    let second = aspace
        .try_search_lambda_aware_multi(&query, 12, &alphas)
        .unwrap();
    assert_eq!(first.len(), second.len());
    for (a, b) in first.iter().zip(second.iter()) {
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!((x.0, x.1.to_bits()), (y.0, y.1.to_bits()));
        }
    }

    let first = aspace
        .try_search_lambda_aware_hybrid_multi(&query, 12, &alphas)
        .unwrap();
    let second = aspace
        .try_search_lambda_aware_hybrid_multi(&query, 12, &alphas)
        .unwrap();
    assert_eq!(first, second);
}

#[test]
fn test_multi_weight_count_scales_against_repeated_calls() {
    init();
    // One, three and eight weights: each slot must equal its own repeated
    // single-weight call, including when the list holds repeated values.
    for n_weights in [1usize, 3, 8] {
        assert_matches_reference_for_weight_count(n_weights);
    }
}

fn assert_matches_reference_for_weight_count(n_weights: usize) {
    let (aspace, gl) = fixture_plain(80);
    let raw = make_gaussian_hd(84, 0.6)[80].clone();
    let query = query_item(&aspace, &gl, &raw);

    let alphas: Vec<f64> = (0..n_weights)
        .map(|w| (w as f64) * (1.0 / (n_weights as f64).max(1.0)))
        .collect();
    let alphas: Vec<f64> = alphas.iter().map(|a| a.clamp(0.0, 1.0)).collect();

    let actual = aspace
        .try_search_lambda_aware_multi(&query, 6, &alphas)
        .unwrap();
    assert_eq!(actual.len(), n_weights);
    assert_matches_reference(
        &actual,
        &reference_scan(&aspace, &query, &alphas, 6),
        &alphas,
        "scan/scale",
    );

    let actual = aspace
        .try_search_lambda_aware_hybrid_multi(&query, 6, &alphas)
        .unwrap();
    assert_matches_reference(
        &actual,
        &reference_hybrid(&aspace, &query, &alphas, 6),
        &alphas,
        "hybrid/scale",
    );
}

// ------------------------------------------------------------------
// Tier 2: CI-only scale and matrix sweeps.
//
// These keep the same bit-exact contract as tier 1 but at sizes where the
// debug build is too slow for a default `cargo test`. The integration job runs
// them with `cargo test --release --all-features -- --include-ignored`.
// ------------------------------------------------------------------

/// Deterministic wide fixture: `n` rows x `d` features, seed 3407.
fn fixture_wide(n: usize, d: usize) -> Vec<Vec<f64>> {
    make_moons_hd(n, 0.2, 0.05, d, 3407)
}

/// Scale sweep: parity at production-ish size, where Rayon splits the item
/// range into many more chunks than the tier-1 fixtures exercise.
#[test]
#[ignore = "ci-long: builds a 20k x 384 index and sweeps 5 weights x 3 k values x 2 policies; minutes in debug"]
fn test_multi_parity_sweep_at_scale() {
    init();
    let (n, d) = (20_000usize, 384usize);
    let rows = fixture_wide(n, d);
    let (aspace, gl) = ArrowSpaceBuilder::default()
        .with_lambda_graph(1.0, 5, 2, 2.0, None)
        .with_normalisation(true)
        .with_sparsity_check(false)
        .with_seed(3407)
        .build(rows.clone());
    assert_eq!(aspace.nitems, n);

    // Five deterministic queries: index rows nudged off the manifold, plus one
    // raw row so an exact duplicate is in the candidate set.
    let picks = [0usize, n / 4, n / 2, 3 * n / 4, n - 1];
    let alphas = [0.0, 0.15, 0.5, 0.5, 1.0]; // duplicate weight on purpose

    for (qi, &pick) in picks.iter().enumerate() {
        let raw: Vec<f64> = if qi == 0 {
            rows[pick].clone()
        } else {
            rows[pick].iter().map(|x| x * 1.02 + 0.001).collect()
        };
        let query = query_item(&aspace, &gl, &raw);

        for &k in [1usize, 10, 200].iter() {
            let scan = aspace
                .try_search_lambda_aware_multi(&query, k, &alphas)
                .expect("multi scan at scale");
            assert_matches_reference(
                &scan,
                &reference_scan(&aspace, &query, &alphas, k),
                &alphas,
                &format!("scale/scan q{qi} k{k}"),
            );

            let hybrid = aspace
                .try_search_lambda_aware_hybrid_multi(&query, k, &alphas)
                .expect("multi hybrid at scale");
            assert_matches_reference(
                &hybrid,
                &reference_hybrid(&aspace, &query, &alphas, k),
                &alphas,
                &format!("scale/hybrid q{qi} k{k}"),
            );
        }
    }
}

/// Determinism at scale under repeated calls: the parallel reduction must not
/// drift with thread scheduling.
#[test]
#[ignore = "ci-long: builds a 20k x 384 index and repeats the fused hybrid 5 times"]
fn test_multi_hybrid_is_deterministic_at_scale() {
    init();
    let (n, d) = (20_000usize, 384usize);
    let rows = fixture_wide(n, d);
    let (aspace, gl) = ArrowSpaceBuilder::default()
        .with_lambda_graph(1.0, 5, 2, 2.0, None)
        .with_normalisation(true)
        .with_sparsity_check(false)
        .with_seed(3407)
        .build(rows.clone());

    let raw: Vec<f64> = rows[n / 3].iter().map(|x| x * 1.01).collect();
    let query = query_item(&aspace, &gl, &raw);
    let alphas = [0.1, 0.4, 0.4, 0.9];

    let first = aspace
        .try_search_lambda_aware_hybrid_multi(&query, 50, &alphas)
        .unwrap();
    for _ in 0..4 {
        let again = aspace
            .try_search_lambda_aware_hybrid_multi(&query, 50, &alphas)
            .unwrap();
        assert_eq!(first, again, "fused hybrid drifted across runs");
    }
    assert_matches_reference(
        &first,
        &reference_hybrid(&aspace, &query, &alphas, 50),
        &alphas,
        "scale/determinism",
    );
}

/// Full matrix over the exposed entry points: every policy, handle method,
/// weight-list shape and k boundary, on three build variants (plain, projected,
/// energy). Slow because it rebuilds indexes per variant and walks them for each
/// reference call.
#[test]
#[ignore = "ci-long: rebuilds three index variants and runs the full entry-point x k x weight matrix over each"]
fn test_multi_entry_point_matrix() {
    init();
    let weight_sets: [(&str, Vec<f64>); 4] = [
        ("single", vec![0.7]),
        ("ordered", vec![1.0, 0.25, 0.75]),
        ("duplicated", vec![0.5, 0.5, 0.5]),
        ("empty", vec![]),
    ];

    // Plain, projected and energy builds: same matrix, different prepare paths.
    let plain_rows = fixture_wide(600, 96);
    let (plain, plain_gl) = ArrowSpaceBuilder::default()
        .with_lambda_graph(1.0, 5, 2, 2.0, None)
        .with_normalisation(true)
        .with_sparsity_check(false)
        .with_dims_reduction(false, None)
        .with_seed(3407)
        .build(plain_rows.clone());
    let (projected, projected_gl) = ArrowSpaceBuilder::default()
        .with_lambda_graph(1.0, 6, 2, 2.0, None)
        .with_normalisation(true)
        .with_sparsity_check(false)
        .with_dims_reduction(true, Some(0.4))
        .with_seed(3407)
        .build(plain_rows);
    let mut energy_builder = ArrowSpaceBuilder::new()
        .with_seed(3407)
        .with_lambda_graph(0.25, 5, 1, 2.0, None)
        .with_dims_reduction(true, Some(0.3))
        .with_inline_sampling(None);
    let (energy, energy_gl) = energy_builder.build_energy(
        make_energy_test_dataset(400, 96, 3407),
        EnergyParams::new(&energy_builder),
    );

    for (label, aspace, gl) in [
        ("plain", &plain, &plain_gl),
        ("projected", &projected, &projected_gl),
        ("energy", &energy, &energy_gl),
    ] {
        // A query derived from the index's own rows, nudged off the manifold so
        // it is not an exact duplicate of one item.
        let raw: Vec<f64> = aspace
            .get_item(aspace.nitems / 2)
            .item
            .iter()
            .map(|x| x * 1.02)
            .collect();
        let lambda = aspace.try_prepare_query_item(&raw, gl).unwrap_or(0.5);
        let query = ArrowItem::new(raw.as_slice(), lambda);

        // k = 0, 1, 2, a mid-range value, exactly nitems, and beyond it.
        for &k in [0usize, 1, 2, 17, aspace.nitems, aspace.nitems + 3].iter() {
            for (wn, alphas) in weight_sets.iter() {
                let tag = format!("{label}/{wn}/k{k}");

                let scan = aspace
                    .try_search_lambda_aware_multi(&query, k, alphas)
                    .expect("matrix scan");
                assert_eq!(scan.len(), alphas.len(), "{tag}: scan slots");
                assert_matches_reference(
                    &scan,
                    &reference_scan(aspace, &query, alphas, k),
                    alphas,
                    &format!("{tag} scan"),
                );

                let hybrid = aspace
                    .try_search_lambda_aware_hybrid_multi(&query, k, alphas)
                    .expect("matrix hybrid");
                assert_eq!(hybrid.len(), alphas.len(), "{tag}: hybrid slots");
                assert_matches_reference(
                    &hybrid,
                    &reference_hybrid(aspace, &query, alphas, k),
                    alphas,
                    &format!("{tag} hybrid"),
                );
            }
        }
    }
}
