//! Cross-feature acceptance: multi-weight search over appended rows.
//!
//! This file is the integration gate between two v0.31 features that were
//! developed independently: the `append` primitive (#196, promotes new rows
//! into the stored arrays with frozen-graph lambda) and the multi-weight
//! search path (#198, one fused item walk for several blend weights). Each
//! feature's own suite proves its semantics in isolation; nothing else pins
//! that they compose: appended rows must be visible, scored, and bit-identical
//! through the fused paths exactly as through repeated single-weight calls.
//!
//! The design reason this composition is interesting: #196 changes `nitems`
//! and the lambda vector in place, and #198 deliberately exposes no mutable
//! prepared-state cache so that a `PreparedSearch` cannot straddle a
//! promotion. The compile-time half of that guarantee is pinned by the
//! `compile_fail` doctest in `src/search/multiweight.rs`; the tests here pin
//! the runtime half.
//!
//! All tests are tier 1 (fast, deterministic, seed 3407).

use super::*;
use crate::append::{AppendDegeneratePolicy, RecomputeStrategy};
use crate::builder::ArrowSpaceBuilder;
use crate::core::{ArrowItem, ArrowSpace};
use crate::graph::GraphLaplacian;
use crate::search::multiweight::MultiSearchResults;
use rand::RngExt;
use rand::SeedableRng;

const SEED: u64 = 3407;
const DIMS: usize = 12;

fn unit(v: &[f64]) -> Vec<f64> {
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.iter().map(|x| x / n).collect()
}

/// `n` unit-norm rows spread over `clusters` Gaussian blobs, same generator
/// shape as the append suite. Distinct seeds give disjoint content, so
/// appended rows are always new vectors.
fn blob_rows(n: usize, clusters: usize, noise: f64, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let centers: Vec<Vec<f64>> = (0..clusters)
        .map(|_| {
            unit(
                &(0..DIMS)
                    .map(|_| rng.random_range(-1.0..1.0))
                    .collect::<Vec<f64>>(),
            )
        })
        .collect();
    (0..n)
        .map(|i| {
            let c = &centers[i % clusters];
            unit(
                &(0..DIMS)
                    .map(|j| c[j] + noise * rng.random_range(-1.0..1.0))
                    .collect::<Vec<f64>>(),
            )
        })
        .collect()
}

/// Healthy small index plus a disjoint batch of fresh rows, mirroring the
/// append suite's fixture (eps 1.5 keeps the graph non-degenerate).
fn fixture_with_fresh() -> (ArrowSpace, GraphLaplacian, Vec<Vec<f64>>) {
    let base = blob_rows(80, 4, 0.12, SEED);
    let (mut aspace, gl) = ArrowSpaceBuilder::new()
        .with_seed(SEED)
        .with_lambda_graph(1.5, 12, 6, 2.0, None)
        .with_sparsity_check(false)
        .build(base);
    assert!(
        aspace.degenerate_lambda_count() <= 1,
        "fixture is eps-degenerate"
    );
    let fresh = blob_rows(16, 4, 0.12, SEED + 1);
    let summary = aspace
        .try_append_items(&fresh, &gl, AppendDegeneratePolicy::Error)
        .expect("append must accept finite, dimension-correct rows");
    assert_eq!(summary.added, fresh.len());
    assert_eq!(aspace.nitems, summary.nitems);
    (aspace, gl, fresh)
}

/// Query drawn from `rows` with a guaranteed non-degenerate prepared
/// lambda. Every index carries at least one stored lambda normalising to
/// exactly 0.0 (normalise_lambdas maps the minimum there), and the scan
/// entry points reject degenerate queries by policy, so a probe that
/// happens to hit one must advance to the next row.
fn probe_item(
    aspace: &ArrowSpace,
    gl: &GraphLaplacian,
    rows: &[Vec<f64>],
) -> Option<(usize, ArrowItem)> {
    rows.iter()
        .enumerate()
        .find_map(|(j, raw)| match aspace.try_prepare_query_item(raw, gl) {
            Ok(l) if l > 0.0 => Some((j, ArrowItem::new(raw, l))),
            _ => None,
        })
}

/// Reference: repeated single-weight scan calls, the pre-#198 usage.
fn reference_scan(
    aspace: &ArrowSpace,
    query: &ArrowItem,
    k: usize,
    alphas: &[f64],
) -> MultiSearchResults {
    alphas
        .iter()
        .map(|&a| aspace.try_search_lambda_aware(query, k, a).unwrap())
        .collect()
}

/// Reference: repeated single-weight hybrid calls, the pre-#198 usage.
fn reference_hybrid(
    aspace: &ArrowSpace,
    query: &ArrowItem,
    k: usize,
    alphas: &[f64],
) -> MultiSearchResults {
    alphas
        .iter()
        .map(|&a| aspace.search_lambda_aware_hybrid(query, k, a))
        .collect()
}

fn assert_bitwise(actual: &MultiSearchResults, expected: &MultiSearchResults, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: one set per weight");
    for (w, (got, want)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(got.len(), want.len(), "{what}: slot {w} length");
        for (r, ((gi, gs), (wi, wsc))) in got.iter().zip(want).enumerate() {
            assert_eq!(gi, wi, "{what}: slot {w} rank {r} index");
            assert_eq!(
                gs.to_bits(),
                wsc.to_bits(),
                "{what}: slot {w} rank {r} score bits"
            );
        }
    }
}

/// The headline composition: a self-query of an appended row must return the
/// appended index through both fused entry points, and both must match the
/// repeated single-weight references bit-for-bit.
#[test]
fn multiweight_paths_find_and_match_appended_rows() {
    let (aspace, gl, fresh) = fixture_with_fresh();
    let base_n = aspace.nitems - fresh.len();
    let alphas = [0.0, 0.5, 1.0];
    let (j, item) =
        probe_item(&aspace, &gl, &fresh).expect("one appended row must prepare non-degenerate");
    let probe = base_n + j;

    let scan = aspace
        .try_search_lambda_aware_multi(&item, 10, &alphas)
        .expect("fused scan over appended index");
    assert_bitwise(
        &scan,
        &reference_scan(&aspace, &item, 10, &alphas),
        "fused scan",
    );
    let hybrid = aspace
        .try_search_lambda_aware_hybrid_multi(&item, 10, &alphas)
        .expect("fused hybrid over appended index");
    assert_bitwise(
        &hybrid,
        &reference_hybrid(&aspace, &item, 10, &alphas),
        "fused hybrid",
    );

    // Self-retrieval: the appended row is its own best match at the pure
    // cosine end (alpha 1.0), proving the promoted arrays are scanned.
    let cosine_slot = &scan[alphas.iter().position(|&a| a == 1.0).unwrap()];
    assert_eq!(
        cosine_slot.first().map(|(i, _)| *i),
        Some(probe),
        "appended row must self-retrieve at alpha 1.0"
    );
}

/// The prepared path across a promotion: handles are taken only after
/// promotion, and a freshly prepared handle on an appended row agrees with
/// the direct multi API. The gate strategy reclassifies accrued state without
/// ever rebuilding, so the same index answers both calls identically.
#[test]
fn prepared_handles_take_promoted_state_after_append() {
    let (mut aspace, gl, fresh) = fixture_with_fresh();
    aspace.set_recompute_strategy(RecomputeStrategy::Ratio(0.1));
    // 16 rows over 80 = 20% growth: the gate reports due, nothing rebuilds.
    let (pending, committed, due) = aspace.recompute_status();
    assert!(
        pending >= committed / 5 && due,
        "gate must report due: {pending}/{committed}"
    );

    let (j, _) =
        probe_item(&aspace, &gl, &fresh).expect("one appended row must prepare non-degenerate");
    let raw = &fresh[j];
    let prepared = aspace
        .try_prepare_multi_search(raw, &gl)
        .expect("prepare on appended index");
    let alphas = [0.35, 0.65];
    let via_prepared = prepared
        .try_search_multi(8, &alphas)
        .expect("prepared multi scan on appended index");
    let via_direct = aspace
        .try_search_lambda_aware_multi(prepared.query_item(), 8, &alphas)
        .expect("direct multi scan");
    assert_bitwise(&via_prepared, &via_direct, "prepared vs direct");

    let via_prepared_h = prepared
        .try_search_hybrid_multi(8, &alphas)
        .expect("prepared multi hybrid on appended index");
    let via_direct_h = aspace
        .try_search_lambda_aware_hybrid_multi(prepared.query_item(), 8, &alphas)
        .expect("direct multi hybrid");
    assert_bitwise(
        &via_prepared_h,
        &via_direct_h,
        "prepared vs direct (hybrid)",
    );

    // A second promotion must not disturb results drawn before it: recompute
    // status accrues, but the frozen-graph arrays already answered above.
    let more = blob_rows(8, 4, 0.12, SEED + 2);
    let n_before = aspace.nitems;
    aspace
        .try_append_items(&more, &gl, AppendDegeneratePolicy::Error)
        .expect("second batch appends");
    assert_eq!(aspace.nitems, n_before + more.len());
    assert!(
        aspace.recompute_status().2,
        "gate stays due, nothing rebuilt"
    );
}

/// Duplicate weights and ordering survive the promotion unchanged: the
/// appended rows widen the scan, but the per-slot semantics pinned by the
/// #198 suite (order preserved, duplicates as separate sets) hold on the
/// grown index too.
#[test]
fn duplicate_weights_and_order_survive_promotion() {
    let (aspace, gl, fresh) = fixture_with_fresh();
    let alphas = [0.7, 0.2, 0.7, 1.0];
    let (_j, item) =
        probe_item(&aspace, &gl, &fresh).expect("one appended row must prepare non-degenerate");
    let multi = aspace
        .try_search_lambda_aware_multi(&item, 12, &alphas)
        .expect("multi scan with duplicates on appended index");
    assert_eq!(multi.len(), alphas.len(), "one set per requested weight");
    assert_bitwise(
        &multi,
        &reference_scan(&aspace, &item, 12, &alphas),
        "duplicated alphas",
    );
    // Equal weights answer identically; distinct weights must not collapse.
    assert_eq!(multi[0], multi[2], "duplicate weight slots must agree");
    assert_ne!(multi[1], multi[3], "distinct weights must not collapse");
}
