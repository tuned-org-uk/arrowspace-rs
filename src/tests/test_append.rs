//! #196 -- the frozen-graph append primitive: immediate promotion, recompute-gate
//! accounting, and queryability of appended rows.
//!
//! This module is the acceptance gate of the issue, including the promoted
//! reference experiment (`append_experiment.rs` methodology): build a base
//! index, score fresh rows against the frozen graph, promote them, then compare
//! against a full rebuild by **vector identity** -- indices are not comparable
//! across the two instances.
//!
//! Two tiers:
//!
//! - **Tier 1 (default `cargo test`)**: everything correctness-critical on small
//!   fixtures -- promotion semantics, all-or-nothing batches, both degenerate
//!   policies, the recompute gate, bit reproducibility, and the `storage`
//!   round-trip (see `crate::storage::tests::test_append_storage`). Runs in
//!   seconds.
//! - **Tier 2 (`#[ignore = "ci-long: ..."]`)**: the issue's scale. Overlap and
//!   self-recall acceptance at 10500x384, and determinism at 5000x128. The
//!   integration job runs them with
//!   `cargo test --release --all-features -- --include-ignored`.
//!
//! Seed 3407 everywhere, per the house rule.

use crate::append::{AppendDegeneratePolicy, RecomputeStrategy};
use crate::builder::ArrowSpaceBuilder;
use crate::core::{ArrowItem, ArrowSpace};
use crate::error::ArrowSpaceError;
use crate::graph::GraphLaplacian;
use rand::{RngExt, SeedableRng};
use smartcore::linalg::basic::arrays::{Array, Array2};

const SEED: u64 = 3407;

// -------------------- fixtures --------------------

/// L2-normalised vector: the shape embedding datasets arrive in.
fn unit(v: &[f64]) -> Vec<f64> {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    v.iter().map(|x| x / norm).collect()
}

/// `n` unit-norm rows spread over `clusters` Gaussian blobs in `dims`
/// dimensions. Rows drawn from different seeds never coincide, so appended
/// rows are always new content.
fn blob_rows(n: usize, dims: usize, clusters: usize, noise: f64, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let centers: Vec<Vec<f64>> = (0..clusters)
        .map(|_| {
            unit(
                &(0..dims)
                    .map(|_| rng.random_range(-1.0..1.0))
                    .collect::<Vec<f64>>(),
            )
        })
        .collect();
    (0..n)
        .map(|i| {
            let c = &centers[i % clusters];
            unit(
                &(0..dims)
                    .map(|j| c[j] + noise * rng.random_range(-1.0..1.0))
                    .collect::<Vec<f64>>(),
            )
        })
        .collect()
}

/// Small, fast, healthy index used by the semantics tests.
fn small_fixture() -> (Vec<Vec<f64>>, ArrowSpace, GraphLaplacian) {
    let rows = blob_rows(80, 12, 4, 0.12, SEED);
    let (aspace, gl) = ArrowSpaceBuilder::new()
        .with_seed(SEED)
        .with_lambda_graph(1.5, 12, 6, 2.0, None)
        .with_sparsity_check(false)
        .build(rows.clone());
    // `normalise_lambdas` maps the minimum lambda onto exactly 0.0, so a healthy
    // index always has one lambda that `degenerate_lambda_count` counts. More
    // than that means the fixture is eps-degenerate (see the crate's eps trap).
    assert!(
        aspace.degenerate_lambda_count() <= 1,
        "fixture is eps-degenerate: {} of {} lambdas are ~0",
        aspace.degenerate_lambda_count(),
        aspace.nitems
    );
    (rows, aspace, gl)
}

/// Fresh rows for `aspace`: correct width, never already stored.
fn fresh_rows(aspace: &ArrowSpace, count: usize) -> Vec<Vec<f64>> {
    blob_rows(count, aspace.nfeatures, 4, 0.12, SEED + 1)
}

/// Content identity of stored row `i`: the raw f64 bits of its vector.
fn row_key(aspace: &ArrowSpace, i: usize) -> Vec<u64> {
    aspace
        .data
        .get_row(i)
        .iterator(0)
        .map(|x| x.to_bits())
        .collect()
}

fn row_keys(aspace: &ArrowSpace, hits: &[(usize, f64)]) -> Vec<Vec<u64>> {
    hits.iter().map(|(i, _)| row_key(aspace, *i)).collect()
}

fn overlap_at_k(a: &[Vec<u64>], b: &[Vec<u64>], k: usize) -> f64 {
    let hits = a
        .iter()
        .take(k)
        .filter(|x| b.iter().take(k).any(|y| y == *x))
        .count();
    hits as f64 / k as f64
}

/// Query `row` on both instances and return the two top-k hit lists as
/// row-content keys.
fn query_both(
    appended: &ArrowSpace,
    gl: &GraphLaplacian,
    rebuilt: &ArrowSpace,
    rgl: &GraphLaplacian,
    row: &[f64],
    k: usize,
    alpha: f64,
) -> (Vec<Vec<u64>>, Vec<Vec<u64>>) {
    let lam = appended
        .try_prepare_query_item(row, gl)
        .expect("query lambda on the appended index");
    let hits = appended
        .try_search_lambda_aware(&ArrowItem::new(row, lam), k, alpha)
        .expect("search on the appended index");

    let rlam = rebuilt
        .try_prepare_query_item(row, rgl)
        .expect("query lambda on the rebuilt index");
    let rhits = rebuilt
        .try_search_lambda_aware(&ArrowItem::new(row, rlam), k, alpha)
        .expect("search on the rebuilt index");

    (row_keys(appended, &hits), row_keys(rebuilt, &rhits))
}

// -------------------- promotion semantics --------------------

#[test]
fn append_promotes_rows_into_stored_arrays() {
    let (rows, mut aspace, gl) = small_fixture();
    let n0 = rows.len();
    let base_lambdas = aspace.lambdas.clone();
    let fresh = fresh_rows(&aspace, 4);

    aspace
        .try_append_items(&fresh, &gl, AppendDegeneratePolicy::Error)
        .expect("fresh rows score against the frozen graph");

    assert_eq!(aspace.nitems, n0 + 4, "nitems grows by the batch size");
    assert_eq!(aspace.lambdas.len(), aspace.nitems, "one lambda per row");
    assert_eq!(
        aspace.data.shape(),
        (aspace.nitems, aspace.nfeatures),
        "flat storage matches nitems x nfeatures"
    );
    assert_eq!(
        aspace.lambdas_sorted.to_vec().len(),
        aspace.nitems,
        "sorted index covers base + appended rows"
    );
    assert_eq!(
        aspace.data.shape().1,
        aspace.nfeatures,
        "row width is unchanged"
    );

    // Frozen graph: base lambdas and the normalisation stats do not move.
    assert_eq!(
        aspace.lambdas[..n0],
        base_lambdas[..],
        "a base lambda moved"
    );

    // Appended rows are stored verbatim, in order, with finite lambdas inside
    // the stored normalisation range.
    for (offset, row) in fresh.iter().enumerate() {
        let item = aspace.get_item(n0 + offset);
        assert_eq!(&item.item, row, "row {offset} not promoted verbatim");
        assert!(item.lambda.is_finite(), "appended lambda is not finite");
        assert!(
            (0.0..=1.0).contains(&item.lambda),
            "appended lambda {} escaped the stored [0, 1] range",
            item.lambda
        );
    }
}

#[test]
fn append_summary_reports_counts_and_gate() {
    let (rows, mut aspace, gl) = small_fixture();
    let fresh = fresh_rows(&aspace, 5);

    let summary = aspace
        .try_append_items(&fresh, &gl, AppendDegeneratePolicy::Error)
        .expect("append");

    assert_eq!(summary.added, 5);
    assert_eq!(summary.nitems, rows.len() + 5);
    assert_eq!(summary.appended_since_recompute, 5);
    assert_eq!(summary.degenerate_raw_stored, 0);
    // 5 / 80 = 0.0625 < 0.1: the ratio gate has not tripped.
    assert!(!summary.recompute_due, "gate must not trip below the ratio");
    assert_eq!(aspace.recompute_status(), (5, rows.len(), false));
}

#[test]
fn append_is_all_or_nothing_on_dimension_mismatch() {
    let (_rows, mut aspace, gl) = small_fixture();
    let n0 = aspace.nitems;
    let lambdas = aspace.lambdas.clone();
    let sorted = aspace.lambdas_sorted.to_vec();

    let mut batch = fresh_rows(&aspace, 3);
    batch[1].push(0.5); // wrong width, second row

    let err = aspace
        .try_append_items(&batch, &gl, AppendDegeneratePolicy::Error)
        .expect_err("a wrong-width row must fail the whole call");
    assert_eq!(
        err,
        ArrowSpaceError::DimensionMismatch {
            expected: aspace.nfeatures,
            got: aspace.nfeatures + 1,
        }
    );

    assert_eq!(aspace.nitems, n0, "no promotion on a failed call");
    assert_eq!(aspace.lambdas, lambdas, "no lambda written");
    assert_eq!(
        aspace.lambdas_sorted.to_vec(),
        sorted,
        "sorted index intact"
    );
    assert_eq!(aspace.recompute_status().0, 0, "gate did not accrue");
}

#[test]
fn append_rejects_non_finite_rows_without_promotion() {
    let (_rows, mut aspace, gl) = small_fixture();
    let n0 = aspace.nitems;

    let mut batch = fresh_rows(&aspace, 2);
    batch[0][3] = f64::NAN;

    let err = aspace
        .try_append_items(&batch, &gl, AppendDegeneratePolicy::Error)
        .expect_err("NaN rows are not indexable");
    assert_eq!(err, ArrowSpaceError::NonFiniteQuery);
    assert_eq!(aspace.nitems, n0);
    assert_eq!(aspace.recompute_status().0, 0);
}

#[test]
fn append_rejects_empty_batch() {
    let (_rows, mut aspace, gl) = small_fixture();
    let err = aspace
        .try_append_items(&[], &gl, AppendDegeneratePolicy::Error)
        .expect_err("an empty batch is a caller bug, not a no-op");
    assert_eq!(err, ArrowSpaceError::EmptyItems);
    assert_eq!(aspace.recompute_status().0, 0);
}

#[test]
fn append_requires_the_stored_matrix() {
    let (_rows, mut aspace, gl) = small_fixture();
    let n0 = aspace.nitems;
    aspace.drop_data();

    let err = aspace
        .try_append_items(&[vec![0.1; 12]], &gl, AppendDegeneratePolicy::Error)
        .expect_err("append needs the raw matrix in memory");
    assert!(
        matches!(err, ArrowSpaceError::InvalidConfig { .. }),
        "expected a typed config error, got {err:?}"
    );
    assert_eq!(aspace.nitems, n0, "nothing promoted");
}

#[test]
fn append_rebuilds_sorted_index_from_the_full_lambda_vector() {
    let (_rows, mut aspace, gl) = small_fixture();
    let fresh = fresh_rows(&aspace, 3);
    aspace
        .try_append_items(&fresh, &gl, AppendDegeneratePolicy::Error)
        .expect("append");

    // The sorted index is reset before the rebuild, so it holds exactly one
    // entry per row: no duplicates of the base entries.
    let indexed = aspace.lambdas_sorted.to_vec();
    assert_eq!(indexed.len(), aspace.nitems, "one entry per row");

    let mut expected: Vec<(f64, usize)> = aspace
        .lambdas
        .iter()
        .copied()
        .enumerate()
        .map(|(i, l)| (l, i))
        .collect();
    let mut got = indexed.clone();
    expected.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    got.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    assert_eq!(
        got, expected,
        "sorted index disagrees with the lambda vector"
    );
}

#[test]
fn append_twice_accrues_and_promotes_in_order() {
    let (rows, mut aspace, gl) = small_fixture();
    let boundary = rows.len();
    let first = fresh_rows(&aspace, 2);
    let second = fresh_rows(&aspace, 3);

    aspace
        .try_append_items(&first, &gl, AppendDegeneratePolicy::Error)
        .expect("first batch");
    let s2 = aspace
        .try_append_items(&second, &gl, AppendDegeneratePolicy::Error)
        .expect("second batch");

    assert_eq!(s2.added, second.len());
    assert_eq!(s2.nitems, boundary + first.len() + second.len());
    assert_eq!(
        s2.appended_since_recompute,
        first.len() + second.len(),
        "accrual is cumulative across calls"
    );

    let tail: Vec<Vec<f64>> = first.iter().chain(second.iter()).cloned().collect();
    for (offset, row) in tail.iter().enumerate() {
        assert_eq!(
            aspace.get_item(boundary + offset).item,
            *row,
            "row {offset} promoted out of order"
        );
    }
}

// -------------------- degenerate lambda policy --------------------

/// An all-zero row scores lambda 0: the read-out short-circuits on a zero
/// vector, which is exactly the degenerate case the policy governs.
#[test]
fn degenerate_row_error_policy_promotes_nothing() {
    let (_rows, mut aspace, gl) = small_fixture();
    let n0 = aspace.nitems;
    let lambdas = aspace.lambdas.clone();
    let shape = aspace.data.shape();

    let mut batch = fresh_rows(&aspace, 1);
    let zero_row = vec![0.0; aspace.nfeatures];
    batch.push(zero_row);

    let err = aspace
        .try_append_items(&batch, &gl, AppendDegeneratePolicy::Error)
        .expect_err("a degenerate row must fail under Error policy");
    assert!(
        matches!(err, ArrowSpaceError::DegenerateLambda { raw } if raw.abs() < 1e-12),
        "expected a typed degenerate-lambda error, got {err:?}"
    );

    // Nothing promoted: not even the healthy row that led the batch.
    assert_eq!(aspace.nitems, n0);
    assert_eq!(aspace.data.shape(), shape);
    assert_eq!(aspace.lambdas, lambdas);
    assert_eq!(aspace.recompute_status().0, 0);
}

#[test]
fn degenerate_row_allow_raw_stores_and_counts_the_raw_lambda() {
    let (_rows, mut aspace, gl) = small_fixture();
    let n0 = aspace.nitems;
    let base_degenerate = aspace.degenerate_lambda_count();

    let mut batch = fresh_rows(&aspace, 2);
    let zero_row = vec![0.0; aspace.nfeatures];
    batch.push(zero_row.clone());

    let summary = aspace
        .try_append_items(&batch, &gl, AppendDegeneratePolicy::AllowRaw)
        .expect("AllowRaw accepts the batch");

    assert_eq!(summary.added, 3, "the whole batch is promoted");
    assert_eq!(summary.degenerate_raw_stored, 1, "one raw lambda stored");
    assert_eq!(
        summary.appended_since_recompute, 3,
        "degenerate rows still accrue against the gate"
    );
    assert_eq!(aspace.nitems, n0 + 3);

    let stored = aspace.get_item(n0 + 2);
    assert_eq!(stored.item, zero_row, "the stored row is the zero row");
    assert!(
        stored.lambda.abs() < 1e-12,
        "AllowRaw must store the raw lambda, got {}",
        stored.lambda
    );
    assert_eq!(
        aspace.degenerate_lambda_count(),
        base_degenerate + 1,
        "the raw lambda is visible to the existing degenerate counter"
    );
    assert_eq!(aspace.lambdas_sorted.to_vec().len(), n0 + 3);
    assert_eq!(
        aspace.append_state.last_degenerate_policy,
        AppendDegeneratePolicy::AllowRaw
    );
}

#[test]
fn defaults_match_the_issue() {
    assert_eq!(
        AppendDegeneratePolicy::default(),
        AppendDegeneratePolicy::Error
    );
    assert_eq!(RecomputeStrategy::default(), RecomputeStrategy::Ratio(0.1));
}

// -------------------- search entry points --------------------

#[test]
fn appended_rows_are_queryable_through_every_search_entry_point() {
    let (_rows, mut aspace, gl) = small_fixture();
    let fresh = fresh_rows(&aspace, 4);
    let n0 = aspace.nitems;
    aspace
        .try_append_items(&fresh, &gl, AppendDegeneratePolicy::Error)
        .expect("append");

    let q = &fresh[0];
    let lambda = aspace
        .try_prepare_query_item(q, &gl)
        .expect("query lambda against the frozen graph");
    let query = ArrowItem::new(q, lambda);

    // try_search_lambda_aware: the appended row is its own best match.
    let hits = aspace
        .try_search_lambda_aware(&query, 5, 0.7)
        .expect("lambda-aware search");
    assert_eq!(hits[0].0, n0, "appended row must be its own top hit");

    // search_lambda_aware_hybrid: same through the semantic-recall union.
    let hybrid = aspace.search_lambda_aware_hybrid(&query, 5, 0.7);
    assert_eq!(hybrid[0].0, n0, "hybrid search must surface appended rows");

    // search_linear_sorted: the sorted-index band must know the new lambdas.
    // k spans the whole index because range_bylambda returns the band in
    // ascending lambda order, not by distance from the query.
    let sorted = aspace.search_linear_sorted(q, &gl, aspace.nitems);
    assert!(
        !sorted.is_empty() && sorted.iter().any(|(i, _)| *i == n0),
        "sorted-index search missed the appended row: {sorted:?}"
    );

    // range_search: the lambda window includes the appended row.
    let range = aspace.range_search(&query, &gl, 0.05);
    assert!(
        range.iter().any(|(i, _)| *i == n0),
        "range search missed the appended row"
    );

    // get_item: the promoted row is addressable and carries its lambda.
    let item = aspace.get_item(n0);
    assert_eq!(item.item, *q);
    assert_eq!(item.lambda, lambda);

    // The deprecated infallible wrapper behaves the same (it delegates to the
    // try_ variant; pyarrowspace still calls it).
    #[allow(deprecated)]
    let legacy = aspace.search_lambda_aware(&query, 5, 0.7);
    assert_eq!(
        legacy[0].0, n0,
        "the deprecated wrapper must also see the row"
    );

    // k_nearest_by_lambda: the expanding-window read-out over the rebuilt index.
    let nearest =
        aspace
            .lambdas_sorted
            .k_nearest_by_lambda(lambda, 5, gl.graph_params.p, None, 1.7, 10.0);
    assert!(
        nearest.iter().any(|(i, _, _)| *i == n0),
        "k_nearest_by_lambda missed the appended row: {nearest:?}"
    );
}

#[test]
fn base_row_queries_survive_the_promotion() {
    let (rows, mut aspace, gl) = small_fixture();
    let fresh = fresh_rows(&aspace, 4);
    aspace
        .try_append_items(&fresh, &gl, AppendDegeneratePolicy::Error)
        .expect("append");

    let q = &rows[7];
    let lambda = aspace
        .try_prepare_query_item(q, &gl)
        .expect("base query lambda");
    let hits = aspace
        .try_search_lambda_aware(&ArrowItem::new(q, lambda), 3, 0.7)
        .expect("search");
    assert_eq!(hits[0].0, 7, "a base row lost its own top hit");
}

// -------------------- recompute gate --------------------

#[test]
fn gate_ratio_flips_at_threshold_and_never_rebuilds() {
    let (rows, mut aspace, gl) = small_fixture();
    let committed = rows.len();
    assert_eq!(aspace.recompute_status(), (0, committed, false));
    assert_eq!(
        aspace.append_state.strategy,
        RecomputeStrategy::Ratio(0.1),
        "a fresh index starts on the default gate"
    );

    let fresh = fresh_rows(&aspace, committed / 10 + 1);
    let threshold = committed.div_ceil(10);
    for (i, row) in fresh.iter().enumerate() {
        let summary = aspace
            .try_append_items(
                std::slice::from_ref(row),
                &gl,
                AppendDegeneratePolicy::Error,
            )
            .expect("append one row");
        assert_eq!(summary.appended_since_recompute, i + 1);
        assert_eq!(
            summary.recompute_due,
            i + 1 >= threshold,
            "gate flipped at the wrong accrual ({})",
            i + 1
        );
    }

    // Reporting only: the graph stays frozen and no recompute is accounted.
    assert_eq!(gl.nnodes, committed, "graph must stay frozen");
    assert_eq!(aspace.append_state.recompute_count, 0);
    assert!(aspace.nitems > gl.nnodes, "graph-stale state is supported");
    assert!(aspace.recompute_status().2, "the gate stays tripped");
}

#[test]
fn gate_count_strategy_uses_an_absolute_threshold() {
    let (_rows, mut aspace, gl) = small_fixture();
    aspace.set_recompute_strategy(RecomputeStrategy::Count(2));

    let fresh = fresh_rows(&aspace, 2);
    let first = aspace
        .try_append_items(&fresh[..1], &gl, AppendDegeneratePolicy::Error)
        .expect("append 1");
    assert!(!first.recompute_due, "1 < 2");
    let second = aspace
        .try_append_items(&fresh[1..], &gl, AppendDegeneratePolicy::Error)
        .expect("append 2");
    assert!(second.recompute_due, "2 >= 2 trips the count gate");
}

#[test]
fn gate_manual_never_reports_due() {
    let (rows, mut aspace, gl) = small_fixture();
    aspace.set_recompute_strategy(RecomputeStrategy::Manual);

    let fresh = fresh_rows(&aspace, rows.len() / 2);
    let summary = aspace
        .try_append_items(&fresh, &gl, AppendDegeneratePolicy::Error)
        .expect("large append");

    assert_eq!(summary.added, fresh.len());
    assert_eq!(summary.nitems, rows.len() + fresh.len());
    assert!(!summary.recompute_due, "Manual never trips");
    assert_eq!(aspace.recompute_status().0, fresh.len());
}

#[test]
fn set_recompute_strategy_reclassifies_accrued_state() {
    let (rows, mut aspace, gl) = small_fixture();
    let fresh = fresh_rows(&aspace, 9);

    aspace
        .try_append_items(&fresh, &gl, AppendDegeneratePolicy::Error)
        .expect("append");
    assert!(aspace.recompute_status().2, "9 / 80 > 0.1 trips Ratio(0.1)");

    // A stricter gate reclassifies the same accrual as not due.
    aspace.set_recompute_strategy(RecomputeStrategy::Count(100));
    assert_eq!(
        aspace.recompute_status(),
        (9, rows.len(), false),
        "pending and committed must survive a strategy change"
    );
}

#[test]
fn recompute_count_is_carried_for_the_caller() {
    let (rows, mut aspace, gl) = small_fixture();
    let fresh = fresh_rows(&aspace, 9);
    aspace
        .try_append_items(&fresh, &gl, AppendDegeneratePolicy::Error)
        .expect("append");
    assert!(aspace.recompute_status().2);
    assert_eq!(
        aspace.append_state.recompute_count, 0,
        "a build leaves the recompute count at zero"
    );

    // The library never rebuilds, so only the caller (the datastore layer that
    // owns rebuild accounting) can move this counter. Setting it does not touch
    // the gate accrual.
    aspace.set_recompute_count(2);
    assert_eq!(aspace.append_state.recompute_count, 2);
    assert_eq!(
        aspace.recompute_status(),
        (9, rows.len(), true),
        "the counter is bookkeeping only"
    );
}

#[test]
fn strategy_and_policy_tokens_roundtrip() {
    for strategy in [
        RecomputeStrategy::Ratio(0.1),
        RecomputeStrategy::Ratio(0.25),
        RecomputeStrategy::Count(7),
        RecomputeStrategy::Manual,
    ] {
        let text = strategy.to_string();
        let parsed: RecomputeStrategy = text.parse().expect("display parses back");
        assert_eq!(parsed, strategy, "text round trip failed for {text}");

        let json = serde_json::to_string(&strategy).expect("serialise");
        let back: RecomputeStrategy = serde_json::from_str(&json).expect("deserialise");
        assert_eq!(back, strategy, "serde round trip failed for {json}");
    }

    assert_eq!(
        RecomputeStrategy::Ratio(0.1).to_string(),
        "ratio 0.1",
        "metadata tokens are part of the storage contract"
    );
    assert!("ratio".parse::<RecomputeStrategy>().is_err());
    assert!("ratio -1".parse::<RecomputeStrategy>().is_err());
    assert!("bogus".parse::<RecomputeStrategy>().is_err());

    for policy in [
        AppendDegeneratePolicy::Error,
        AppendDegeneratePolicy::AllowRaw,
    ] {
        let text = policy.to_string();
        let parsed: AppendDegeneratePolicy = text.parse().expect("policy token parses back");
        assert_eq!(parsed, policy);
        let json = serde_json::to_string(&policy).expect("serialise");
        let back: AppendDegeneratePolicy = serde_json::from_str(&json).expect("deserialise");
        assert_eq!(back, policy);
    }
    assert!("nope".parse::<AppendDegeneratePolicy>().is_err());
}

// -------------------- parity with a full rebuild (tier 1) --------------------

/// CVE-style builder from the issue's evidence table: eps=1.31, k=25,
/// topk=15, sigma=0.535.
fn cve_builder() -> ArrowSpaceBuilder {
    ArrowSpaceBuilder::new()
        .with_seed(SEED)
        .with_lambda_graph(1.31, 25, 15, 2.0, Some(0.535))
        .with_sparsity_check(false)
        .with_inline_sampling(None)
}

/// Fail loudly if an index is eps-degenerate rather than let the overlap
/// numbers mean nothing. A normalised index always has one lambda at 0.0 (the
/// minimum), so the tolerance is one percent.
fn assert_healthy(aspace: &ArrowSpace, label: &str) {
    let degenerate = aspace.degenerate_lambda_count();
    assert!(
        degenerate <= aspace.nitems / 100,
        "{label} is eps-degenerate: {degenerate} of {} lambdas are ~0",
        aspace.nitems
    );
}

/// Tier-1 parity gate (fast): the promoted reference experiment on a small
/// fixture, 240 base plus 24 appended rows in 32 dimensions, five new-item and
/// five base-item queries.
///
/// Pins what must hold at any scale: appended rows answer as their own top hit
/// (self-recall 100 percent, identity by vector content) and the frozen-graph
/// ranking still tracks a full rebuild. The quantitative acceptance bar
/// (overlap@10 >= 0.8 at 10500x384, both query classes) is
/// `append_reference_experiment_at_issue_scale`, which the CI long-run job
/// executes with --include-ignored: a mean over five queries on 240 rows is too
/// noisy to gate 0.8 honestly.
#[test]
fn append_parity_with_full_rebuild() {
    let base = blob_rows(240, 32, 8, 0.25, SEED);
    let fresh = blob_rows(24, 32, 8, 0.25, SEED + 1);

    let (mut aspace, gl) = cve_builder().build(base.clone());
    assert_healthy(&aspace, "frozen base index");
    for batch in fresh.chunks(8) {
        aspace
            .try_append_items(batch, &gl, AppendDegeneratePolicy::Error)
            .expect("fresh rows must score against the frozen graph");
    }
    assert_eq!(aspace.nitems, base.len() + fresh.len());
    assert_eq!(gl.nnodes, base.len(), "the graph stayed frozen");

    // Reference: one full rebuild over base + appended rows.
    let mut all = base.clone();
    all.extend(fresh.iter().cloned());
    let (rebuilt, rgl) = cve_builder().build(all);
    assert_healthy(&rebuilt, "rebuilt reference index");

    let k = 10;
    let alpha = 0.5;
    let fresh_start = base.len();

    let mut new_overlaps = Vec::new();
    let mut self_recall = 0usize;
    for (i, row) in fresh.iter().enumerate().take(5) {
        let (a, b) = query_both(&aspace, &gl, &rebuilt, &rgl, row, k, alpha);
        new_overlaps.push(overlap_at_k(&a, &b, k));
        if a.iter()
            .any(|key| *key == row_key(&aspace, fresh_start + i))
        {
            self_recall += 1;
        }
    }

    // Base-item queries: the promotion must not move the established ranking.
    let base_overlaps: Vec<f64> = base
        .iter()
        .take(5)
        .map(|row| {
            let (a, b) = query_both(&aspace, &gl, &rebuilt, &rgl, row, k, alpha);
            overlap_at_k(&a, &b, k)
        })
        .collect();

    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let new_overlap = mean(&new_overlaps);
    let base_overlap = mean(&base_overlaps);
    println!(
        "tier-1 parity (240+24 x 32): overlap@{k} new {new_overlap:.3}, base {base_overlap:.3}; \
         self-recall {self_recall}/5"
    );

    assert_eq!(
        self_recall, 5,
        "every appended row must appear in its own top-{k}"
    );
    // Tier 1 is a sanity bound, not the acceptance bar: this fixture measures
    // 0.96 new / 1.00 base on the run that pinned these numbers, and a mean
    // over five queries on 240 rows is too noisy to gate 0.8 honestly. The
    // pinned >= 0.8 acceptance runs at issue scale in tier 2.
    assert!(
        new_overlap >= 0.6,
        "new-item overlap@{k} vs full rebuild {new_overlap:.3} is far below the rebuilt ranking"
    );
    assert!(
        base_overlap >= 0.6,
        "base-item overlap@{k} vs full rebuild {base_overlap:.3} moved after promotion"
    );
}

/// Tier-1 determinism (invariant 4): the same rows promoted through the same
/// frozen graph produce bit-identical spectra, storage and gate state, and the
/// batch split does not matter.
#[test]
fn append_is_bit_reproducible_across_batch_splits() {
    let (rows, mut once, gl_once) = small_fixture();
    let (_rows2, mut split, gl_split) = small_fixture();
    let fresh = fresh_rows(&once, 6);

    once.try_append_items(&fresh, &gl_once, AppendDegeneratePolicy::Error)
        .expect("one call of six rows");
    for batch in [2usize, 1, 3] {
        let start = match batch {
            2 => 0,
            1 => 2,
            _ => 3,
        };
        let end = start + batch;
        split
            .try_append_items(&fresh[start..end], &gl_split, AppendDegeneratePolicy::Error)
            .expect("split into three calls");
    }

    assert_eq!(once.nitems, split.nitems);
    assert_eq!(once.nitems, rows.len() + fresh.len());
    assert_eq!(
        once.lambdas, split.lambdas,
        "lambda bits moved with the batch split"
    );
    let a: Vec<u64> = once.data.iterator(0).map(|x| x.to_bits()).collect();
    let b: Vec<u64> = split.data.iterator(0).map(|x| x.to_bits()).collect();
    assert_eq!(a, b, "stored rows differ");
    assert_eq!(
        once.lambdas_sorted.to_vec(),
        split.lambdas_sorted.to_vec(),
        "sorted index differs"
    );
    assert_eq!(once.recompute_status(), split.recompute_status());
}

// -------------------- tier 2: CI long-run acceptance --------------------

/// Tier 2 (CI only): the issue's evidence-scale acceptance run. 10500x384
/// frozen base, 1000 appended rows, CVE-style graph parameters (eps=1.31,
/// k=25, topk=15, sigma=0.535), 20 new-item plus 20 base-item queries, seed
/// 3407. Asserts the pinned acceptance numbers: overlap@10 >= 0.8 against a
/// full rebuild for both query classes and 20/20 self-recall.
///
/// Timings are printed, not asserted: the throughput gate (<= 2 ms/item)
/// belongs to the sibling `arrowspace-benches` harness, not to a unit test.
///
/// Run with:
///   cargo test --release --all-features -- --include-ignored --nocapture append_reference
#[test]
#[ignore = "ci-long: overlap@10 >= 0.8 and 20/20 self-recall at the issue's 10500x384 evidence scale"]
fn append_reference_experiment_at_issue_scale() {
    let base = blob_rows(10_500, 384, 40, 0.3, SEED);
    let fresh = blob_rows(1_000, 384, 40, 0.3, SEED + 1);

    let t0 = std::time::Instant::now();
    let (mut aspace, gl) = cve_builder().build(base.clone());
    let build = t0.elapsed();
    assert_healthy(&aspace, "frozen base index");

    let t1 = std::time::Instant::now();
    for batch in fresh.chunks(100) {
        aspace
            .try_append_items(batch, &gl, AppendDegeneratePolicy::Error)
            .expect("fresh rows must score against the frozen graph");
    }
    let append = t1.elapsed();

    let mut all = base.clone();
    all.extend(fresh.iter().cloned());
    let t2 = std::time::Instant::now();
    let (rebuilt, rgl) = cve_builder().build(all);
    let rebuild = t2.elapsed();
    assert_healthy(&rebuilt, "rebuilt reference index");

    let fresh_start = base.len();
    let mut new_overlaps = Vec::new();
    let mut self_recall = 0usize;
    for (i, row) in fresh.iter().enumerate().take(20) {
        let (a, b) = query_both(&aspace, &gl, &rebuilt, &rgl, row, 10, 0.5);
        new_overlaps.push(overlap_at_k(&a, &b, 10));
        if a.iter()
            .any(|key| *key == row_key(&aspace, fresh_start + i))
        {
            self_recall += 1;
        }
    }
    let base_overlaps: Vec<f64> = base
        .iter()
        .take(20)
        .map(|row| {
            let (a, b) = query_both(&aspace, &gl, &rebuilt, &rgl, row, 10, 0.5);
            overlap_at_k(&a, &b, 10)
        })
        .collect();

    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    println!(
        "10500x384 + 1000 appended: frozen build {build:?}, full rebuild {rebuild:?}, \
         append {append:?} ({:.3} ms/item over {} calls of 100); overlap@10 new {:.3} / \
         base {:.3}; self-recall {self_recall}/20",
        append.as_secs_f64() * 1e3 / fresh.len() as f64,
        fresh.len() / 100,
        mean(&new_overlaps),
        mean(&base_overlaps),
    );

    assert_eq!(self_recall, 20, "self-recall of appended rows must be 100%");
    assert!(
        mean(&new_overlaps) >= 0.8,
        "new-item overlap@10 vs full rebuild {} is below the 0.8 acceptance bar",
        mean(&new_overlaps)
    );
    assert!(
        mean(&base_overlaps) >= 0.8,
        "base-item overlap@10 vs full rebuild {} is below the 0.8 acceptance bar",
        mean(&base_overlaps)
    );
}

/// Tier 2 (CI only): determinism at large N. Two independent 5000x128 builds
/// fed the same 500 appended rows through different batch splits must agree
/// bit-for-bit on every lambda, every stored row and the whole sorted index.
#[test]
#[ignore = "ci-long: bit-identical spectra across two 5000x128 builds at large N"]
fn append_is_bit_reproducible_at_scale() {
    let base = blob_rows(5_000, 128, 24, 0.3, SEED);
    let fresh = blob_rows(500, 128, 24, 0.3, SEED + 1);

    let (mut once, gl_once) = cve_builder().build(base.clone());
    once.try_append_items(&fresh, &gl_once, AppendDegeneratePolicy::Error)
        .expect("one call of 500 rows");

    let (mut split, gl_split) = cve_builder().build(base);
    for chunk in [250usize, 50, 200] {
        let start = match chunk {
            250 => 0,
            50 => 250,
            _ => 300,
        };
        split
            .try_append_items(
                &fresh[start..start + chunk],
                &gl_split,
                AppendDegeneratePolicy::Error,
            )
            .expect("split into three calls");
    }

    assert_eq!(once.nitems, split.nitems);
    assert_eq!(
        once.lambdas, split.lambdas,
        "large-N lambda bits moved with the batch split"
    );
    let a: Vec<u64> = once.data.iterator(0).map(|x| x.to_bits()).collect();
    let b: Vec<u64> = split.data.iterator(0).map(|x| x.to_bits()).collect();
    assert_eq!(a, b, "large-N stored rows differ");
    assert_eq!(
        once.lambdas_sorted.to_vec(),
        split.lambdas_sorted.to_vec(),
        "large-N sorted index differs"
    );
    assert_eq!(once.recompute_status(), split.recompute_status());
}
