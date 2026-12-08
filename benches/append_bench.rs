//! #196 -- quick-reference append cost shape (illustrative only).
//!
//! This bench shows **where the time goes** in `try_append_items`: the frozen-graph
//! lambda read-out per row, then one row-major buffer reallocation plus a
//! sorted-index rebuild per **call**. It runs on a small fixture so it stays a
//! cheap sanity check next to the other example benches in this directory.
//!
//! The canonical append-throughput gate for #196 (<= 2 ms/item at 40000x384)
//! does NOT live here: it belongs in the sibling `arrowspace-benches` harness
//! (criterion + iai-callgrind), which will point at the merged 0.31 reference
//! with `--features append,storage` after this lands.
//!
//! Cost model, for readers of the numbers below:
//!
//! - scoring: `O(batch * graph_vector_product)`, the same read-out the query
//!   path uses, so `append/score_only` is the lower bound for the whole call;
//! - promotion: `O((N + batch) * F)` copy of the flat row-major buffer plus an
//!   `O(N + batch)` sorted-index rebuild, once per call. Batched calls amortise
//!   it; a one-row-per-call caller pays a full buffer copy per row.

use arrowspace::append::AppendDegeneratePolicy;
use arrowspace::builder::ArrowSpaceBuilder;
use arrowspace::core::ArrowSpace;
use arrowspace::graph::GraphLaplacian;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rand::{RngExt, SeedableRng};
use std::hint::black_box;

const SEED: u64 = 3407;

fn unit(v: &[f64]) -> Vec<f64> {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    v.iter().map(|x| x / norm).collect()
}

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

fn build_base(n: usize, dims: usize, clusters: usize) -> (ArrowSpace, GraphLaplacian) {
    let rows = blob_rows(n, dims, clusters, 0.3, SEED);
    let (aspace, gl) = ArrowSpaceBuilder::new()
        .with_seed(SEED)
        .with_lambda_graph(1.31, 25, 15, 2.0, None)
        .with_sparsity_check(false)
        .with_inline_sampling(None)
        .build(rows);
    assert!(
        aspace.degenerate_lambda_count() <= aspace.nitems / 100,
        "base index is eps-degenerate: {}",
        aspace.degenerate_lambda_count()
    );
    (aspace, gl)
}

/// Full call, by batch size, on a 1000x128 frozen index.
fn bench_append(c: &mut Criterion) {
    let (base, gl) = build_base(1_000, 128, 16);
    let pool = blob_rows(600, 128, 16, 0.3, SEED + 1);

    let mut group = c.benchmark_group("append/try_append_items");
    group.sample_size(20);
    for batch in [1usize, 10, 100] {
        group.throughput(Throughput::Elements(batch as u64));
        group.bench_with_input(BenchmarkId::new("1000x128", batch), &batch, |b, &batch| {
            b.iter_batched_ref(
                || base.clone(),
                |aspace| {
                    black_box(
                        aspace
                            .try_append_items(
                                black_box(&pool[..batch]),
                                black_box(&gl),
                                AppendDegeneratePolicy::Error,
                            )
                            .expect("append"),
                    )
                },
                criterion::BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

/// The scoring half alone: the same rows through the query path, no promotion.
/// The gap to `append/try_append_items` is the promotion plus rebuild cost.
fn bench_score_only(c: &mut Criterion) {
    let (aspace, gl) = build_base(1_000, 128, 16);
    let pool = blob_rows(200, 128, 16, 0.3, SEED + 1);

    let mut group = c.benchmark_group("append/score_only");
    group.sample_size(20);
    group.throughput(Throughput::Elements(100));
    group.bench_function("1000x128_prepare_query_item", |b| {
        b.iter(|| {
            for row in &pool[..100] {
                black_box(black_box(&aspace).try_prepare_query_item(row, &gl).ok());
            }
        })
    });
    group.finish();
}

criterion_group!(benches, bench_append, bench_score_only);
criterion_main!(benches);
