//! #198 - Multi-weight search: repeated single-weight calls vs the fused pass.
//!
//! ILLUSTRATIVE ONLY. The canonical gate for this feature lives in the sibling
//! `arrowspace-benches` harness (`search` / `iai_search` at n=500 d=64,
//! n=80_000 and the n=300_000 CVE scale); the multi-weight comparison is added
//! there post-merge, where it is tracked across releases. This bench is a small
//! quick-reference shape check and must not carry a ship/no-ship decision.
//!
//! Variants timed per (n, d, k, weights):
//!
//! - `reference_scan`: `try_search_lambda_aware` once per weight (the contract
//!   the fused path must reproduce).
//! - `fused_scan`: `try_search_lambda_aware_multi` - one item walk, one
//!   cosine/lambda component per item, one bounded heap per weight. This is the
//!   shipped shape.
//! - `buffered_scan`: prototype holding `N` cosines plus `N` lambda components
//!   across the alpha loop, then `W` blend/heap passes. Kept OUT of the public
//!   API: it costs `16 * N` bytes per query for a benefit the fused path
//!   already captures without any `N`-sized scratch.
//! - `reference_hybrid` / `fused_hybrid`: same pair for
//!   `search_lambda_aware_hybrid` (Rayon, thread-local state, candidate union).
//!
//! An in-bench parity guard rejects fused results that differ from the
//! reference by anything but identical bits, so a speedup cannot be bought with
//! a semantic change.
//!
//! Fixture: uniform rows, seed 3407, index built once per group and reused.
//!
//! No speedup numbers are recorded here: the acceptance measurement runs in CI
//! as an `arrowspace-benches` leg (manual dispatch, `arrowspace_ref` pinned to
//! the PR head). Run this file only to check that the shapes compile, that the
//! parity guard holds, and that relative costs behave on a developer laptop:
//!
//! ```text
//! cargo bench --bench multiweight_search_bench -- --warm-up-time 1 --measurement-time 1 --sample-size 10
//! ```

use arrowspace::builder::ArrowSpaceBuilder;
use arrowspace::core::{ArrowItem, ArrowSpace};
use arrowspace::graph::GraphLaplacian;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use rand::RngExt;
use rand::SeedableRng;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::hint::black_box;

const SEED: u64 = 3407;

/// Heap entry with the reference tie policy: score descending, index ascending.
#[derive(Clone, Copy)]
struct Entry {
    index: usize,
    score: f64,
}

impl PartialEq for Entry {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.score.total_cmp(&other.score) == Ordering::Equal
    }
}
impl Eq for Entry {}
impl PartialOrd for Entry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Entry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.index.cmp(&other.index))
    }
}

impl Entry {
    fn is_better_than(self, other: Self) -> bool {
        match self.score.total_cmp(&other.score) {
            Ordering::Greater => true,
            Ordering::Equal => self.index < other.index,
            Ordering::Less => false,
        }
    }
}

fn fixture(n: usize, d: usize) -> Vec<Vec<f64>> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(SEED);
    (0..n)
        .map(|_| (0..d).map(|_| rng.random_range(-1.0..1.0)).collect())
        .collect()
}

fn build(n: usize, d: usize) -> (ArrowSpace, GraphLaplacian) {
    let rows = fixture(n, d);
    ArrowSpaceBuilder::default()
        .with_lambda_graph(1.0, 5, 2, 2.0, None)
        .with_normalisation(true)
        .with_sparsity_check(false)
        .with_dims_reduction(false, None)
        .with_seed(SEED)
        .build(rows)
}

/// Prepared query; falls back to a fixed lambda if the build maps it to 0.
fn query_item(aspace: &ArrowSpace, gl: &GraphLaplacian, d: usize) -> ArrowItem {
    let mut rng = rand::rngs::StdRng::seed_from_u64(SEED.wrapping_add(7));
    let raw: Vec<f64> = (0..d).map(|_| rng.random_range(-1.0..1.0)).collect();
    let lambda = aspace.try_prepare_query_item(&raw, gl).unwrap_or(0.375);
    ArrowItem::new(&raw, lambda)
}

/// Prototype variant (c): shared N-slot cosine/lambda buffers across the alpha
/// loop, then one blend/heap pass per weight. Bench-only: not a public API.
fn buffered_scan(
    aspace: &ArrowSpace,
    query: &ArrowItem,
    alphas: &[f64],
    k: usize,
) -> Vec<Vec<(usize, f64)>> {
    let n = aspace.nitems;
    let mut cosines = vec![0.0f64; n];
    let mut lambdas = vec![0.0f64; n];
    for (i, (cos, lam)) in cosines.iter_mut().zip(lambdas.iter_mut()).enumerate() {
        let item = aspace.get_item(i);
        *cos = query.cosine_similarity(&item.item);
        *lam = query.lambda_component_similarity(&item);
    }

    alphas
        .iter()
        .map(|&alpha| {
            let beta = 1.0 - alpha;
            let mut heap: BinaryHeap<Entry> = BinaryHeap::with_capacity(k);
            for (index, (&cos, &lam)) in (0..n).zip(cosines.iter().zip(lambdas.iter())) {
                let score = alpha * cos + beta * lam;
                let candidate = Entry { index, score };
                if heap.len() < k {
                    heap.push(candidate);
                } else if let Some(&min) = heap.peek()
                    && candidate.is_better_than(min)
                {
                    heap.pop();
                    heap.push(candidate);
                }
            }
            heap.into_sorted_vec()
                .into_iter()
                .map(|e| (e.index, e.score))
                .collect()
        })
        .collect()
}

/// Bit-level parity guard: fused output must be the reference output exactly.
fn assert_parity(actual: &[Vec<(usize, f64)>], expected: &[Vec<(usize, f64)>], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: weight slots");
    for (w, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(a.len(), e.len(), "{label}: slot {w} length");
        for (rank, (x, y)) in a.iter().zip(e.iter()).enumerate() {
            assert_eq!(x.0, y.0, "{label}: slot {w} rank {rank} index");
            assert_eq!(
                x.1.to_bits(),
                y.1.to_bits(),
                "{label}: slot {w} rank {rank} score bits"
            );
        }
    }
}

fn bench_multiweight(c: &mut Criterion) {
    // Small grid only; the canonical sweep runs in arrowspace-benches.
    let cases: [(usize, usize); 4] = [(500, 64), (500, 384), (2000, 64), (2000, 384)];
    let weight_sets: [(&str, [f64; 3]); 2] = [
        ("dup", [0.3, 0.7, 0.7]), // third entry repeats: duplicate weight
        ("w3", [0.2, 0.6, 1.0]),
    ];

    for &(n, d) in cases.iter() {
        let (aspace, gl) = build(n, d);
        let query = query_item(&aspace, &gl, d);

        for &(wn, ref alphas) in weight_sets.iter() {
            for &k in [10usize, 50].iter() {
                let id = format!("{wn}_n{n}_d{d}_k{k}");

                let reference: Vec<Vec<(usize, f64)>> = alphas
                    .iter()
                    .map(|&a| aspace.try_search_lambda_aware(&query, k, a).unwrap())
                    .collect();
                let fused = aspace
                    .try_search_lambda_aware_multi(&query, k, alphas)
                    .unwrap();
                assert_parity(&fused, &reference, &id);
                let buffered = buffered_scan(&aspace, &query, alphas, k);
                assert_parity(&buffered, &reference, &format!("{id} buffered"));

                let mut group = c.benchmark_group("scan");
                group.bench_with_input(BenchmarkId::new("reference", &id), &k, |b, &k| {
                    b.iter(|| {
                        alphas
                            .iter()
                            .map(|&a| {
                                aspace
                                    .try_search_lambda_aware(black_box(&query), k, a)
                                    .unwrap()
                            })
                            .collect::<Vec<_>>()
                    })
                });
                group.bench_with_input(BenchmarkId::new("fused", &id), &k, |b, &k| {
                    b.iter(|| {
                        aspace
                            .try_search_lambda_aware_multi(&query, k, alphas)
                            .unwrap()
                    })
                });
                group.bench_with_input(BenchmarkId::new("buffered", &id), &k, |b, &k| {
                    b.iter(|| black_box(buffered_scan(&aspace, &query, alphas, k)))
                });
                group.finish();

                let hybrid_reference: Vec<Vec<(usize, f64)>> = alphas
                    .iter()
                    .map(|&a| aspace.search_lambda_aware_hybrid(&query, k, a))
                    .collect();
                let hybrid_fused = aspace
                    .try_search_lambda_aware_hybrid_multi(&query, k, alphas)
                    .unwrap();
                assert_parity(&hybrid_fused, &hybrid_reference, &format!("{id} hybrid"));

                let mut group = c.benchmark_group("hybrid");
                group.bench_with_input(BenchmarkId::new("reference", &id), &k, |b, &k| {
                    b.iter(|| {
                        alphas
                            .iter()
                            .map(|&a| aspace.search_lambda_aware_hybrid(black_box(&query), k, a))
                            .collect::<Vec<_>>()
                    })
                });
                group.bench_with_input(BenchmarkId::new("fused", &id), &k, |b, &k| {
                    b.iter(|| {
                        aspace
                            .try_search_lambda_aware_hybrid_multi(&query, k, alphas)
                            .unwrap()
                    })
                });
                group.finish();
            }
        }
    }
}

criterion_group!(benches, bench_multiweight);
criterion_main!(benches);
