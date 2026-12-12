//! Compare the pilot and full build separately with the same rows and seed.
use arrowspace::builder::ArrowSpaceBuilder;
use arrowspace::clustering::{ClusteringHeuristic, ClusteringSolver};
use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng, rngs::StdRng};

fn compare(c: &mut Criterion) {
    for (n, d) in [(720, 24), (4096, 96)] {
        compare_shape(c, n, d);
    }
}

fn compare_shape(c: &mut Criterion, n: usize, d: usize) {
    let seed = 3407;
    let mut rng = StdRng::seed_from_u64(seed);
    let groups = if n == 720 { 12 } else { 32 };
    let rows: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..d)
                .map(|j| {
                    let offset = if j == i % groups { 10.0 } else { 0.0 };
                    offset + rng.random::<f64>()
                })
                .collect()
        })
        .collect();
    let matrix = smartcore::linalg::basic::matrix::DenseMatrix::from_2d_vec(&rows).unwrap();
    let baseline = ArrowSpaceBuilder::new().with_seed(seed);
    let (lo, hi, _) = baseline.step1_bounds(&matrix, n, d, None, seed);
    // Match the builder's seeded 1,000-row cap for the isolated pilot.
    let mut indices: Vec<_> = (0..n).collect();
    if n > 1000 {
        indices.shuffle(&mut StdRng::seed_from_u64(seed));
        indices.truncate(1000);
    }
    let sample: Vec<_> = indices.iter().map(|&i| rows[i].clone()).collect();
    let mut group = c.benchmark_group(format!("{n}x{d}"));
    for solver in [ClusteringSolver::KMeans, ClusteringSolver::EMeans] {
        let builder = baseline.clone().with_clustering_solver(solver);
        group.bench_function(format!("pilot/{solver:?}"), |b| {
            b.iter(|| {
                let k = builder.step2_calinski_harabasz(&sample, lo, hi, seed);
                (k, builder.compute_threshold_from_pilot(&sample, k, seed))
            })
        });
        group.bench_function(format!("build/{solver:?}"), |b| {
            b.iter_batched(
                || rows.clone(),
                |input| builder.clone().build(input),
                BatchSize::LargeInput,
            )
        });
    }
}

criterion_group!(benches, compare);
criterion_main!(benches);
