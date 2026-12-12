//! Compare the pilot and full build separately with the same rows and seed.
use arrowspace::builder::ArrowSpaceBuilder;
use arrowspace::clustering::{ClusteringHeuristic, ClusteringSolver};
use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use rand::{RngExt, SeedableRng, rngs::StdRng};

fn compare(c: &mut Criterion) {
    let seed = 3407;
    let mut rng = StdRng::seed_from_u64(seed);
    // Twelve separated groups: the search can select above its lower bound (9).
    let rows: Vec<Vec<f64>> = (0..720)
        .map(|i| {
            (0..24)
                .map(|j| {
                    let offset = if j == i % 12 { 10.0 } else { 0.0 };
                    offset + rng.random::<f64>()
                })
                .collect()
        })
        .collect();
    let matrix = smartcore::linalg::basic::matrix::DenseMatrix::from_2d_vec(&rows).unwrap();
    let baseline = ArrowSpaceBuilder::new().with_seed(seed);
    let (lo, hi, _) = baseline.step1_bounds(&matrix, rows.len(), 24, None, seed);
    for solver in [ClusteringSolver::KMeans, ClusteringSolver::EMeans] {
        let builder = baseline.clone().with_clustering_solver(solver);
        c.bench_function(&format!("pilot/{solver:?}"), |b| {
            b.iter(|| {
                let k = builder.step2_calinski_harabasz(&rows, lo, hi, seed);
                (k, builder.compute_threshold_from_pilot(&rows, k, seed))
            })
        });
        c.bench_function(&format!("build/{solver:?}"), |b| {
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
