use arrowspace::builder::ArrowSpaceBuilder;
use arrowspace::clustering::{ClusteringHeuristic, ClusteringSolver};

#[test]
fn emeans_selects_three_separated_groups_above_lower_bound() {
    let rows: Vec<_> = (0..90)
        .map(|i| vec![(i % 3) as f64 * 10.0 + i as f64 / 1000.0])
        .collect();
    for solver in [ClusteringSolver::EMeans, ClusteringSolver::KMeans] {
        let builder = ArrowSpaceBuilder::new().with_clustering_solver(solver);
        assert_eq!(builder.step2_calinski_harabasz(&rows, 2, 4, 3407), 3);
    }
}

#[test]
fn duplicate_rows_give_the_minimum_radius() {
    let rows = vec![vec![1.0; 4]; 32];
    let builder = ArrowSpaceBuilder::new();
    assert_eq!(builder.compute_threshold_from_pilot(&rows, 4, 3407), 1e-6);
}

#[test]
fn automatic_build_repeats_with_the_same_seed_and_manual_radius_is_respected() {
    let rows: Vec<_> = (0..91)
        .map(|i| (0..17).map(|j| ((i * (j + 2)) % 37) as f64).collect())
        .collect();
    let builder = ArrowSpaceBuilder::new().with_seed(3407);
    let (first, _) = builder.clone().build(rows.clone());
    let (second, _) = builder.clone().build(rows.clone());
    assert_eq!(first.cluster_radius, second.cluster_radius);
    assert_eq!(first.cluster_assignments, second.cluster_assignments);
    let (manual, _) = builder
        .with_cluster_max_clusters(2)
        .with_cluster_radius(0.25)
        .build(rows);
    assert_eq!(manual.cluster_radius, 0.25);
    assert_eq!(manual.n_clusters, 2);
}

#[test]
fn emeans_is_default_and_kmeans_is_selectable() {
    let builder = ArrowSpaceBuilder::new();
    assert_eq!(builder.clustering_solver(), ClusteringSolver::EMeans);
    let legacy = builder.with_clustering_solver(ClusteringSolver::KMeans);
    assert_eq!(legacy.clustering_solver(), ClusteringSolver::KMeans);
}
