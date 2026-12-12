use arrowspace::builder::ArrowSpaceBuilder;
use arrowspace::clustering::{ClusteringHeuristic, PilotSolver};

#[test]
fn emeans_selects_three_separated_groups_above_lower_bound() {
    let rows: Vec<_> = (0..90)
        .map(|i| vec![(i % 3) as f64 * 10.0 + i as f64 / 1000.0])
        .collect();
    let builder = ArrowSpaceBuilder::new().with_pilot_solver(PilotSolver::EMeans);
    assert_eq!(builder.step2_calinski_harabasz(&rows, 2, 4, 3407), 3);
}

#[test]
fn duplicate_rows_give_the_minimum_radius() {
    let rows = vec![vec![1.0; 4]; 32];
    let builder = ArrowSpaceBuilder::new().with_pilot_solver(PilotSolver::EMeans);
    assert_eq!(builder.compute_threshold_from_pilot(&rows, 4, 3407), 1e-6);
}

#[test]
fn automatic_build_repeats_with_the_same_seed_and_manual_radius_is_respected() {
    let rows: Vec<_> = (0..91)
        .map(|i| (0..17).map(|j| ((i * (j + 2)) % 37) as f64).collect())
        .collect();
    let builder = ArrowSpaceBuilder::new()
        .with_seed(3407)
        .with_pilot_solver(PilotSolver::EMeans);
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
    assert_eq!(ArrowSpaceBuilder::new().pilot_solver(), PilotSolver::Lloyd);
}
