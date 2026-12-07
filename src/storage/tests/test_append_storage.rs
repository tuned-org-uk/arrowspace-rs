//! #196 -- `append` + `storage` interplay: the recompute-gate state must survive
//! a store/reload cycle, and search results must be identical across it.
//!
//! No new artifact files: `lambdas.parquet` already carries base + appended
//! lambdas as one vector, and the gate counters ride in the arrowspace metadata
//! JSON written by `save_arrowspace`.
//!
//! Tier 1: every test here builds a fixture of at most 120 rows, so the whole
//! module runs in a couple of seconds under `cargo test --features
//! append,storage --lib append`.

use super::super::parquet::{
    load_dense_matrix, load_lambda, save_arrowspace, save_dense_matrix, save_lambda,
};
use crate::append::{AppendDegeneratePolicy, RecomputeStrategy};
use crate::builder::{ArrowSpaceBuilder, ConfigValue};
use crate::core::{ArrowItem, ArrowSpace};
use crate::tests::init;
use rand::{RngExt, SeedableRng};
use smartcore::linalg::basic::arrays::{Array, Array2};
use smartcore::linalg::basic::matrix::DenseMatrix;
use std::collections::HashMap;
use tempfile::TempDir;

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

/// A small healthy index plus its frozen graph.
fn index(rows: &[Vec<f64>], topk: usize) -> (ArrowSpace, crate::graph::GraphLaplacian) {
    ArrowSpaceBuilder::new()
        .with_seed(SEED)
        .with_lambda_graph(1.5, 12, topk, 2.0, None)
        .with_sparsity_check(false)
        .build(rows.to_vec())
}

/// Write the three artifacts `new_from_storage` reads for `dataset`.
fn persist(aspace: &ArrowSpace, dir: &std::path::Path, dataset: &str) {
    save_arrowspace(aspace, dir, dataset).expect("save arrowspace metadata");
    save_dense_matrix(&aspace.data, dir, &format!("{dataset}-raw_input"), None)
        .expect("save raw input");
    save_lambda(&aspace.lambdas, dir, &format!("{dataset}-lambdas"), None).expect("save lambdas");
}

fn indices(hits: &[(usize, f64)]) -> Vec<usize> {
    hits.iter().map(|(i, _)| *i).collect()
}

#[test]
fn append_gate_state_survives_store_and_reload() {
    init();
    let dir = TempDir::new().unwrap();
    let dataset = "append_roundtrip";

    let base = blob_rows(120, 16, 4, 0.12, SEED);
    let (mut aspace, gl) = index(&base, 6);
    aspace.set_recompute_strategy(RecomputeStrategy::Count(3));

    let fresh = blob_rows(4, 16, 4, 0.12, SEED + 1);
    aspace
        .try_append_items(&fresh, &gl, AppendDegeneratePolicy::AllowRaw)
        .expect("append");
    assert!(
        aspace.recompute_status().2,
        "count gate tripped before restart"
    );

    persist(&aspace, dir.path(), dataset);
    let loaded = ArrowSpace::new_from_storage(dir.path(), dataset).expect("reload");

    // Counters, strategy and last policy come back as they were stored.
    assert_eq!(loaded.recompute_status(), aspace.recompute_status());
    assert_eq!(loaded.recompute_status(), (4, base.len(), true));
    assert_eq!(loaded.append_state.strategy, RecomputeStrategy::Count(3));
    assert_eq!(
        loaded.append_state.last_degenerate_policy,
        AppendDegeneratePolicy::AllowRaw
    );
    assert_eq!(loaded.append_state.recompute_count, 0);
    assert_eq!(loaded.nitems, aspace.nitems);
    assert_eq!(loaded.lambdas, aspace.lambdas, "appended lambdas survive");
    assert_eq!(
        loaded.lambdas.len(),
        loaded.nitems,
        "the load-side consistency check still holds"
    );
    assert_eq!(
        loaded.lambdas_sorted.to_vec().len(),
        loaded.nitems,
        "the sorted index is rebuilt over base + appended rows"
    );

    // The appended rows themselves survive promotion into the flat store.
    for (offset, row) in fresh.iter().enumerate() {
        assert_eq!(
            loaded.get_item(base.len() + offset).item,
            *row,
            "appended row {offset} lost across restart"
        );
    }

    // Identical search answers across the restart for an identical prepared
    // query: this pins the persisted arrays (rows, lambdas, sorted index),
    // which is what a reload restores. The query lambda is prepared once
    // because `new_from_storage` does not restore the second-order signals
    // graph, so a reloaded index scores queries against `gl.matrix` instead -
    // a storage-layer property that predates #196 and that append inherits.
    let q = &fresh[0];
    let lam = aspace
        .try_prepare_query_item(q, &gl)
        .expect("query lambda before restart");
    let query = ArrowItem::new(q, lam);
    let before = indices(
        &aspace
            .try_search_lambda_aware(&query, 10, 0.7)
            .expect("search before restart"),
    );
    let after = indices(
        &loaded
            .try_search_lambda_aware(&query, 10, 0.7)
            .expect("search after restart"),
    );
    assert_eq!(before, after, "search results changed across the restart");
    assert!(
        before.contains(&base.len()),
        "the first appended row must be searchable after reload"
    );
}

#[test]
fn metadata_json_carries_the_append_keys() {
    init();
    let dir = TempDir::new().unwrap();
    let dataset = "append_keys";

    let base = blob_rows(60, 8, 3, 0.12, SEED);
    let (mut aspace, gl) = index(&base, 3);
    let fresh = blob_rows(2, 8, 3, 0.12, SEED + 1);
    aspace
        .try_append_items(&fresh, &gl, AppendDegeneratePolicy::Error)
        .expect("append");

    save_arrowspace(&aspace, dir.path(), dataset).expect("save");
    let json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            dir.path()
                .join(format!("{dataset}-arrowspace_metadata.json")),
        )
        .expect("read metadata"),
    )
    .expect("parse metadata");

    // ConfigValue is an externally tagged enum, so each gate key serialises as
    // `{"Variant": value}` -- the same shape the pre-existing keys use.
    assert_eq!(
        json["appended_since_recompute"],
        serde_json::json!({ "Usize": 2 })
    );
    assert_eq!(
        json["committed_nitems"],
        serde_json::json!({ "Usize": base.len() })
    );
    assert_eq!(json["recompute_count"], serde_json::json!({ "Usize": 0 }));
    assert_eq!(
        json["recompute_strategy"],
        serde_json::json!({ "String": "ratio 0.1" })
    );
    assert_eq!(
        json["append_degenerate_policy"],
        serde_json::json!({ "String": "error" })
    );
}

#[test]
fn pre_append_metadata_still_loads_with_defaults() {
    init();
    let dir = TempDir::new().unwrap();
    let dataset = "legacy_metadata";

    let rows = blob_rows(60, 8, 3, 0.12, SEED);
    let (aspace, _gl) = index(&rows, 3);

    // Write metadata without the gate keys: files produced before #196 must
    // keep loading, and the gate must come back in its initial state.
    let mut config: HashMap<String, ConfigValue> = aspace.arrowspace_config_typed();
    for key in crate::append::GATE_KEYS {
        config.remove(key);
    }
    std::fs::write(
        dir.path()
            .join(format!("{dataset}-arrowspace_metadata.json")),
        serde_json::to_string_pretty(&config).expect("serialise"),
    )
    .expect("write metadata");
    save_dense_matrix(
        &aspace.data,
        dir.path(),
        &format!("{dataset}-raw_input"),
        None,
    )
    .expect("save raw input");
    save_lambda(
        &aspace.lambdas,
        dir.path(),
        &format!("{dataset}-lambdas"),
        None,
    )
    .expect("save lambdas");

    let loaded = ArrowSpace::new_from_storage(dir.path(), dataset).expect("reload legacy");
    assert_eq!(loaded.nitems, 60);
    assert_eq!(
        loaded.recompute_status(),
        (0, 60, false),
        "a legacy index loads as freshly committed"
    );
    assert_eq!(loaded.append_state.strategy, RecomputeStrategy::Ratio(0.1));
    assert_eq!(
        loaded.append_state.last_degenerate_policy,
        AppendDegeneratePolicy::Error
    );
}

#[test]
fn explicit_gate_keys_are_restored_verbatim() {
    init();
    let dir = TempDir::new().unwrap();
    let dataset = "carried_gate_state";

    let rows = blob_rows(50, 8, 3, 0.12, SEED);
    let (aspace, _gl) = index(&rows, 3);

    // A datastore may carry counters the in-memory instance never produced
    // (genefold-vd owns generation/rebuild bookkeeping): the loader restores
    // what the metadata says.
    let mut config: HashMap<String, ConfigValue> = aspace.arrowspace_config_typed();
    config.insert("nitems".to_string(), ConfigValue::Usize(60));
    config.insert(
        "appended_since_recompute".to_string(),
        ConfigValue::Usize(10),
    );
    config.insert("committed_nitems".to_string(), ConfigValue::Usize(50));
    config.insert("recompute_count".to_string(), ConfigValue::Usize(2));
    config.insert(
        "recompute_strategy".to_string(),
        ConfigValue::String("ratio 0.2".to_string()),
    );
    config.insert(
        "append_degenerate_policy".to_string(),
        ConfigValue::String("allow_raw".to_string()),
    );
    std::fs::write(
        dir.path()
            .join(format!("{dataset}-arrowspace_metadata.json")),
        serde_json::to_string_pretty(&config).expect("serialise"),
    )
    .expect("write metadata");

    // 60 rows of data and 60 lambdas, to satisfy the load-side checks.
    let mut flat: Vec<f64> = aspace.data.iterator(0).copied().collect();
    flat.extend(blob_rows(10, 8, 3, 0.12, SEED + 2).into_iter().flatten());
    let data = DenseMatrix::new(60, 8, flat, false).expect("row-major 60x8");
    save_dense_matrix(&data, dir.path(), &format!("{dataset}-raw_input"), None)
        .expect("save raw input");
    let mut lambdas = aspace.lambdas.clone();
    lambdas.extend(std::iter::repeat_n(0.5, 10));
    save_lambda(&lambdas, dir.path(), &format!("{dataset}-lambdas"), None).expect("save lambdas");

    let loaded = ArrowSpace::new_from_storage(dir.path(), dataset).expect("reload");
    assert_eq!(loaded.nitems, 60);
    assert_eq!(
        loaded.recompute_status(),
        (10, 50, true),
        "stored counters win over derived defaults (10 of 50 committed == Ratio(0.2) trips)"
    );
    assert_eq!(loaded.append_state.recompute_count, 2);
    assert_eq!(loaded.append_state.strategy, RecomputeStrategy::Ratio(0.2));
    assert_eq!(
        loaded.append_state.last_degenerate_policy,
        AppendDegeneratePolicy::AllowRaw
    );
}

#[test]
fn gate_state_survives_a_store_and_reload_after_a_caller_recompute() {
    init();
    let dir = TempDir::new().unwrap();
    let dataset = "after_recompute";

    let base = blob_rows(60, 12, 3, 0.12, SEED);
    let (mut aspace, gl) = index(&base, 4);
    let fresh = blob_rows(8, 12, 3, 0.12, SEED + 1);
    aspace
        .try_append_items(&fresh, &gl, AppendDegeneratePolicy::Error)
        .expect("append");
    assert!(aspace.recompute_status().2, "9 / 60 trips Ratio(0.1)");

    // The caller accounts its rebuild, then stores. The gate accrual itself is
    // only cleared by replacing the instance (the library never rebuilds).
    aspace.set_recompute_count(1);
    aspace.set_recompute_strategy(RecomputeStrategy::Count(50));
    let status = aspace.recompute_status();
    assert!(!status.2, "the stricter gate reclassifies the same accrual");

    persist(&aspace, dir.path(), dataset);
    let loaded = ArrowSpace::new_from_storage(dir.path(), dataset).expect("reload");
    assert_eq!(
        loaded.recompute_status(),
        status,
        "pending, committed and due all survive the restart"
    );
    assert_eq!(loaded.append_state.recompute_count, 1);
    assert_eq!(loaded.append_state.strategy, RecomputeStrategy::Count(50));
}

#[test]
fn appended_rows_survive_the_dense_matrix_artifact() {
    init();
    let dir = TempDir::new().unwrap();
    let rows = blob_rows(30, 8, 3, 0.12, SEED);
    let (mut aspace, gl) = index(&rows, 3);
    let fresh = blob_rows(5, 8, 3, 0.12, SEED + 1);
    aspace
        .try_append_items(&fresh, &gl, AppendDegeneratePolicy::Error)
        .expect("append");

    save_dense_matrix(&aspace.data, dir.path(), "matrix", None).expect("save");
    let back = load_dense_matrix(dir.path().join("matrix.parquet")).expect("load");
    assert_eq!(back.shape(), (35, 8), "appended rows are persisted");
    for (offset, row) in fresh.iter().enumerate() {
        let stored: Vec<f64> = back.get_row(30 + offset).iterator(0).copied().collect();
        assert_eq!(stored, *row, "row {offset} changed across parquet");
    }

    // And so do their lambdas: one vector, base + appended.
    save_lambda(&aspace.lambdas, dir.path(), "lambdas", None).expect("save");
    let lambdas = load_lambda(dir.path().join("lambdas.parquet")).expect("load");
    assert_eq!(lambdas, aspace.lambdas);
}
