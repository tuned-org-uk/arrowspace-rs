//! Immediate-promotion `append` primitive (issue #196).
//!
//! `ArrowSpace::try_append_items` scores new rows against a **frozen** graph
//! with the existing query machinery, then promotes them into the stored arrays
//! in the same call. There is no pending buffer and no search-side merging:
//! after the call the index is one flat store again, with
//! `nitems > graph node count` until the caller rebuilds.
//!
//! # What this module does not do
//!
//! Generation minting, commit pointers, GC, tombstones and cross-process
//! locking belong to the datastore layer (genefold-vd). The library is
//! single-writer (`&mut self`): the caller owns concurrency. The library also
//! never rebuilds implicitly -- it only reports when the recompute gate trips
//! ([`AppendSummary::recompute_due`]); the caller rebuilds through
//! [`ArrowSpaceBuilder`](crate::builder::ArrowSpaceBuilder) and replaces the
//! instance.
//!
//! # Design-invariant compliance
//!
//! - Laplacian centerpiece: lambda comes from
//!   [`ArrowSpace::try_prepare_query_item`], the same graph read-out the query
//!   path uses. No parallel scoring path.
//! - Discrete only: no eigensolver, no new spectral embedding.
//! - Sparse/flat first: promotion extends the existing row-major flat buffer
//!   and the parallel lambda vector; no densification.
//! - Determinism: single writer, sequential ids, deterministic sorted-index
//!   rebuild, all-or-nothing batch semantics.
//! - Pipeline separation: append plugs into the score read-out slot and never
//!   reaches back into clustering, sampling or Laplacian construction.
//!
//! [`ArrowSpaceBuilder`]: crate::builder::ArrowSpaceBuilder

use std::collections::HashMap;
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use smartcore::linalg::basic::arrays::Array;
use smartcore::linalg::basic::matrix::DenseMatrix;

use crate::builder::ConfigValue;
use crate::core::ArrowSpace;
use crate::error::ArrowSpaceError;
use crate::graph::GraphLaplacian;
use crate::search::sorted_index::SortedLambdas;
use log::{debug, info};

/// Policy applied to an appended row whose frozen-graph lambda is degenerate
/// (approximately zero, i.e. the graph maps the row onto its null space).
///
/// The default, [`AppendDegeneratePolicy::Error`], keeps an unusable row out of
/// the index: the whole batch fails with a typed
/// [`ArrowSpaceError::DegenerateLambda`] and nothing is promoted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AppendDegeneratePolicy {
    /// Reject the batch with a typed `DegenerateLambda` error (default).
    #[default]
    Error,
    /// Store the raw lambda, count it in [`AppendSummary::degenerate_raw_stored`]
    /// and log it at debug level. Mirrors the datastore-side `--allow-degenerate`
    /// escape hatch.
    AllowRaw,
}

impl AppendDegeneratePolicy {
    /// Stable token written to the persisted metadata JSON.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::AllowRaw => "allow_raw",
        }
    }
}

impl fmt::Display for AppendDegeneratePolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Parse the tokens written by [`AppendDegeneratePolicy::Display`].
impl FromStr for AppendDegeneratePolicy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim() {
            "error" => Ok(Self::Error),
            "allow_raw" => Ok(Self::AllowRaw),
            other => Err(format!(
                "unknown append degenerate-lambda policy '{other}' \
                 (expected 'error' or 'allow_raw')"
            )),
        }
    }
}

/// When to report that a full rebuild is due.
///
/// The strategy drives the [`AppendSummary::recompute_due`] flag only: the
/// library never rebuilds implicitly (pipeline separation), the caller does.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum RecomputeStrategy {
    /// Due once appended rows reach `ratio * committed_nitems`.
    Ratio(f64),
    /// Due once `appended_since_recompute` reaches this absolute count.
    Count(usize),
    /// Never due; the caller decides when to rebuild.
    Manual,
}

/// The default 10 percent gate comes from the #196 reference experiment:
/// appending ~9.5 percent of the base moves existing items' lambda (frozen
/// versus rebuilt, mean 0.072) about as much as frozen-graph scoring moves the
/// new items' (mean 0.069). Neither is ground truth -- both are one epoch of
/// spectral state -- so 0.1 is where the frozen epoch stops tracking the
/// rebuilt one.
impl Default for RecomputeStrategy {
    fn default() -> Self {
        Self::Ratio(0.1)
    }
}

impl RecomputeStrategy {
    /// Pending-row count that trips this gate, `None` for
    /// [`RecomputeStrategy::Manual`].
    ///
    /// A ratio of a committed count rounds up, tolerating f64 noise so that
    /// `0.1 * 150` is exactly 15 rather than 16.
    pub fn threshold(&self, committed: usize) -> Option<usize> {
        match self {
            Self::Ratio(r) => Some(ratio_threshold(*r, committed)),
            Self::Count(c) => Some(*c),
            Self::Manual => None,
        }
    }

    /// Whether `pending` appended rows trip this gate against `committed`
    /// rows.
    pub fn should_recompute(&self, pending: usize, committed: usize) -> bool {
        match self.threshold(committed) {
            Some(t) => pending >= t,
            None => false,
        }
    }
}

/// `ratio * committed` rounded up, tolerant of f64 representation noise. A
/// non-finite or negative ratio can never be satisfied.
fn ratio_threshold(ratio: f64, committed: usize) -> usize {
    if !ratio.is_finite() || ratio < 0.0 {
        return usize::MAX;
    }
    let raw = ratio * committed as f64;
    if (raw - raw.round()).abs() < 1e-9 {
        raw.round() as usize
    } else {
        raw.ceil() as usize
    }
}

impl fmt::Display for RecomputeStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ratio(r) => write!(f, "ratio {r}"),
            Self::Count(c) => write!(f, "count {c}"),
            Self::Manual => write!(f, "manual"),
        }
    }
}

/// Parse the tokens written by [`RecomputeStrategy::Display`].
impl FromStr for RecomputeStrategy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut parts = s.split_whitespace();
        let kind = parts
            .next()
            .ok_or_else(|| "empty recompute strategy".to_string())?;
        match kind {
            "ratio" => {
                let v = parts
                    .next()
                    .ok_or_else(|| "ratio needs a value, e.g. 'ratio 0.2'".to_string())?;
                let r: f64 = v
                    .parse()
                    .map_err(|_| format!("invalid ratio value '{v}'"))?;
                if !r.is_finite() || r < 0.0 {
                    return Err(format!("ratio must be finite and >= 0, got {r}"));
                }
                Ok(Self::Ratio(r))
            }
            "count" => {
                let v = parts
                    .next()
                    .ok_or_else(|| "count needs a value, e.g. 'count 100'".to_string())?;
                let c: usize = v
                    .parse()
                    .map_err(|_| format!("invalid count value '{v}'"))?;
                Ok(Self::Count(c))
            }
            "manual" => Ok(Self::Manual),
            other => Err(format!(
                "unknown recompute strategy '{other}' (expected 'ratio <f>', 'count <n>' \
                 or 'manual')"
            )),
        }
    }
}

/// Outcome of one [`ArrowSpace::try_append_items`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppendSummary {
    /// Rows promoted by this call.
    pub added: usize,
    /// Item count after promotion (base + all appended rows).
    pub nitems: usize,
    /// Rows promoted since the last rebuild -- the gate numerator.
    pub appended_since_recompute: usize,
    /// Whether the resolved [`RecomputeStrategy`] reports a rebuild is due.
    /// Reporting is all it does; nothing rebuilds here.
    pub recompute_due: bool,
    /// Rows whose degenerate lambda was stored raw under
    /// [`AppendDegeneratePolicy::AllowRaw`]. Always 0 under `Error`.
    pub degenerate_raw_stored: usize,
}

/// Gate bookkeeping carried by an [`ArrowSpace`] under the `append` feature.
///
/// Crate-internal: the public surface is `try_append_items`,
/// `set_recompute_strategy`, `set_recompute_count` and `recompute_status`.
/// Persisted through `ArrowSpace::arrowspace_config_typed` when `storage` is
/// enabled as well.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AppendState {
    /// Rows promoted since the last rebuild.
    pub(crate) appended_since_recompute: usize,
    /// Item count at the last rebuild -- the ratio gate's denominator. A fresh
    /// build commits its own item count.
    pub(crate) committed_nitems: usize,
    /// Recomputes the caller has accounted for. The library never rebuilds, so
    /// it only carries this number (see `ArrowSpace::set_recompute_count`).
    pub(crate) recompute_count: usize,
    /// Resolved recompute gate.
    pub(crate) strategy: RecomputeStrategy,
    /// Degenerate-lambda policy of the most recent append call.
    pub(crate) last_degenerate_policy: AppendDegeneratePolicy,
}

impl AppendState {
    /// Gate state for a freshly built (or freshly rebuilt) index.
    pub(crate) fn committed(nitems: usize) -> Self {
        Self {
            appended_since_recompute: 0,
            committed_nitems: nitems,
            recompute_count: 0,
            strategy: RecomputeStrategy::default(),
            last_degenerate_policy: AppendDegeneratePolicy::default(),
        }
    }

    /// Whether the resolved strategy reports a rebuild is due.
    pub(crate) fn recompute_due(&self) -> bool {
        self.strategy
            .should_recompute(self.appended_since_recompute, self.committed_nitems)
    }
}

impl Default for AppendState {
    fn default() -> Self {
        Self::committed(0)
    }
}

/// Metadata keys the gate writes into the arrowspace metadata JSON (#196).
///
/// Written by `ArrowSpace::arrowspace_config_typed` and read back by
/// `ArrowSpace::new_from_storage` when both the `append` and `storage` features
/// are on. No new artifact files: `lambdas.parquet` already carries base plus
/// appended lambdas as one vector. Consumers that merge their own keys into
/// this map can use the list to avoid clobbering gate state.
pub const GATE_KEYS: [&str; 5] = [
    KEY_APPENDED_SINCE_RECOMPUTE,
    KEY_COMMITTED_NITEMS,
    KEY_RECOMPUTE_COUNT,
    KEY_RECOMPUTE_STRATEGY,
    KEY_APPEND_DEGENERATE_POLICY,
];

const KEY_APPENDED_SINCE_RECOMPUTE: &str = "appended_since_recompute";
const KEY_COMMITTED_NITEMS: &str = "committed_nitems";
const KEY_RECOMPUTE_COUNT: &str = "recompute_count";
const KEY_RECOMPUTE_STRATEGY: &str = "recompute_strategy";
const KEY_APPEND_DEGENERATE_POLICY: &str = "append_degenerate_policy";

/// Counters are `Usize` values, strategy and policy their `Display` token.
pub(crate) fn insert_gate_keys(config: &mut HashMap<String, ConfigValue>, state: &AppendState) {
    config.insert(
        KEY_APPENDED_SINCE_RECOMPUTE.to_string(),
        ConfigValue::Usize(state.appended_since_recompute),
    );
    config.insert(
        KEY_COMMITTED_NITEMS.to_string(),
        ConfigValue::Usize(state.committed_nitems),
    );
    config.insert(
        KEY_RECOMPUTE_COUNT.to_string(),
        ConfigValue::Usize(state.recompute_count),
    );
    config.insert(
        KEY_RECOMPUTE_STRATEGY.to_string(),
        ConfigValue::String(state.strategy.to_string()),
    );
    config.insert(
        KEY_APPEND_DEGENERATE_POLICY.to_string(),
        ConfigValue::String(state.last_degenerate_policy.to_string()),
    );
}

/// Restore gate state from stored metadata keys.
///
/// Metadata written before #196 has none of them: such an index loads as
/// freshly committed at its stored item count, on the default gate. A key of
/// the wrong shape is ignored with a debug log rather than panicking, so a
/// hand-edited file cannot take the loader down.
pub(crate) fn read_gate_keys(config: &HashMap<String, ConfigValue>, nitems: usize) -> AppendState {
    let usize_key = |key: &str| match config.get(key) {
        Some(ConfigValue::Usize(v)) => Some(*v),
        Some(ConfigValue::OptionUsize(v)) => *v,
        Some(other) => {
            debug!("append gate: metadata key '{key}' is not a usize ({other:?}); using default");
            None
        }
        None => None,
    };
    let token_key = |key: &str| match config.get(key) {
        Some(ConfigValue::String(s)) => Some(s.clone()),
        Some(other) => {
            debug!("append gate: metadata key '{key}' is not a string ({other:?}); using default");
            None
        }
        None => None,
    };

    let appended_since_recompute = usize_key(KEY_APPENDED_SINCE_RECOMPUTE).unwrap_or(0);
    let committed_nitems = usize_key(KEY_COMMITTED_NITEMS)
        // A pre-#196 file has neither key, so this reduces to `nitems`.
        .or_else(|| nitems.checked_sub(appended_since_recompute))
        .unwrap_or(0);
    let recompute_count = usize_key(KEY_RECOMPUTE_COUNT).unwrap_or(0);

    let strategy = match token_key(KEY_RECOMPUTE_STRATEGY) {
        Some(token) => match RecomputeStrategy::from_str(&token) {
            Ok(strategy) => Some(strategy),
            Err(err) => {
                debug!(
                    "append gate: {err}; falling back to {}",
                    RecomputeStrategy::default()
                );
                None
            }
        },
        None => None,
    }
    .unwrap_or_default();

    let last_degenerate_policy = match token_key(KEY_APPEND_DEGENERATE_POLICY) {
        Some(token) => match AppendDegeneratePolicy::from_str(&token) {
            Ok(policy) => Some(policy),
            Err(err) => {
                debug!("append gate: {err}; falling back to the default policy");
                None
            }
        },
        None => None,
    }
    .unwrap_or_default();

    AppendState {
        appended_since_recompute,
        committed_nitems,
        recompute_count,
        strategy,
        last_degenerate_policy,
    }
}

/// Lambdas prepared for one append batch, before anything is written.
struct PreparedBatch {
    /// One lambda per row, in batch order.
    lambdas: Vec<f64>,
    /// Rows whose degenerate lambda was accepted under `AllowRaw`.
    degenerate_raw_stored: usize,
}

impl ArrowSpace {
    /// Score `rows` against the frozen graph `gl` and promote them into the
    /// stored arrays immediately.
    ///
    /// Scoring reuses [`ArrowSpace::try_prepare_query_item`], so projection,
    /// tau mode and the stored lambda range statistics apply exactly as they do
    /// on the query path -- normalisation is inherited, not recomputed.
    /// Promotion then extends `data` (row-major flat storage) and `lambdas`,
    /// raises `nitems`, and rebuilds `lambdas_sorted` over the whole lambda
    /// vector (reset first: the sorted index is additive and already holds the
    /// base entries).
    ///
    /// The call is all-or-nothing. A row of the wrong width, a non-finite
    /// value, or a degenerate lambda under [`AppendDegeneratePolicy::Error`]
    /// fails the whole batch and leaves the index untouched -- every lambda is
    /// computed before the first byte is written.
    ///
    /// After the call `nitems` exceeds the frozen graph's node count. That is a
    /// supported state, not an error: the search paths scan `0..nitems` and
    /// need no changes. The cluster bookkeeping arrays (`cluster_assignments`,
    /// `cluster_sizes`, `centroid_map`, `item_norms`) are **not** extended --
    /// appended rows are unassigned until the caller rebuilds, and the analysis
    /// paths that read them already bounds-check by item index.
    ///
    /// # Cost
    ///
    /// Scoring is `O(batch)` graph-vector products. Promotion is one pass over
    /// the flat buffer: `data` is a `DenseMatrix` whose storage smartcore does
    /// not hand back, so the row-major buffer is reallocated per call --
    /// `O((nitems + batch) * nfeatures)` copy plus an `O(nitems + batch)`
    /// sorted-index rebuild, once per **call**, with a transient second copy of
    /// the matrix in memory. Batch rows per call (which is what a staging
    /// window does); appending one row at a time pays a full copy per row.
    ///
    /// # Errors
    ///
    /// - [`ArrowSpaceError::EmptyItems`] when `rows` is empty.
    /// - [`ArrowSpaceError::DimensionMismatch`] when a row's width differs
    ///   from `nfeatures`.
    /// - [`ArrowSpaceError::NonFiniteQuery`] when a row carries NaN or an
    ///   infinite value.
    /// - [`ArrowSpaceError::DegenerateLambda`] when a row scores a degenerate
    ///   lambda under `Error`, or a non-finite lambda under either policy (a
    ///   non-finite lambda cannot enter the sorted index).
    /// - [`ArrowSpaceError::InvalidConfig`] when `data` no longer matches
    ///   `(nitems, nfeatures)`, e.g. after [`ArrowSpace::drop_data`].
    ///
    /// # Examples
    ///
    /// ```
    /// use arrowspace::append::AppendDegeneratePolicy;
    /// use arrowspace::builder::ArrowSpaceBuilder;
    /// use arrowspace::core::ArrowItem;
    ///
    /// // A deterministic 60-row fixture: 4 unit-norm blobs in 12 dimensions.
    /// let mut seed = 3407u64;
    /// let mut unit_noise = || {
    ///     seed = seed
    ///         .wrapping_mul(6364136223846793005)
    ///         .wrapping_add(1442695040888963407);
    ///     ((seed >> 40) as f64) / 1099511627776.0 - 0.5
    /// };
    /// let rows: Vec<Vec<f64>> = (0..60)
    ///     .map(|i| {
    ///         let mut v: Vec<f64> = (0..12)
    ///             .map(|d| (if d == i % 4 { 1.0 } else { 0.0 }) + 0.3 * unit_noise())
    ///             .collect();
    ///         let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    ///         for x in v.iter_mut() {
    ///             *x /= norm;
    ///         }
    ///         v
    ///     })
    ///     .collect();
    ///
    /// let (mut aspace, gl) = ArrowSpaceBuilder::new()
    ///     .with_seed(3407)
    ///     .with_lambda_graph(1.5, 12, 6, 2.0, None)
    ///     .build(rows.clone());
    ///
    /// let n0 = aspace.nitems;
    /// let fresh: Vec<Vec<f64>> = vec![
    ///     rows[0].iter().map(|x| x + 0.02).collect(),
    ///     rows[1].iter().map(|x| x - 0.02).collect(),
    /// ];
    ///
    /// let summary = aspace
    ///     .try_append_items(&fresh, &gl, AppendDegeneratePolicy::Error)
    ///     .expect("the fresh rows score against the frozen graph");
    /// assert_eq!(summary.added, 2);
    /// assert_eq!(aspace.nitems, n0 + 2);
    /// assert!(!summary.recompute_due, "2 rows is below the 10% gate");
    ///
    /// // Appended rows answer through the existing search entry points.
    /// let lambda = aspace.try_prepare_query_item(&fresh[0], &gl).unwrap();
    /// let hits = aspace
    ///     .try_search_lambda_aware(&ArrowItem::new(&fresh[0], lambda), 3, 0.7)
    ///     .unwrap();
    /// assert_eq!(hits[0].0, n0, "the appended row is its own best match");
    /// ```
    pub fn try_append_items(
        &mut self,
        rows: &[Vec<f64>],
        gl: &GraphLaplacian,
        policy: AppendDegeneratePolicy,
    ) -> Result<AppendSummary, ArrowSpaceError> {
        if rows.is_empty() {
            return Err(ArrowSpaceError::EmptyItems);
        }
        let (data_rows, data_cols) = self.data.shape();
        if data_rows != self.nitems || data_cols != self.nfeatures {
            return Err(ArrowSpaceError::InvalidConfig {
                reason: "append needs the stored row-major matrix: its shape no \
                         longer matches (nitems, nfeatures), e.g. after drop_data",
            });
        }

        // Phase 1 scores everything; no mutation can happen before it succeeds.
        let prepared = self.score_append_batch(rows, gl, policy)?;

        // Phase 2 promotes the whole batch in one pass.
        self.promote_append_batch(rows, prepared, policy)
    }

    /// Frozen-graph lambda for every row of the batch, or the first typed error.
    fn score_append_batch(
        &self,
        rows: &[Vec<f64>],
        gl: &GraphLaplacian,
        policy: AppendDegeneratePolicy,
    ) -> Result<PreparedBatch, ArrowSpaceError> {
        let mut lambdas = Vec::with_capacity(rows.len());
        let mut degenerate_raw_stored = 0usize;

        for (offset, row) in rows.iter().enumerate() {
            // Checked here rather than left to the read-out: a reduced-dimension
            // row is a valid *query* but not a valid *stored* row.
            if row.len() != self.nfeatures {
                return Err(ArrowSpaceError::DimensionMismatch {
                    expected: self.nfeatures,
                    got: row.len(),
                });
            }

            match self.try_prepare_query_item(row, gl) {
                Ok(lambda) => {
                    if !lambda.is_finite() {
                        return Err(ArrowSpaceError::DegenerateLambda { raw: lambda });
                    }
                    lambdas.push(lambda);
                }
                Err(ArrowSpaceError::DegenerateLambda { raw })
                    if policy == AppendDegeneratePolicy::AllowRaw =>
                {
                    // The raw read-out value is what the flag promises to keep.
                    if !raw.is_finite() {
                        return Err(ArrowSpaceError::DegenerateLambda { raw });
                    }
                    debug!(
                        "append: row {offset} scored a degenerate lambda ({raw:.12}); \
                         stored raw under AllowRaw"
                    );
                    lambdas.push(raw);
                    degenerate_raw_stored += 1;
                }
                Err(err) => return Err(err),
            }
        }

        Ok(PreparedBatch {
            lambdas,
            degenerate_raw_stored,
        })
    }

    /// Write a fully scored batch into the stored arrays and account for it.
    fn promote_append_batch(
        &mut self,
        rows: &[Vec<f64>],
        prepared: PreparedBatch,
        policy: AppendDegeneratePolicy,
    ) -> Result<AppendSummary, ArrowSpaceError> {
        let PreparedBatch {
            lambdas,
            degenerate_raw_stored,
        } = prepared;
        debug_assert_eq!(lambdas.len(), rows.len());

        let added = rows.len();
        let nfeatures = self.nfeatures;
        let start = self.nitems;

        // One pass over the existing buffer in logical row order (the layout
        // flag is private in smartcore), then the new rows at the tail. The
        // result is row-major, so every row stays a contiguous slice.
        let mut flat = Vec::with_capacity((start + added) * nfeatures);
        flat.extend(self.data.iterator(0).copied());
        for row in rows {
            flat.extend_from_slice(row);
        }
        self.data = DenseMatrix::new(start + added, nfeatures, flat, false)
            .expect("flat buffer length matches (nitems + added) x nfeatures");

        self.lambdas.extend_from_slice(&lambdas);
        self.nitems += added;
        self.append_state.appended_since_recompute += added;
        self.append_state.last_degenerate_policy = policy;

        // SortedLambdas::build_from only adds, so the base entries would be
        // duplicated if the index were not reset first.
        self.lambdas_sorted = SortedLambdas::new();
        self.lambdas_sorted.build_from(&self.lambdas);

        let recompute_due = self.append_state.recompute_due();
        info!(
            "append: promoted {} rows (ids {}..{}) against a {}-node frozen graph; \
             nitems {} -> {}, appended_since_recompute {}, recompute_due {}, \
             degenerate raw stored {}",
            added,
            start,
            start + added,
            self.append_state.committed_nitems,
            start,
            self.nitems,
            self.append_state.appended_since_recompute,
            recompute_due,
            degenerate_raw_stored,
        );

        Ok(AppendSummary {
            added,
            nitems: self.nitems,
            appended_since_recompute: self.append_state.appended_since_recompute,
            recompute_due,
            degenerate_raw_stored,
        })
    }

    /// Set the recompute gate. The resolved strategy is what
    /// [`ArrowSpace::recompute_status`] and later summaries report against, and
    /// what the `storage` feature persists. Changing it reclassifies existing
    /// accrual; it never rebuilds anything.
    pub fn set_recompute_strategy(&mut self, strategy: RecomputeStrategy) {
        debug!("append: recompute strategy set to {strategy}");
        self.append_state.strategy = strategy;
    }

    /// Record how many full spectrum recomputes the caller has performed for
    /// this dataset.
    ///
    /// The library never rebuilds, so it can only carry the number: the
    /// datastore layer that owns rebuild accounting sets it, and the `storage`
    /// feature persists it. It does not affect the gate.
    pub fn set_recompute_count(&mut self, count: usize) {
        self.append_state.recompute_count = count;
    }

    /// Gate snapshot: `(appended_since_recompute, committed_nitems, due)`.
    pub fn recompute_status(&self) -> (usize, usize, bool) {
        (
            self.append_state.appended_since_recompute,
            self.append_state.committed_nitems,
            self.append_state.recompute_due(),
        )
    }
}
