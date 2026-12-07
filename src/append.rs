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
//! never rebuilds implicitly — it only reports when the recompute gate trips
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

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::core::ArrowSpace;
use crate::error::ArrowSpaceError;
use crate::graph::GraphLaplacian;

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
/// new items' (mean 0.069). Neither is ground truth — both are one epoch of
/// spectral state — so 0.1 is where the frozen epoch stops tracking the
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
                let c: usize = v.parse().map_err(|_| format!("invalid count value '{v}'"))?;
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
    /// Rows promoted since the last rebuild — the gate numerator.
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
    /// Item count at the last rebuild — the ratio gate's denominator. A fresh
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

impl ArrowSpace {
    /// Score `rows` against the frozen graph `gl` and promote them into the
    /// stored arrays immediately. Red-wave stub for the #196 test suite.
    ///
    /// # Errors
    ///
    /// See the implementation for the typed error conditions.
    pub fn try_append_items(
        &mut self,
        _rows: &[Vec<f64>],
        _gl: &GraphLaplacian,
        _policy: AppendDegeneratePolicy,
    ) -> Result<AppendSummary, ArrowSpaceError> {
        unimplemented!("issue #196: red test wave")
    }

    /// Set the recompute gate. Red-wave stub for the #196 test suite.
    pub fn set_recompute_strategy(&mut self, _strategy: RecomputeStrategy) {
        unimplemented!("issue #196: red test wave")
    }

    /// Record the caller's recompute count. Red-wave stub for #196.
    pub fn set_recompute_count(&mut self, _count: usize) {
        unimplemented!("issue #196: red test wave")
    }

    /// Gate snapshot: `(appended_since_recompute, committed_nitems, due)`.
    /// Red-wave stub for #196.
    pub fn recompute_status(&self) -> (usize, usize, bool) {
        unimplemented!("issue #196: red test wave")
    }
}
