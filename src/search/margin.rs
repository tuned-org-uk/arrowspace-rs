//! Top-k membership certificates for an existing cosine ranking (#239).

/// Counts in cosine order. No claim is made about order within the top k.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MarginReport {
    /// Certified prefix length.
    pub included: usize,
    /// Certified suffix length.
    pub excluded: usize,
    /// Remaining middle rows, including uncertain comparisons.
    pub undecided: usize,
    /// Subset of `undecided` at the strict threshold or within rounding error.
    pub uncertain: usize,
}

impl MarginReport {
    /// Whether the cosine and blended top-k sets must coincide.
    pub fn set_certified(&self) -> bool {
        self.undecided == 0
    }
}

/// Invalid inputs are distinct from a valid but inconclusive comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarginError {
    Alpha,
    QueryIndex,
    RowIndex,
    Ranking,
}

impl std::fmt::Display for MarginError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Alpha => "alpha must be in [0, 1]",
            Self::QueryIndex => "query lambda must be in [0, 1]",
            Self::RowIndex => "row lambdas must be in [0, 1]",
            Self::Ranking => "expected every row ID once in descending finite cosine order",
        })
    }
}

impl std::error::Error for MarginError {}

/// Diagnose stability given all `(row ID, cosine)` pairs, in descending order.
/// Use the same query and snapshot for cosines and prepared `lambdas` (indexed
/// by row ID). Ties may appear in either order. Cost: O(n) time and n flags.
///
/// For query index `a`, proximity lies between `1 - max(a, 1-a)` and 1.
/// A prefix row must beat the best possible outsider (rank k+1); a suffix
/// row must lose to the worst possible insider (rank k). Only strict gaps
/// count. Empty and full sets are certified by cardinality.
///
/// This diagnostic accepts the mathematical endpoint `a = 0`. The scan
/// rejects a zero query lambda: propagate preparation and search errors
/// before calling this function. It does not validate the source vectors.
///
/// ```
/// use arrowspace::search::margin::cosine_margin;
/// let r = cosine_margin(&[(1, 0.75), (0, 0.0)], &[0., 1.], 0.5, 0.5, 1)?;
/// assert!(r.set_certified());
/// # Ok::<(), arrowspace::search::margin::MarginError>(())
/// ```
pub fn cosine_margin(
    ranking: &[(usize, f64)],
    lambdas: &[f64],
    a: f64,
    alpha: f64,
    k: usize,
) -> Result<MarginReport, MarginError> {
    let unit = 0.0..=1.0;
    if !unit.contains(&alpha) {
        return Err(MarginError::Alpha);
    }
    if !unit.contains(&a) {
        return Err(MarginError::QueryIndex);
    }
    let n = lambdas.len();
    if ranking.len() != n {
        return Err(MarginError::Ranking);
    }
    let mut seen = vec![false; n];
    let mut previous = f64::INFINITY;
    for &(id, cosine) in ranking {
        if id >= n || seen[id] || !cosine.is_finite() || cosine > previous {
            return Err(MarginError::Ranking);
        }
        if !unit.contains(&lambdas[id]) {
            return Err(MarginError::RowIndex);
        }
        seen[id] = true;
        previous = cosine;
    }
    let k = k.min(n);
    let mut report = MarginReport {
        included: k,
        excluded: n - k,
        undecided: 0,
        uncertain: 0,
    };
    if k == 0 || k == n {
        return Ok(report);
    }

    // Enclose both real and rounded endpoint scores. IEEE binary64, nearest
    // rounding, separate operations as in ArrowItem::lambda_similarity.
    // Monotonicity puts the minimum proximity at a row lambda of 0 or 1.
    let beta = 1.0 - alpha;
    let distance = a.max((1.0 - a).next_up()).min(1.0);
    let low = beta.next_down().max(0.) * (1.0 - distance).next_down().max(0.);
    let high = beta.next_up();
    for (i, &(_, cosine)) in ranking.iter().enumerate() {
        let (better, worse) = if i < k {
            (cosine, ranking[k].1)
        } else {
            (ranking[k - 1].1, cosine)
        };
        let (strict, uncertain) = if alpha == 1. {
            (better > worse, false)
        } else if alpha == 0. || better == worse {
            (false, false)
        } else {
            let lower = ((alpha * better).next_down() + low.next_down()).next_down();
            let upper = ((alpha * worse).next_up() + high).next_up();
            // If even the largest possible gap is below the smallest
            // possible width, this is ambiguity, not numerical uncertainty.
            let gap_max = (alpha * (better - worse).next_up()).next_up();
            let width_min = (beta.next_down() * a.max((1. - a).next_down())).next_down();
            (lower > upper, gap_max >= width_min)
        };
        if !strict {
            if i < k {
                report.included -= 1;
            } else {
                report.excluded -= 1;
            }
            report.undecided += 1;
            report.uncertain += usize::from(uncertain);
        }
    }
    Ok(report)
}
