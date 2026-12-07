//! Multi-weight lambda-aware search (issue #198).
//!
//! A downstream workload (the CVE blend sweep behind issue #198) evaluates the
//! same query against the same index at several blend weights. The existing
//! single-weight entry points each redo the whole per-item scan, so the query
//! row is copied, the item norms and the dot products are recomputed once per
//! requested alpha, even though only the blend changes.
//!
//! This module adds an opt-in fused alternative:
//!
//! - [`ArrowSpace::try_search_lambda_aware_multi`]: the scan policy, fused
//!   across weights (reference: [`ArrowSpace::try_search_lambda_aware`]).
//! - [`ArrowSpace::try_search_lambda_aware_hybrid_multi`]: the hybrid policy
//!   with its candidate union, fused across weights (reference:
//!   [`ArrowSpace::search_lambda_aware_hybrid`]).
//! - [`ArrowSpace::try_prepare_multi_search`]: prepare the query (projection,
//!   lambda read-out, validation) once and reuse it across both policies.
//!
//! # Exactness
//!
//! Every weight slot must equal the corresponding repeated single-weight call
//! bit for bit: the same indices, in the same order, with identical score
//! `to_bits()`. The fused code therefore reuses the reference arithmetic
//! verbatim: `ArrowItem::norm`, the same `zip/map/sum` dot-product fold, and
//! the same `alpha * cosine + (1.0 - alpha) * lambda_component` blend
//! expression, moved out of the alpha loop instead of rewritten. No SIMD
//! reassociation, no reduction-order change, no blended substitution of the
//! hybrid candidate union.
//!
//! The selection step differs in mechanism but not in outcome: the scan
//! reference sorts all `N` rows with a stable sort keyed on the score (so ties
//! keep their ascending-index order) and truncates to `k`, while the fused path
//! keeps a bounded heap per weight ordered by (score descending, index
//! ascending). Both select the same top-`k` set in the same order.
//!
//! # Documented divergence: non-finite and signed-zero scores
//!
//! The comparison uses `f64::total_cmp` (the hybrid entry point's own choice,
//! #187) rather than the scan reference's `partial_cmp(...).unwrap()`. For
//! finite scores, including a shared `+0.0`, the two orderings agree. They
//! differ only where the reference cannot produce an answer at all or treats
//! distinct bit patterns as equal:
//!
//! - a `NaN` score panics in the scan reference and is ordered last by
//!   `total_cmp` here, so one corrupt row no longer aborts a whole sweep;
//! - `-0.0` sorts below `+0.0` instead of tying with it, which can reorder two
//!   items whose blended scores are the two signed zeroes.
//!
//! A zero-norm query produces `+0.0` (the cosine guard returns a literal `0.0`),
//! so it is not affected.
//!
//! # Stale prepared state
//!
//! [`PreparedSearch`] holds a reference to the index, so the borrow checker
//! rejects any `&mut` index operation while a prepared handle is alive. There
//! is no cache, no `RefCell`, and no generation counter keyed on `nitems`:
//! prepared state cannot outlive a mutation, so the append path landing in the
//! same release (#196) cannot invalidate a live handle behind its back.
//!
//! # Memory
//!
//! Per call the fused scan holds `W` bounded heaps of at most `k` entries plus
//! one reusable row buffer of `F` doubles: `O(W * k + F)`, independent of `N`.
//! It never materialises an `N x W` score matrix.
//!
//! # Measurement
//!
//! The expected win is one item walk instead of `W`: the reference repeats the
//! row copy, the query norm, the item norm and the dot product per weight. The
//! acceptance numbers are produced by the `arrowspace-benches` `search` /
//! `iai_search` legs, not by this repository's quick-reference bench.

use std::collections::BinaryHeap;

use rayon::prelude::*;
use smartcore::linalg::basic::arrays::Array2;

use crate::core::{ArrowItem, ArrowSpace, SEMANTIC_THRESHOLD, ScoredItem};
use crate::error::ArrowSpaceError;
use crate::graph::GraphLaplacian;

use log::debug;

/// One result set per requested weight, in the caller's order.
///
/// `out[w]` is what the matching single-weight entry point returns for
/// `alphas[w]`. Duplicate weights produce duplicate (identical) result sets:
/// they are not deduplicated, because callers index the output by position.
pub type MultiSearchResults = Vec<Vec<(usize, f64)>>;

/// A blend weight paired with its complement.
///
/// `beta` is precomputed once per weight (as `search_lambda_aware_hybrid` does)
/// so the blend expression matches the reference bit for bit.
#[derive(Clone, Copy, Debug)]
struct Blend {
    alpha: f64,
    beta: f64,
}

impl Blend {
    #[inline]
    fn new(alpha: f64) -> Self {
        Self {
            alpha,
            beta: 1.0 - alpha,
        }
    }
}

/// Per-weight bounded top-k state for the fused hybrid pass.
///
/// Mirrors the thread-local state of `search_lambda_aware_hybrid`: the top-k
/// heap, the best-cosine item (index, cosine, blended score) and the
/// near-duplicate set. Each weight owns a copy so every entry-point rule is
/// applied to its own blend, exactly as a separate call would.
#[derive(Debug)]
struct HybridWeight {
    heap: BinaryHeap<ScoredItem>,
    /// `(index, cosine, blended score)` of the best-cosine item seen so far.
    sem_best: (usize, f64, f64),
    high_sem: Vec<(usize, f64)>,
}

impl HybridWeight {
    #[inline]
    fn new(capacity: usize) -> Self {
        Self {
            heap: BinaryHeap::with_capacity(capacity),
            sem_best: (0, f64::NEG_INFINITY, f64::NEG_INFINITY),
            high_sem: Vec::new(),
        }
    }
}

/// Validate a blend-weight list.
///
/// Each alpha must be finite and inside `[0, 1]`. An empty list is valid and
/// simply asks for no result sets.
fn validate_alphas(alphas: &[f64]) -> Result<(), ArrowSpaceError> {
    for &alpha in alphas {
        if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
            return Err(ArrowSpaceError::InvalidAlpha { alpha });
        }
    }
    Ok(())
}

/// Copy item row `i` into a reusable buffer.
///
/// Uses the same access path as `ArrowSpace::get_item` (`get_row().iterator()`),
/// so the values are identical whichever orientation the backing
/// `DenseMatrix` uses, and no per-item `Vec` is allocated when the buffer is
/// already wide enough.
#[inline]
fn copy_row(aspace: &ArrowSpace, i: usize, buf: &mut Vec<f64>) {
    buf.clear();
    buf.extend(aspace.data.get_row(i).iterator(0).copied());
}

/// Cosine of the query against one row, with the query norm hoisted out.
///
/// Same guard and same fold order as `ArrowItem::cosine_similarity`: the
/// denominator is `norm(query) * norm(row)`, and a zero denominator yields
/// `0.0` (degenerate query or item row, not an error - see the module docs).
#[inline]
fn cosine_with_query_norm(query: &[f64], query_norm: f64, row: &[f64]) -> f64 {
    let denom = query_norm * ArrowItem::norm(row);
    if denom > 0.0 {
        let dot: f64 = query.iter().zip(row.iter()).map(|(a, b)| a * b).sum();
        dot / denom
    } else {
        0.0
    }
}

/// Lambda component similarity, matching `ArrowItem::lambda_component_similarity`.
#[inline]
fn lambda_component(query_lambda: f64, item_lambda: f64) -> f64 {
    let lambda_diff = (query_lambda - item_lambda).abs();
    1.0 - lambda_diff.min(1.0)
}

/// Insert into a bounded top-k heap with the reference tie policy.
#[inline]
fn push_bounded(heap: &mut BinaryHeap<ScoredItem>, candidate: ScoredItem, k: usize) {
    if heap.len() < k {
        heap.push(candidate);
    } else if let Some(&min) = heap.peek()
        && candidate.is_better_than(min)
    {
        heap.pop();
        heap.push(candidate);
    }
}

/// Drain a heap into `(index, score)` pairs, score descending, ties by index.
#[inline]
fn heap_to_results(heap: BinaryHeap<ScoredItem>) -> Vec<(usize, f64)> {
    heap.into_sorted_vec()
        .into_iter()
        .map(|s| (s.index, s.score))
        .collect()
}

impl ArrowSpace {
    /// Prepare a query once for multi-weight search.
    ///
    /// Applies the existing `try_prepare_query_item` rules (non-finite query,
    /// dimension mismatch, degenerate lambda all surface as typed errors) and
    /// freezes the result into a [`PreparedSearch`] handle that borrows `self`.
    ///
    /// The borrow is the invalidation rule: while the handle is alive the index
    /// cannot be mutated, so a prepared query can never be scored against a
    /// graph it was not derived from.
    ///
    /// # Errors
    ///
    /// Propagates the errors of
    /// [`try_prepare_query_item`](ArrowSpace::try_prepare_query_item).
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let prepared = aspace.try_prepare_multi_search(&query, &gl)?;
    /// let results = prepared.try_search_multi(10, &[0.0, 0.5, 1.0])?;
    /// assert_eq!(results.len(), 3);
    /// ```
    pub fn try_prepare_multi_search<'a>(
        &'a self,
        query: &[f64],
        gl: &GraphLaplacian,
    ) -> Result<PreparedSearch<'a>, ArrowSpaceError> {
        let lambda = self.try_prepare_query_item(query, gl)?;
        let item = ArrowItem::new(query, lambda);
        debug!(
            "try_prepare_multi_search: lambda={:.6}, dims={}",
            lambda,
            item.len()
        );
        Ok(PreparedSearch {
            space: self,
            query: item,
        })
    }

    /// Scan-policy lambda-aware search at several blend weights in one pass.
    ///
    /// Drops in for calling [`try_search_lambda_aware`](ArrowSpace::try_search_lambda_aware)
    /// once per alpha: row copies, item norms, dot products and the lambda
    /// component are computed once per item and shared across weights, while
    /// each weight keeps its own bounded top-k state.
    ///
    /// # Ordering and exactness
    ///
    /// `out[w]` is bit-identical to
    /// `try_search_lambda_aware(query, k, alphas[w])`. Caller order, duplicate
    /// weights and the `k` limit are preserved; ties rank by ascending index.
    ///
    /// # Errors
    ///
    /// * [`ArrowSpaceError::InvalidAlpha`] - any alpha is non-finite or outside
    ///   `[0, 1]` (checked before any scan, and before the query checks).
    /// * [`ArrowSpaceError::DegenerateLambda`] - `query.lambda == 0.0`, the
    ///   same unprepared-query guard the single-weight scan applies.
    /// * [`ArrowSpaceError::DimensionMismatch`] - query length differs from
    ///   `nfeatures`.
    ///
    /// An empty `alphas` list is valid and yields an empty
    /// [`MultiSearchResults`] (still validated against the query rules above).
    /// A zero-norm query is not an error: cosine is guarded to `0.0` by the
    /// reference implementation and the blend degrades to the lambda component,
    /// which the fused path reproduces exactly.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let results = aspace.try_search_lambda_aware_multi(&query, 10, &[0.2, 0.6, 1.0])?;
    /// assert_eq!(results.len(), 3);
    /// ```
    #[inline]
    pub fn try_search_lambda_aware_multi(
        &self,
        query: &ArrowItem,
        k: usize,
        alphas: &[f64],
    ) -> Result<MultiSearchResults, ArrowSpaceError> {
        validate_alphas(alphas)?;

        if query.lambda == 0.0 {
            return Err(ArrowSpaceError::DegenerateLambda { raw: query.lambda });
        }
        if query.len() != self.nfeatures {
            return Err(ArrowSpaceError::DimensionMismatch {
                expected: self.nfeatures,
                got: query.len(),
            });
        }

        debug!(
            "Multi-weight lambda-aware search: k={}, weights={}",
            k,
            alphas.len()
        );
        Ok(self.scan_multi(query, alphas, k))
    }

    /// Hybrid-policy lambda-aware search at several blend weights in one pass.
    ///
    /// Drops in for calling [`search_lambda_aware_hybrid`](ArrowSpace::search_lambda_aware_hybrid)
    /// once per alpha. The candidate union (lambda top-k, near-duplicate
    /// cosine set, best-cosine item) is preserved per weight: blended search is
    /// not substituted for the hybrid recall passes, and the near-duplicate
    /// membership rule stays cosine-only with the blended score reported.
    ///
    /// Scoring runs on the same Rayon fold/reduce shape as the single-weight
    /// hybrid, with one thread-local state block per weight. Determinism comes
    /// from the total order used everywhere (score descending, then ascending
    /// index): bounded top-k selection under a total order is independent of
    /// how Rayon splits and combines the range, so the result cannot depend on
    /// thread scheduling.
    ///
    /// # Ordering and exactness
    ///
    /// `out[w]` is bit-identical to
    /// `search_lambda_aware_hybrid(query, k, alphas[w])`, including `k = 0`
    /// (empty sets, no scan) and duplicate weights.
    ///
    /// # Errors
    ///
    /// * [`ArrowSpaceError::InvalidAlpha`] - any alpha is non-finite or outside
    ///   `[0, 1]`.
    /// * [`ArrowSpaceError::DimensionMismatch`] - query length differs from
    ///   `nfeatures`. The single-weight hybrid panics inside the dot product on
    ///   this input; the multi form reports it, per the `try_*` convention of
    ///   #122/#153. Valid input is unaffected.
    ///
    /// Unlike the scan policy, a `lambda == 0.0` query stays legal here,
    /// matching the reference hybrid, which the energy-mode query path relies
    /// on (a subcentroid lambda of 0 is reachable from
    /// `try_prepare_query_item`).
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let results = aspace.try_search_lambda_aware_hybrid_multi(&query, 10, &[0.2, 0.6, 1.0])?;
    /// assert_eq!(results.len(), 3);
    /// ```
    #[inline]
    pub fn try_search_lambda_aware_hybrid_multi(
        &self,
        query: &ArrowItem,
        k: usize,
        alphas: &[f64],
    ) -> Result<MultiSearchResults, ArrowSpaceError> {
        validate_alphas(alphas)?;

        if query.len() != self.nfeatures {
            return Err(ArrowSpaceError::DimensionMismatch {
                expected: self.nfeatures,
                got: query.len(),
            });
        }

        debug!(
            "Multi-weight hybrid search: k={}, weights={}, query lambda={:.6}",
            k,
            alphas.len(),
            query.lambda
        );
        Ok(self.hybrid_multi(query, alphas, k))
    }

    /// Fused scan pass: one item walk, one score per (item, weight), `W`
    /// bounded heaps.
    fn scan_multi(&self, query: &ArrowItem, alphas: &[f64], k: usize) -> MultiSearchResults {
        if k == 0 || self.nitems == 0 {
            return vec![Vec::new(); alphas.len()];
        }

        let blends: Vec<Blend> = alphas.iter().copied().map(Blend::new).collect();
        // Bounded by the row count: a caller asking for k >> nitems must not
        // reserve k slots per weight.
        let cap = k.min(self.nitems);
        let mut heaps: Vec<BinaryHeap<ScoredItem>> = blends
            .iter()
            .map(|_| BinaryHeap::with_capacity(cap))
            .collect();

        let query_norm = ArrowItem::norm(&query.item);
        let query_lambda = query.lambda;
        let mut row: Vec<f64> = Vec::with_capacity(self.nfeatures);

        for (i, &item_lambda) in self.lambdas.iter().enumerate() {
            copy_row(self, i, &mut row);
            let cosine = cosine_with_query_norm(&query.item, query_norm, &row);
            let lambda_sim = lambda_component(query_lambda, item_lambda);

            for (heap, blend) in heaps.iter_mut().zip(blends.iter()) {
                let score = blend.alpha * cosine + blend.beta * lambda_sim;
                push_bounded(heap, ScoredItem { index: i, score }, k);
            }
        }

        heaps.into_iter().map(heap_to_results).collect()
    }

    /// Fused hybrid pass: one parallel item walk carrying the full hybrid state
    /// (top-k heap, best-cosine item, near-duplicate set) per weight.
    fn hybrid_multi(&self, query: &ArrowItem, alphas: &[f64], k: usize) -> MultiSearchResults {
        if k == 0 {
            return vec![Vec::new(); alphas.len()];
        }

        let blends: Vec<Blend> = alphas.iter().copied().map(Blend::new).collect();
        let query_norm = ArrowItem::norm(&query.item);
        let query_lambda = query.lambda;
        let nfeatures = self.nfeatures;
        // Per-chunk heaps reserve at most the chunk length: an unbounded k must
        // not make every Rayon fold allocate k slots.
        let per_thread_cap = (k / rayon::current_num_threads()).max(1).min(k);

        let merged = (0..self.nitems)
            .into_par_iter()
            .fold(
                || {
                    (
                        blends
                            .iter()
                            .map(|_| HybridWeight::new(per_thread_cap))
                            .collect::<Vec<_>>(),
                        Vec::with_capacity(nfeatures),
                    )
                },
                |(mut state, mut row), i| {
                    copy_row(self, i, &mut row);
                    let cosine = cosine_with_query_norm(&query.item, query_norm, &row);
                    let lambda_sim = lambda_component(query_lambda, self.lambdas[i]);

                    for (slot, blend) in state.iter_mut().zip(blends.iter()) {
                        let lambda_score = blend.alpha * cosine + blend.beta * lambda_sim;

                        // Best-cosine item: cosine decides membership, the
                        // blended score is what gets reported (#187).
                        if cosine > slot.sem_best.1 {
                            slot.sem_best = (i, cosine, lambda_score);
                        }
                        if cosine > SEMANTIC_THRESHOLD {
                            slot.high_sem.push((i, lambda_score));
                        }

                        push_bounded(
                            &mut slot.heap,
                            ScoredItem {
                                index: i,
                                score: lambda_score,
                            },
                            k,
                        );
                    }

                    (state, row)
                },
            )
            .reduce(
                || {
                    (
                        blends
                            .iter()
                            .map(|_| HybridWeight::new(per_thread_cap))
                            .collect::<Vec<_>>(),
                        Vec::new(),
                    )
                },
                |(mut left, lrow), (right, _rrow)| {
                    for (l, r) in left.iter_mut().zip(right) {
                        // Merge semantic best; on cosine ties take the lower
                        // index so the choice is independent of combine order.
                        l.sem_best = if l.sem_best.1 > r.sem_best.1
                            || (l.sem_best.1 == r.sem_best.1 && l.sem_best.0 <= r.sem_best.0)
                        {
                            l.sem_best
                        } else {
                            r.sem_best
                        };
                        l.high_sem.extend(r.high_sem);
                        for item in r.heap {
                            push_bounded(&mut l.heap, item, k);
                        }
                    }
                    (left, lrow)
                },
            );

        merged
            .0
            .into_iter()
            .map(|slot| {
                // Union: near-duplicate set + lambda top-k + best-cosine item.
                // The reference drains the heap in reverse before these two
                // sorts; order here is irrelevant because the dedup keys on the
                // index and the final sort is a total order on (score, index).
                let mut final_results = slot.high_sem;
                final_results.extend(heap_to_results(slot.heap));
                // Guard the degenerate empty-index fold: semantic best is unset
                // only when no item was ever folded in.
                if slot.sem_best.1 > f64::NEG_INFINITY {
                    final_results.push((slot.sem_best.0, slot.sem_best.2));
                }

                // All sources record the same blended score per index, so a
                // sorted-index pass deduplicates the union without a hash map.
                final_results.sort_unstable_by_key(|&(idx, _)| idx);
                final_results.dedup_by_key(|elem| elem.0);

                // Score descending, ties by ascending index: deterministic
                // regardless of set-merge order, and total_cmp removes the
                // partial_cmp().unwrap() NaN panic.
                final_results.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                final_results.truncate(k);
                final_results
            })
            .collect()
    }
}

/// A query prepared once for scoring at several blend weights.
///
/// Created by [`ArrowSpace::try_prepare_multi_search`]. The struct borrows the
/// index (`&'a ArrowSpace`), which is how prepared state is kept fresh: any
/// index mutation needs `&mut self`, and the borrow checker rejects it while a
/// handle exists. Nothing is cached on the index, so there is no invalidation
/// protocol to get wrong and no stale handle to observe after `append`,
/// `update_lambdas` or a rebuild.
///
/// # Examples
///
/// ```ignore
/// let prepared = aspace.try_prepare_multi_search(&query, &gl)?;
/// let blended = prepared.try_search_multi(10, &[0.0, 0.5, 1.0])?;
/// let recalled = prepared.try_search_hybrid_multi(10, &[0.0, 0.5, 1.0])?;
/// assert_eq!(blended.len(), 3);
/// assert_eq!(recalled.len(), 3);
/// ```
///
/// The lifetime is the invalidation rule. Mutating the index while a handle is
/// alive is rejected at compile time, so no result can be produced from a
/// lambda vector the prepared query was not derived from:
///
/// ```compile_fail
/// use arrowspace::builder::ArrowSpaceBuilder;
///
/// let rows = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
/// let (mut aspace, gl) = ArrowSpaceBuilder::default()
///     .with_lambda_graph(1.0, 2, 2, 2.0, None)
///     .with_sparsity_check(false)
///     .build(rows);
///
/// let prepared = aspace
///     .try_prepare_multi_search(&[1.0, 0.5], &gl)
///     .expect("prepare");
/// aspace.update_lambdas(vec![0.1, 0.2, 0.3]);
/// let _ = prepared.try_search_multi(2, &[0.0, 0.5]);
/// ```
#[derive(Debug)]
pub struct PreparedSearch<'a> {
    space: &'a ArrowSpace,
    query: ArrowItem,
}

impl<'a> PreparedSearch<'a> {
    /// The prepared query item (query vector plus its lambda read-out).
    #[inline]
    pub fn query_item(&self) -> &ArrowItem {
        &self.query
    }

    /// The lambda the query was mapped to.
    #[inline]
    pub fn lambda(&self) -> f64 {
        self.query.lambda
    }

    /// Scan-policy search at every requested weight, reusing the prepared
    /// query. Equivalent to repeated
    /// [`try_search_lambda_aware`](ArrowSpace::try_search_lambda_aware) calls.
    #[inline]
    pub fn try_search_multi(
        &self,
        k: usize,
        alphas: &[f64],
    ) -> Result<MultiSearchResults, ArrowSpaceError> {
        self.space
            .try_search_lambda_aware_multi(&self.query, k, alphas)
    }

    /// Hybrid-policy search at every requested weight, reusing the prepared
    /// query. Equivalent to repeated
    /// [`search_lambda_aware_hybrid`](ArrowSpace::search_lambda_aware_hybrid)
    /// calls.
    #[inline]
    pub fn try_search_hybrid_multi(
        &self,
        k: usize,
        alphas: &[f64],
    ) -> Result<MultiSearchResults, ArrowSpaceError> {
        self.space
            .try_search_lambda_aware_hybrid_multi(&self.query, k, alphas)
    }
}
