//! Feature-signal random walk and diffusion over the combinatorial feature
//! Laplacian (issue #225).
//!
//! Compiled only under the default-off `feature-diffusion` cargo feature.
//! This is an opt-in read-out companion: it changes no graph wiring, no
//! builder defaults, no Rayleigh scoring and no Eugenio analysis, and it
//! mutates nothing (design invariant #5, pipeline separation: the walk plugs
//! into the read-out side and never reaches back into clustering or sampling).
//!
//! # What it does
//!
//! [`FeatureWalk`] is a borrowed random-walk view over an existing
//! combinatorial graph Laplacian `L = D - W` -- specifically the sparse
//! `F x F` feature-space matrix `GraphLaplacian.matrix` built by the pipeline
//! (design invariant #1: the Laplacian is the centerpiece; the walk reads it
//! and derives everything from it, so there is no parallel data path). It
//! applies the random-walk transition
//!
//! ```text
//! P x = x - D^{-1} L x,   i.e.   P = D^{-1} W
//! ```
//!
//! directly over the CSR rows of `L`, never materialising `P` and never
//! densifying the matrix (design invariant #3, sparse-first / flat-first:
//! row iteration over `sprs::CsMat`, degrees cached in contiguous `Vec`s).
//! The only numeric kernel is a sparse matrix-vector product per step --
//! a graph-vector product, not an eigensolver or a continuous optimiser
//! (design invariant #2). Execution is single-threaded in fixed row/column
//! order, so results are bit-deterministic (design invariant #4).
//!
//! # Semantics: node signals, not probability distributions
//!
//! The vectors passed to [`FeatureWalk::step_into`] and
//! [`FeatureWalk::diffuse`] are *node signals*: one scalar per feature-space
//! node of the graph (per feature dimension on a pipeline-built
//! `GraphLaplacian`). This is the Laplacian-smoothing / diffusion view of the
//! feature space. It is NOT a propagator for column probability
//! distributions: `P = D^{-1} W` is row-stochastic, so `P` preserves
//! constants and reversibility (the degree-weighted sum `sum_i d_i * x_i`),
//! not the plain coordinate sum.
//!
//! # Walk modes
//!
//! - [`WalkMode::Ordinary`]: `x_{k+1} = P x_k`.
//! - [`WalkMode::Lazy`]: `x_{k+1} = 0.5 * x_k + 0.5 * (P x_k)` -- the walk
//!   holds half of the current signal each step. Lazy damping removes the
//!   period-2 oscillation an ordinary walk exhibits on bipartite graphs
//!   (see the path example below) while preserving the same stationary
//!   measure.
//!
//! # Worked example (pinned by the test suite and the example binary)
//!
//! Path graph `0-1-2` with unit edge weights, so `W` has edges `(0,1)` and
//! `(1,2)`, degrees `d = [1, 2, 1]`, and initial signal `x_0 = [1, 0, 0]`:
//!
//! - Ordinary step 1: `P x_0 = [0, 0.5, 0]` (mass moves to the single
//!   neighbor of node 0, redistributed over node 1's two edges).
//! - Ordinary step 2: `P x_1 = [0.5, 0, 0.5]` -- the walk oscillates with
//!   period 2 because the path is bipartite.
//! - Lazy step 1: `0.5 * [1, 0, 0] + 0.5 * [0, 0.5, 0] = [0.5, 0.25, 0]`,
//!   confirming the lazy rule is `0.5 * I + 0.5 * P`.
//!
//! # Guarantees
//!
//! - Isolated nodes (zero degree) are left unchanged: their signal passes
//!   through untouched in both modes.
//! - `steps == 0` returns the input unchanged.
//! - Construction validates the combinatorial-Laplacian contract: square
//!   shape, CSR layout, finite entries, non-negative diagonal degrees,
//!   non-positive off-diagonals whose row sum matches the diagonal
//!   (`L = D - W`), and symmetry. Violations return
//!   [`ArrowSpaceError::InvalidLaplacian`] instead of panicking.
//! - Signal inputs are validated per call: a length different from the node
//!   count yields [`ArrowSpaceError::DimensionMismatch`] and `NaN`/`inf`
//!   entries yield [`ArrowSpaceError::NonFiniteQuery`] -- never a panic.
//! - [`FeatureWalk::step_into`] performs no allocation.
//! - [`FeatureWalk::diffuse`] allocates exactly two buffers up front and
//!   ping-pongs between them for every step.
//!
//! # Which Laplacian does `try_from_laplacian` read? (issue #165)
//!
//! On pipeline builds (EigenMaps, and the EnergyMaps bootstrap graph)
//! `GraphLaplacian.matrix` is the `F x F` Laplacian whose nodes enumerate
//! *feature dimensions*, while `nnodes` still reports the item count. The
//! walk therefore keys every size off `matrix.shape()` and never off
//! `nnodes`; on such graphs it diffuses signals over the `F` feature nodes,
//! which is exactly the feature-signal semantics this module promises.
//!
//! # Example
//!
//! ```
//! use arrowspace::diffusion::{FeatureWalk, WalkMode};
//! use sprs::TriMat;
//!
//! // Combinatorial Laplacian L = D - W of the path graph 0-1-2 with unit
//! // weights: degrees [1, 2, 1], off-diagonals -1 on the edges.
//! let mut tm = TriMat::new((3, 3));
//! tm.add_triplet(0, 0, 1.0);
//! tm.add_triplet(0, 1, -1.0);
//! tm.add_triplet(1, 0, -1.0);
//! tm.add_triplet(1, 1, 2.0);
//! tm.add_triplet(1, 2, -1.0);
//! tm.add_triplet(2, 1, -1.0);
//! tm.add_triplet(2, 2, 1.0);
//! let laplacian = tm.to_csr();
//!
//! let walk = FeatureWalk::try_from_matrix(&laplacian).unwrap();
//! assert_eq!(walk.n_nodes(), 3);
//! assert_eq!(walk.degrees(), &[1.0, 2.0, 1.0]);
//!
//! // Ordinary walk: one hop along the path.
//! let ordinary = walk.diffuse(&[1.0, 0.0, 0.0], 1, WalkMode::Ordinary).unwrap();
//! assert_eq!(ordinary, vec![0.0, 0.5, 0.0]);
//!
//! // Lazy walk: half the signal stays put.
//! let lazy = walk.diffuse(&[1.0, 0.0, 0.0], 1, WalkMode::Lazy).unwrap();
//! assert_eq!(lazy, vec![0.5, 0.25, 0.0]);
//! ```

use sprs::CsMat;

use crate::error::ArrowSpaceError;
use crate::graph::GraphLaplacian;

/// Relative/absolute slack accepted when checking the combinatorial
/// Laplacian contract at construction time.
///
/// The pipeline builds `L` by summing edge weights in row order and storing
/// the negated weights as off-diagonals, so a freshly built matrix passes
/// with zero slack. The slack exists for matrices that were round-tripped or
/// assembled elsewhere, where float summation order can differ from the
/// stored diagonal by a few ULPs.
const VALIDATION_TOL: f64 = 1e-9;

/// Mixing rule applied by each diffusion step.
///
/// See the [module docs](self) for the exact formulas and a worked example.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalkMode {
    /// Pure random walk: `x_{k+1} = P x_k` with `P = D^{-1} W`.
    Ordinary,
    /// Lazy random walk: `x_{k+1} = 0.5 * x_k + 0.5 * (P x_k)`; the node
    /// holds half of its current signal at every step.
    Lazy,
}

/// Borrowed random-walk view over a combinatorial feature Laplacian.
///
/// The view caches, once at construction, the diagonal degrees and their
/// inverses in flat contiguous vectors (design invariant #3: no hash maps on
/// the hot path, no per-step allocation). It never mutates the underlying
/// matrix.
#[derive(Debug)]
pub struct FeatureWalk<'a> {
    /// The feature Laplacian `L = D - W` in CSR layout; rows are node
    /// neighborhoods with the diagonal degree stored among them.
    matrix: &'a CsMat<f64>,
    /// Cached diagonal degrees `d_i = L_ii`, indexed by node.
    degrees: Vec<f64>,
    /// Cached inverse degrees `1 / d_i`, with `0.0` for isolated nodes so a
    /// multiply alone neutralises the Laplacian term there.
    inv_degrees: Vec<f64>,
}

impl<'a> FeatureWalk<'a> {
    /// Build a walk view from a pipeline graph Laplacian.
    ///
    /// Reads `graph.matrix`, which on EigenMaps builds is the `F x F`
    /// feature-space Laplacian (see the module-level note on issue #165 --
    /// `graph.nnodes` is the item count and is deliberately ignored).
    ///
    /// Returns [`ArrowSpaceError::InvalidLaplacian`] when the matrix does not
    /// satisfy the combinatorial-Laplacian contract validated in
    /// [`Self::try_from_matrix`].
    ///
    /// # Example
    ///
    /// ```
    /// use arrowspace::diffusion::FeatureWalk;
    /// use arrowspace::graph::GraphParams;
    /// use arrowspace::laplacian::build_laplacian_matrix;
    /// use smartcore::linalg::basic::arrays::Array2;
    /// use smartcore::linalg::basic::matrix::DenseMatrix;
    ///
    /// // 4 items x 3 features: the constructor transposes nothing itself,
    /// // so pass the transposed matrix to get the F x F feature Laplacian.
    /// let items = vec![
    ///     vec![1.0, 0.0, 0.0],
    ///     vec![0.8, 0.6, 0.0],
    ///     vec![0.0, 1.0, 0.0],
    ///     vec![0.0, 0.0, 1.0],
    /// ];
    /// let params = GraphParams {
    ///     eps: 0.5,
    ///     k: 3,
    ///     topk: 3,
    ///     p: 2.0,
    ///     sigma: Some(0.1),
    ///     normalise: true,
    ///     sparsity_check: false,
    /// };
    /// let gl = build_laplacian_matrix(
    ///     DenseMatrix::from_2d_vec(&items).unwrap().transpose(),
    ///     &params,
    ///     Some(4),
    ///     false,
    /// );
    ///
    /// let walk = FeatureWalk::try_from_laplacian(&gl).unwrap();
    /// // Nodes are the 3 feature dimensions, not the 4 items (#165).
    /// assert_eq!(walk.n_nodes(), 3);
    /// assert_eq!(gl.nnodes, 4);
    /// ```
    pub fn try_from_laplacian(graph: &'a GraphLaplacian) -> Result<Self, ArrowSpaceError> {
        Self::try_from_matrix(&graph.matrix)
    }

    /// Build a walk view directly from a sparse combinatorial Laplacian.
    ///
    /// Validation performed here (all failures yield
    /// [`ArrowSpaceError::InvalidLaplacian`], never a panic):
    ///
    /// 1. square shape and at least one node;
    /// 2. CSR layout, so rows are contiguous node neighborhoods;
    /// 3. every stored entry finite;
    /// 4. diagonal non-negative (degree) and off-diagonal non-positive
    ///    (negated weights `L_ij = -W_ij <= 0`);
    /// 5. diagonal equals the row's edge-weight sum within
    ///    [`VALIDATION_TOL`], i.e. `L` really is `D - W` with row sums of
    ///    zero;
    /// 6. symmetry within [`VALIDATION_TOL`], required for the degree-
    ///    weighted volume `sum_i d_i * x_i` to be walk-invariant.
    ///
    /// Costs one pass over the non-zeros plus one mirror lookup per upper
    /// triangle entry; it runs at construction, never per step.
    pub fn try_from_matrix(matrix: &'a CsMat<f64>) -> Result<Self, ArrowSpaceError> {
        let (rows, cols) = matrix.shape();
        if rows != cols {
            return Err(invalid_laplacian("matrix is not square"));
        }
        if rows == 0 {
            return Err(invalid_laplacian("matrix has no nodes"));
        }
        if !matrix.is_csr() {
            return Err(invalid_laplacian(
                "matrix is not CSR; rows must be contiguous node neighborhoods",
            ));
        }

        // Pass 1: per-row sign / finiteness checks and the L = D - W degree
        // contract. Fixed column order keeps the scan deterministic.
        let mut degrees = vec![0.0f64; rows];
        for (i, row) in matrix.outer_iterator().enumerate() {
            let mut diag = 0.0f64;
            let mut weight_sum = 0.0f64; // off-diagonal W_ij = -L_ij >= 0
            for (j, &value) in row.iter() {
                if !value.is_finite() {
                    return Err(invalid_laplacian(
                        "matrix contains non-finite weights (NaN or Infinity)",
                    ));
                }
                if i == j {
                    if value < 0.0 {
                        return Err(invalid_laplacian("negative diagonal degree"));
                    }
                    diag = value;
                } else {
                    if value > 0.0 {
                        return Err(invalid_laplacian(
                            "positive off-diagonal entry (negative edge weight)",
                        ));
                    }
                    weight_sum += -value;
                }
            }
            if (diag - weight_sum).abs() > VALIDATION_TOL * diag.max(1.0) {
                return Err(invalid_laplacian(
                    "diagonal degree differs from the row's edge-weight sum (L != D - W)",
                ));
            }
            degrees[i] = diag;
        }

        // Pass 2: symmetry. Scan stored upper-triangle entries and binary
        // search the mirror via CsMat::get; construction-time cost only.
        // Without symmetry, sum_i d_i * x_i would not be walk-invariant.
        for (i, row) in matrix.outer_iterator().enumerate() {
            for (j, &value) in row.iter() {
                if i >= j {
                    continue;
                }
                let mirror = matrix.get(j, i).copied().unwrap_or(0.0);
                if (mirror - value).abs() > VALIDATION_TOL * value.abs().max(1.0) {
                    return Err(invalid_laplacian("matrix is not symmetric"));
                }
            }
        }

        // Flat-first inverse cache: 1/d per node, 0.0 for isolated nodes so
        // the degree term annihilates without a branch in the matvec.
        let inv_degrees = degrees
            .iter()
            .map(|&d| if d > 0.0 { 1.0 / d } else { 0.0 })
            .collect();

        Ok(Self {
            matrix,
            degrees,
            inv_degrees,
        })
    }

    /// Number of feature-graph nodes the walk operates on.
    ///
    /// Equal to `matrix.shape().0` of the source Laplacian -- on pipeline
    /// builds this is the feature count `F`, not the item count
    /// `GraphLaplacian::nnodes` (issue #165).
    pub fn n_nodes(&self) -> usize {
        self.degrees.len()
    }

    /// Cached diagonal degrees `d_i = L_ii`, one per node.
    ///
    /// A zero entry marks an isolated node: its signal is never moved by the
    /// walk.
    pub fn degrees(&self) -> &[f64] {
        &self.degrees
    }

    /// Apply exactly one diffusion step, writing into a caller-owned buffer.
    ///
    /// Computes `P x = x - D^{-1} L x` over the sparse rows without
    /// materialising `P`, then mixes according to `mode` (lazy keeps half the
    /// input). Isolated nodes are copied through unchanged. Performs no
    /// allocation.
    ///
    /// `input` and `output` must each have [`Self::n_nodes`] entries and
    /// only finite values; violations are reported as
    /// [`ArrowSpaceError::DimensionMismatch`] and
    /// [`ArrowSpaceError::NonFiniteQuery`]. The buffers may alias only in the
    /// sense that they are separate slices; passing overlapping slices gives
    /// undefined results, so callers should keep them distinct (or use
    /// [`Self::diffuse`], which manages buffer ping-pong for them).
    ///
    /// # Example
    ///
    /// ```
    /// use arrowspace::diffusion::{FeatureWalk, WalkMode};
    /// use sprs::TriMat;
    ///
    /// let mut tm = TriMat::new((3, 3));
    /// for (i, j, v) in [
    ///     (0, 0, 1.0),
    ///     (0, 1, -1.0),
    ///     (1, 0, -1.0),
    ///     (1, 1, 2.0),
    ///     (1, 2, -1.0),
    ///     (2, 1, -1.0),
    ///     (2, 2, 1.0),
    /// ] {
    ///     tm.add_triplet(i, j, v);
    /// }
    /// let laplacian = tm.to_csr();
    /// let walk = FeatureWalk::try_from_matrix(&laplacian).unwrap();
    ///
    /// let input = [1.0, 0.0, 0.0];
    /// let mut output = [0.0; 3];
    /// walk.step_into(&input, &mut output, WalkMode::Ordinary).unwrap();
    /// assert_eq!(output, [0.0, 0.5, 0.0]);
    /// ```
    pub fn step_into(
        &self,
        input: &[f64],
        output: &mut [f64],
        mode: WalkMode,
    ) -> Result<(), ArrowSpaceError> {
        self.validate_signal(input)?;
        if output.len() != self.n_nodes() {
            return Err(ArrowSpaceError::DimensionMismatch {
                expected: self.n_nodes(),
                got: output.len(),
            });
        }

        // P x = x - D^{-1} L x, one CSR row per node: a single graph-vector
        // product over the stored non-zeros. No materialised P or W, no
        // allocation (invariant #2: discrete graph-vector products only;
        // invariant #3: sparse-first, flat-first).
        for (i, row) in self.matrix.outer_iterator().enumerate() {
            let xi = input[i];
            if self.degrees[i] == 0.0 {
                // Isolated node: no edges to walk along; the signal passes
                // through unchanged in both modes.
                output[i] = xi;
                continue;
            }
            let mut lx = 0.0f64;
            for (j, &l_ij) in row.iter() {
                lx += l_ij * input[j];
            }
            let px = xi - lx * self.inv_degrees[i];
            output[i] = match mode {
                WalkMode::Ordinary => px,
                WalkMode::Lazy => 0.5 * xi + 0.5 * px,
            };
        }
        Ok(())
    }

    /// Run `steps` diffusion steps and return the resulting node signal.
    ///
    /// Zero steps return a copy of the input unchanged. Internally the
    /// implementation allocates exactly two buffers and reuses them for the
    /// whole run (swapping per step), so cost is `O(steps * nnz)` time and
    /// `O(n_nodes)` extra space regardless of `steps`.
    ///
    /// Signal validation matches [`Self::step_into`]: length mismatch yields
    /// [`ArrowSpaceError::DimensionMismatch`], non-finite entries yield
    /// [`ArrowSpaceError::NonFiniteQuery`].
    ///
    /// # Example
    ///
    /// ```
    /// use arrowspace::diffusion::{FeatureWalk, WalkMode};
    /// use sprs::TriMat;
    ///
    /// let mut tm = TriMat::new((3, 3));
    /// for (i, j, v) in [
    ///     (0, 0, 1.0),
    ///     (0, 1, -1.0),
    ///     (1, 0, -1.0),
    ///     (1, 1, 2.0),
    ///     (1, 2, -1.0),
    ///     (2, 1, -1.0),
    ///     (2, 2, 1.0),
    /// ] {
    ///     tm.add_triplet(i, j, v);
    /// }
    /// let laplacian = tm.to_csr();
    /// let walk = FeatureWalk::try_from_matrix(&laplacian).unwrap();
    ///
    /// // Zero steps: identity.
    /// assert_eq!(
    ///     walk.diffuse(&[1.0, 0.0, 0.0], 0, WalkMode::Ordinary).unwrap(),
    ///     vec![1.0, 0.0, 0.0]
    /// );
    /// // Two ordinary steps on the path oscillate back onto the endpoints.
    /// assert_eq!(
    ///     walk.diffuse(&[1.0, 0.0, 0.0], 2, WalkMode::Ordinary).unwrap(),
    ///     vec![0.5, 0.0, 0.5]
    /// );
    /// ```
    pub fn diffuse(
        &self,
        input: &[f64],
        steps: usize,
        mode: WalkMode,
    ) -> Result<Vec<f64>, ArrowSpaceError> {
        self.validate_signal(input)?;
        let mut current = input.to_vec();
        if steps == 0 {
            return Ok(current);
        }
        // Exactly two buffers for the whole run: write the step into the
        // scratch, then swap so the previous buffer becomes the next
        // scratch. No allocation per step.
        let mut scratch = vec![0.0; self.n_nodes()];
        for _ in 0..steps {
            self.step_into(&current, &mut scratch, mode)?;
            std::mem::swap(&mut current, &mut scratch);
        }
        Ok(current)
    }

    /// Shared signal input check: matching length and all-finite entries.
    fn validate_signal(&self, input: &[f64]) -> Result<(), ArrowSpaceError> {
        if input.len() != self.n_nodes() {
            return Err(ArrowSpaceError::DimensionMismatch {
                expected: self.n_nodes(),
                got: input.len(),
            });
        }
        if !input.iter().all(|v| v.is_finite()) {
            return Err(ArrowSpaceError::NonFiniteQuery);
        }
        Ok(())
    }
}

/// Shorthand for the combinatorial-Laplacian validation error.
fn invalid_laplacian(reason: &'static str) -> ArrowSpaceError {
    ArrowSpaceError::InvalidLaplacian { reason }
}
