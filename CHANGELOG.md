# Changelog

All notable changes to `arrowspace` are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [SemVer](https://semver.org/).

## [0.33.0] — unreleased

- Added `search::margin::cosine_margin` to certify top-k membership from a
  full cosine ranking and prepared lambda indices (#239). The `search_bounds`
  example measures coverage and compares residual bounds with the exhaustive
  scan (#233). Search entry points are unchanged.

## [0.32.0] — tagged `v0.32`

- Automatic cluster-count and radius selection now use Euclidean e-means by
  default (#224). To reproduce the previous solver choice, use
  `builder.with_clustering_solver(ClusteringSolver::KMeans)` with
  `arrowspace::clustering::ClusteringSolver`.

## [0.31.0] — added

### Added — Append primitive behind the default-off `append` feature (#196)

`ArrowSpace::try_append_items(rows, gl, policy)` scores new rows against the
frozen graph with the existing query machinery and promotes them into the
stored arrays in the same call: no pending buffer, no search-side merging, so
every existing search entry point returns the appended rows unchanged. The
library never rebuilds implicitly: `RecomputeStrategy::{Ratio, Count, Manual}`
accrue a gate reported through `AppendSummary::recompute_due` and
`recompute_status()`; the caller rebuilds through `ArrowSpaceBuilder` and
replaces the instance. With `storage` enabled, the gate counters and the
last-used policy persist in the metadata JSON, so an appended index survives
a store/reload cycle. Batches are all-or-nothing: a degenerate row under
`AppendDegeneratePolicy::Error` (default) or a dimension mismatch fails the
whole call with nothing promoted; `AllowRaw` stores finite raw lambdas and
counts them. Cluster bookkeeping (`cluster_assignments`, `cluster_sizes`,
`centroid_map`, `item_norms`) intentionally stays at base length until the
caller rebuilds. Note: promotion copies the stored dense matrix per call
(smartcore keeps `values` private), so throughput is amortised over batches;
the per-row call shape at production scale is measured by the
`arrowspace-benches` gate, not assumed.

### Added — Multi-weight lambda-aware search (#198)

New unconditional entry points in `arrowspace::search::multiweight`:
`ArrowSpace::try_search_lambda_aware_multi`,
`ArrowSpace::try_search_lambda_aware_hybrid_multi`, and
`ArrowSpace::try_prepare_multi_search` returning a borrowing
`PreparedSearch<'a>` handle (no mutable cache: a handle cannot straddle an
append, enforced at compile time). One fused item walk scores every requested
blend weight with per-weight bounded heaps, producing bit-identical index and
score results (pinned via `f64::to_bits()`) to repeated single-weight calls,
preserving weight order, duplicate weights, per-entry-point tie policy and
the hybrid candidate-union semantics. Alpha validation raises the new
`ArrowSpaceError::InvalidAlpha` (single-weight methods stay permissive).
Ship gate: the speedup is established by the `arrowspace-benches` leg run
against this release; no local timing evidence was taken.

### Added — Feature-signal diffusion behind the default-off `feature-diffusion` feature (#225)

`arrowspace::diffusion::FeatureWalk<'a>` runs a random-walk/diffusion of node
signals over the existing combinatorial feature Laplacian
(`P x = x - D^{-1} L x`, `P = D^{-1} W`, never materialised) with
`WalkMode::{Ordinary, Lazy}`: `step_into` is allocation-free, `diffuse` reuses
two buffers. Construction validates squareness, CSR layout, finite entries and
the `L = D - W` contract through the cfg-gated
`ArrowSpaceError::InvalidLaplacian`; isolated nodes keep their signal, zero
steps are identity, and the degree-weighted signal sum is preserved. Graph
wiring, builder defaults, Rayleigh scoring and Eugenio are unchanged. Runnable
reference: `cargo run --features feature-diffusion --example
feature_walk_diffusion`.

### Changed — smartcore 0.7.0 -> 0.8.0 (dependency)

ArrowSpace uses only the kmeans, cosine-pair, linalg (arrays/matrix) and
numerical-preprocessing surfaces; the 0.8 breaking changes (forest
`MaxFeatures`, soft voting, model serialisation) do not touch this crate, and
the tree type-checks unchanged. The 0.8 variance/`StandardScaler`
numerical-stability work MAY shift pilot clustering outputs; the release CI
determinism and quality tests are the adjudicator. Downstream: `DenseMatrix`
appears in the public API (`ArrowSpace::data`), so consumers must move to
smartcore 0.8 together with this release — pyarrowspace needs a coordinated
`arrowspace 0.31 + smartcore ^0.8` bump (it is pinned `0.30.0 + ^0.6` today).

### Changed — test tiers and CI

Acceptance suites are tiered: fast deterministic tests (seed 3407) run in the
default suite; scale tests (`10500x384` reference experiment, `20k x 384`
parity sweeps) carry `#[ignore = "ci-long: ..."]` and run only in the new
name-scoped `long-tests` CI job. CI gains build and test legs for `append`,
`append,storage` and `feature-diffusion`.

### Downstream notes

- `pyarrowspace::map_arrow_error` matches the error enum exhaustively: it
  needs one `InvalidAlpha => PyValueError` arm when moving off 0.30.x
  (nothing breaks while pinned; `InvalidLaplacian` is feature-gated and
  invisible to default builds).
- An `append(items, policy)` binding is planned for pyarrowspace; the gate
  metadata keys are documented in `arrowspace::append::GATE_KEYS`.

## [0.29.0] — added

### Added — Rayleigh filter-bank coordinates (#183)

The default-off `filter_banks` feature exposes
`ArrowSpaceBuilder::with_filter_bank(FilterBankConfig)`, which enables an
optional flat per-item band-energy buffer alongside the existing λτ scalar.
Without the feature, the public API and scalar λτ search behaviour are
unchanged.

The implementation keeps the crate's discrete-space invariant: it does not use
eigendecomposition. It partitions sparse Laplacian graph-vector Rayleigh energy
into uniform or custom normalised bands, and the band energies sum to the same
Rayleigh energy used by the λτ read-out.

New APIs:

- feature flag: `filter_banks`
- `FilterBankConfig::{new, uniform, custom}`
- `BandEdges::{Uniform, Custom}`
- `ArrowSpace::band_energies()` for the flat `N × M` buffer
- `ArrowSpace::band_energies_for_item(i)` for one row
- `ArrowSpace::filter_bank_bands()` for `M`
- `ArrowSpace::try_prepare_query_item_with_bands(...)` for query λτ plus
  query-side band energies

## [0.28.5] — fixed

### Fixed — Signals Laplacian: correct implementation (#156)

The `signals` structure of spectral builds (`with_spectral(true)`) is the
second-order graph Laplacian `signals = compute_graph_laplacian(gl.T)`: the
feature-space Laplacian is re-transposed into item-space and its graph
Laplacian is recomputed, so the columns of the feature Laplacian (its
"eigenvectors") become the items whose Laplacian is wired. The previous
implementation fed the un-transposed Laplacian rows, contradicting both the
documented semantics ("columns become nodes", v0.23.0) and the
`ArrowSpace::signals` field contract (`Laplacian(Transpose(FfxFn))`).

The query-side λ read-out now selects the same graph the index-side taumode
read-out uses: the signals graph when present, otherwise the item Laplacian.
Previously the query λ was always scored against `gl.matrix` while index λs
came from `signals` — the two λ distributions disagreed, out-of-range queries
normalised to exactly 0 and search aborted with `DegenerateLambda`, which made
spectral builds unusable for search.

Behavioral notes:

- Non-spectral builds are unchanged (signals empty → `gl.matrix` both sides).
- Spectral builds now need the second-order graph to be wired: the
  Laplacian-profile space often lives in a looser cosine regime than the
  centroid-profile space, so `lambda_eps` values below ~1.0 can starve the
  second-order graph to zero edges (and every λ to 0) — the same
  post-#167 collapse documented for the bootstrap graph.
- Search/regression tests that require a usable spectral λ distribution moved
  to `eps=1.0`; at `eps=0.3` the gaussian fixture's second-order graph had
  zero edges and the spectral feature was inert.
- Persistence still does not restore `signals` on reload (a pre-existing gap
  tracked separately); reloaded spectral indexes fall back to the item
  Laplacian on both query sides.

### Added — regression tests

`test_signals_laplacian_is_computed_on_retransposed_gl_156` pins the
orientation contract on a hand-built non-symmetric Laplacian (pipeline
Laplacians are symmetric and would mask the row/column choice), and
`test_spectral_signals_second_order_pipeline_properties_156` pins the
end-to-end contract: F×F symmetric second-order graph, distinct from the
first-order Laplacian, deterministic across seeded builds, λτ read-out and
self-retrieval search usable.

### Removed — duplicate storage test files (#169)

`src/storage/test_storage.rs` and `src/storage/test_load_from_storage.rs`
were dead leftovers of the storage-tests module reorg: the wired copies live
under `src/storage/tests/` (declared by `src/storage/tests/mod.rs`), and the
orphan copies were never compiled — their `crate::taumode` / unqualified
`sorted_index::` imports no longer exist, so they could not compile if they
were. The older diverged `src/tests/test_load_from_storage.rs` (371-line
pre-reorg version, also never declared) is removed with them. Both
`test_storage.rs` copies already carried the #168 `axis=0` fix; the wired one
keeps it.

## [0.28.2] — fixed

### Fixed — `search_lambda_aware_hybrid` mixed score scales (#187)

The hybrid pass unioned three candidate sets into one ranking — the λ-aware
top-k heap, the high-cosine near-duplicate set (cosine > 0.9999), and the
best-cosine item — but the union inserted candidates with
`HashMap::entry(..).or_insert(..)` in a fixed order: high-cosine items first
with their **raw cosine**, then λ top-k and semantic best filling only the
gaps. An item present in more than one set kept whichever score its first
set had written, so the returned `Vec<(usize, f64)>` mixed two score scales
(raw cosine and `alpha·cos + (1−alpha)·sim_λ`) and was sorted and truncated
on that mixture. Cosine-scored items (≈ 1.0) could outrank or displace
blended items regardless of `alpha` and λ distance, contradicting the
documented contract on `ArrowItem::lambda_similarity` ("same unsigned blend
used by `search_lambda_aware_hybrid`").

**Cosine-based sets now decide membership only.** Every candidate carries its
blended λ-aware score from the single fold computation (`high_sem` records
the blend alongside cosine membership; the semantic best tracks cosine for
selection and the blend for reporting), and the union always reports the
blend — the same unsigned score as `lambda_similarity` and
`try_search_lambda_aware`. Ranking, truncation and cross-entry-point
comparability all operate on one scale.

Union bookkeeping moved from `HashSet`/`HashMap` to a flat
sort-by-index + dedup pass (all sources record the same per-index blend, so
the survivor is exact), per the sparse-first/flat-first invariant. Two
determinism repairs ride along:

- the semantic-best merge breaks cosine ties by lower index instead of
  reduce-combine order;
- the λ top-k heap uses the same tie policy, so equal-score candidates are
  retained by lower index instead of worker merge order;
- the final sort uses `total_cmp` with an explicit index tie-break
  (score desc, index asc), replacing `partial_cmp(..).unwrap()` — no NaN
  panic, no unstable ordering on equal scores.

The 0.9999 cosine cut-off is the named constant `SEMANTIC_THRESHOLD`
(core.rs). It stays a constant rather than a parameter: the hybrid signature
is called directly by the pyarrowspace bindings (`search_hybrid`) and must
not change shape.

### Changed — score semantics for bindings callers

`search_lambda_aware_hybrid` keeps its exact signature
(`query, k, alpha) -> Vec<(usize, f64)>`, called as `search_hybrid` in
pyarrowspace), but **the score values can change for any item that also
appeared in the high-cosine or semantic-best sets**: those now return the
blended score instead of the raw cosine. Callers comparing hybrid scores
across versions, or pinning them by equality, should re-baseline after
upgrading.

### Added — regression tests

`test_hybrid_reports_blended_scores_for_overlapping_candidates` builds an
exact-duplicate fixture with a λ-offset query, so the overlapping candidates'
blended score sits strictly below their cosine of 1.0: it fails on pre-#187
code, where the raw cosine leaked through. It also asserts every reported
score equals `ArrowItem::lambda_similarity`.

`test_hybrid_matches_lambda_aware_scores_and_is_deterministic` asserts hybrid
scores are identical to `try_search_lambda_aware` for every shared item,
output is ordered by (score desc, index asc), and repeated calls return
identical vectors.

### Fixed — hidden Laplacian sparsification cliff (#186)

`_build_adjacency` no longer applies the implicit "average degree > 10"
inline sparsification pass. That branch halved each row's candidate list after
the kNN/eps filter, so in the common eps-saturated regime `topk = 9 -> 10`
silently changed behaviour from "keep all `topk + 1` candidates" to "keep
roughly half", often reducing the total edge count and changing the topology
of L = D − A. Because the switch was not part of `GraphParams`, persisted
configuration did not record the effective graph-building rule.

The graph-shaping controls are now only the explicit parameters already in
`GraphParams` (`eps`, `topk`, `sigma`, `p`, normalisation). This is a
value-level change for builds that previously crossed the hidden threshold
(usually `topk >= 10` with non-binding `eps`): they will now have the full
kNN/eps candidate set, more edges, and different λ values. Builds below the
old threshold are unchanged except for log text.

`laplacian_edges_match_oracle_when_topk_crosses_old_sparsify_threshold` adds
oracle coverage at the old cliff and asserts that increasing `topk` from 9 to
10 does not remove edges.


## [0.28.1] — fixed

### Fixed — Eigen λ bit-reproducibility under pool load (#170)

`TauMode::compute_rayleigh_quotient_from_matrix` reduced the Rayleigh
numerator with `par_bridge().sum()`: `par_bridge` batches its source by
dynamic work-stealing, so the f64 addends grouped in a schedule-dependent
order — and f64 addition is not associative. When the global rayon pool was
busy, two builds of identical input with identical configuration (same seed,
`deterministic_clustering = true`) could return λ vectors differing by up to
~1 ULP, breaking downstream consumers that pin stored λ by exact equality.

The reduction is now deterministic by construction:

- per-row partial terms are computed in parallel (each row's inner sum is a
  sequential pass over its nonzeros in index order), collected into an
  index-addressed buffer;
- the numerator is a sequential fixed-order pass over the per-row terms;
- the denominator (xᵀx) is a sequential fixed-order pass — the previous
  parallel indexed reduce split by pool thread count, which made bits vary
  across machine configurations.

No summation grouping depends on thread scheduling any more: identical
inputs produce bit-identical λ on any machine, any pool size, any load.
This is a value-level change in the last bits only (the summation order
changed); graph structure, clustering and λ semantics are untouched.

The reproducibility contract is now documented on `with_seed` and
`build_for_persistence`: seeded builds of identical input return
byte-identical λ vectors, by construction rather than by tolerance.

### Added — regression tests

`test_rayleigh_quotient_bit_reproducible_under_pool_saturation` and
`test_eigen_build_lambda_bit_reproducible_under_pool_saturation`
(src/tests/test_lambda_determinism.rs) saturate the global rayon pool with
CPU-bound work while measuring, and assert bit-identical Rayleigh quotients
and byte-identical λ vectors across repeated builds. The unit test fails
reliably on pre-#170 code (last-bit drift on the first loaded call).

## [0.28.0] — breaking

This release fixes the `DenseMatrix` flat-buffer layout defect (#167):
every call site that assembled a matrix from a **row-major** buffer passed
`axis=1` to `DenseMatrix::from_iterator`, which smartcore maps to
`column_major = true` — adopting the buffer as-is. Every `get((r, c))` then
reads a transposed mixture of the intended rows. The matrices were
self-consistent (all consumers read through the same scrambled layout), so
nothing crashed — but the values were not the quantities the code claims to
assemble, and downstream spectral content was calibrated against the
scramble.

**No signatures change and no API is removed.** The break is value-level:
graph content and every stored λ derived from it change for EigenMaps and
EnergyMaps builds. Pin 0.28.0 and expect re-tuned indexes; persisted
indexes built with ≤ 0.27.4 embed the old graph content (rebuild, or treat
loaded λs as legacy — see "Note for the Python bindings").

### Fixed — `DenseMatrix` flat-buffer layout (#167)

`axis=1 → axis=0` at every row-major call site:

- `run_incremental_clustering_with_sampling` (clustering/mod.rs) — the
  `clustered_dm` / `GraphLaplacian::init_data` centroid matrix. `init_data`
  columns are now the true cluster means (probe evidence in #167: pre-fix
  columns had norms 0.53–1.36 and cos ≈ 0 against means of norm 1.000).
- `sparse_to_dense` (graph.rs) — values-identical for the symmetric
  Laplacians it feeds, correctness-true for any input.
- `kmeans_lloyd` input assembly (clustering/mod.rs) — the clustering
  heuristic (`compute_optimal_k`) previously scored k candidates on
  scrambled data; `k_opt`/`radius` selections may differ.
- `project_matrix` (reduction.rs) — JL-projected centroid matrices.
- optical compression + `diffuse_and_split_subcentroids` (maps/energymaps.rs)
  — `sub_centroids` rows are now true subcentroid coordinates.
- `extract_columns` (analysis/subgraphs/sg_from_motives.rs) — subgraph
  Laplacian coordinates.

`try_prepare_query_item`'s energy branch no longer compares a raw F-dim
query against reduced-dim subcentroid rows through a silently truncating
`zip`: unprojected queries are projected exactly like the indexing path,
already-reduced queries are accepted as-is, and anything else returns
`DimensionMismatch` instead of mis-mapping (this latent defect is what
broke energy self-retrieval once subcentroid rows held true coordinates).

Parquet round-trip is unaffected: `save_dense_matrix` streams logical
columns, so the loaded buffer is genuinely column-major and `axis=1` is
correct there.

### Changed — builder defaults calibrated for true signal graphs

The pre-#167 defaults (`lambda_eps=1e-3, lambda_k=6, lambda_topk=3`) were
only survivable because scrambled `clustered_dm` buffers made adjacent
"feature signals" overlapping windows of one centroid (artificially
correlated at ~0 distance). On true signals they collapse the bootstrap
graph to zero edges and every λ to 0. New defaults:
`lambda_eps=0.5, lambda_k=12, lambda_topk=6` — inside the documented
0.5–4.0 eps regime and matching one-off `arrowspace_tuner` optima on
unit-norm corpora (eps ≈ 0.45–0.52, k ≈ 25–34 at 10³-scale).

### Test-contract changes (post-fix behaviour, by design)

- K-Means may converge to unbalanced local minima — explorative behaviour
  is by design; only empty clusters are gated now.
- EigenMaps and EnergyMaps motif tracks may return different results: the
  energy graph is the subcentroid Laplacian with λ-proximity item mapping,
  the eigen track detects on the centroid graph. Cross-track agreement is
  reported, never gated; each track is gated on its own contract
  (item-space validity, planted-structure recovery for the primary eigen
  track).
- `test_builder_unit_norm_diagonal_similarity` no longer asserts equal
  cluster counts for raw vs unit-norm inputs: the (squared-Euclidean)
  incremental clusterer is scale-sensitive, and the old equality was an
  artifact of the scrambled heuristic.
- A λ golden test pins min/max/mean on a fixed fixture so future graph or
  read-out changes are explicit.

### Note for the Python bindings

No signature or variant changes — `map_arrow_error` is untouched. pyarrowspace
pinned at `arrowspace = "0.27"` keeps compiling and keeps its current
(semantically scrambled-era) λ values; bump to 0.28 to pick up corrected
graph content, and expect stored-index rebuilds.

## [0.27.4]

This release closes the second half of the motif-namespace failure family:
`spot_motives_eigen` returned **feature-space** node ids of the F×F bootstrap
Laplacian while `GraphLaplacian::nnodes` advertised the item count (#165).
The eigen track now has the same item-space contract the energy track got in
0.27.3 (#161), and the historical feature-space behaviour keeps a properly
named, fallible entry point. **No signature changes or removals**; one
additive `ArrowSpaceError` variant — the Python bindings must add one
`map_arrow_error` arm when they bump to 0.27.4 (they currently pin 0.27.3
and are unaffected until then).

### Added — item-space motifs for the EigenMaps track (#165)

`Motives::try_spot_motives_eigen(&gl, &aspace, &cfg) ->
Result<Vec<Vec<usize>>, ArrowSpaceError>` mirrors
`try_spot_motives_energy` for EigenMaps builds:

1. Rebuilds the X×X Laplacian over cluster centroids from the index's own
   rows (`aspace.data`) and the pipeline's `cluster_assignments` — the same
   clustered structure the bootstrap graph was assembled from, no raw-data
   bypass of L (invariant #1).
2. Runs triangle-based motif detection on the centroid graph.
3. Expands each centroid set to **item indices** and deduplicates, like the
   energy path. Returned ids live in `0..aspace.nitems`; every motif is a
   union of whole clusters.

```rust
// before (0.27.3): feature ids, easy to misread as items (nnodes says 1000)
let motifs = gl.spot_motives_eigen(&cfg);          // ids in 0..F-1

// after: item-space motifs on the eigen track
let motifs = gl.try_spot_motives_eigen(&aspace, &cfg)?;   // ids in 0..nitems-1
```

Requirements are enforced (no silent degradation, per the #161 lesson):
the Laplacian must be an eigen build (`energy == false`), `n_clusters >= 2`,
`cluster_assignments` must cover **every** item with an in-range cluster id
(`Some(c)`, `c < n_clusters` — outliers or out-of-range ids are refused
rather than silently dropped from the projection), and every centroid must
be non-empty. Violations return the new
`ArrowSpaceError::EigenModeRequired { missing }`.

Also added: `Motives::try_spot_motives_featurespace(&gl, &cfg) -> Result<...>`
— detection over the Laplacian's own nodes (feature ids on pipeline builds)
under an explicit name, as a fallible call. Use it for feature-space /
dimension-ensemble analysis.

### Deprecated

- `Motives::spot_motives_eigen` — the name hid its node space: the ids are
  feature indices on pipeline builds while `nnodes` reports items (#165).
  It now delegates to `try_spot_motives_featurespace`. Callers keep
  compiling with a warning; the bindings are unaffected because they do not
  enable `deny(warnings)`.

### Fixed — feature-space motif detection is now deterministic

`spot_motives_eigen` / `try_spot_motives_featurespace` used an unstable
seed sort and walked the expansion frontier through `HashSet` iteration
order, so two calls on the same Laplacian could return different motif sets
when candidates tied on triangle gain (observed: 14 vs 22 motifs on one
fixture). Both now run the same deterministic detector as the item-space
tracks (sorted frontier, lowest-index tie-break, invariant #4). This is a
determinism bugfix, not a behaviour redefinition: on tie-free graphs the
output is unchanged, and 0.27.3's output was not reproducible to begin with.
The long-standing `test_motives_eigen_deterministic` guard is now robust
instead of passing by luck.

### Fixed — documented node spaces

- `GraphLaplacian::nnodes` is now documented as the **original item count,
  not the matrix's node space**: on pipeline EigenMaps builds `matrix` is
  the F×F feature bootstrap (`matrix.shape() == (F, F)`) while `nnodes`
  still reports `n_items` (#165).
- The `Motives` trait docs state the node space of every entry point
  (feature ids vs item ids).

### Note for the Python bindings

`map_arrow_error` in pyarrowspace matches `ArrowSpaceError` exhaustively;
when bumping to 0.27.4 it needs one arm:

```rust
ArrowSpaceError::EigenModeRequired { .. } => PyValueError::new_err(format!("{}", e)),
```

(and, optionally, a `spot_motives_eigen_items` method wrapping
`try_spot_motives_eigen`, mirroring the existing `spot_motives_energy`
wrapper).

## [0.27.0] — breaking

This release deprecates the panic-as-API query surface and replaces the last
stringly-typed seam in the build pipeline with a typed enum. **One signature
changes** — `build_for_persistence` — everything else is additive or
deprecation-only. The Python bindings ([pyarrowspace]) are **unaffected**:
they do not call `build_for_persistence` and already use the `try_*` query
path exclusively.

[pyarrowspace]: https://github.com/tuned-org-uk/pyarrowspace

### Breaking — `build_for_persistence` takes `PipelineKind` (#154)

`ArrowSpaceBuilder::build_for_persistence` no longer dispatches on magic
strings. A mis-typed pipeline name (`"engery"`) is now a **compile-time
error** instead of a runtime panic, and the energy parameters travel with the
variant instead of an `Option<EnergyParams>` that was only meaningful for one
of the two string values.

```rust
// before (0.26.14)
let (aspace, gl) = builder.build_for_persistence(data, "eigen", None);
let (aspace, gl) = builder.build_for_persistence(data, "energy", Some(params));

// after
use arrowspace::builder::PipelineKind;
let (aspace, gl) = builder.build_for_persistence(data, PipelineKind::Eigen);
let (aspace, gl) = builder.build_for_persistence(data, PipelineKind::Energy(params));
```

**Migration for stringly contexts** (CLI flags, config files, serde): parse
the string with `FromStr`. Accepted names are `eigen`, `energy`, and the
legacy alias `default` (previously dispatched to the energy arm):

```rust
let pipeline: PipelineKind = "energy".parse()?;   // → Energy(EnergyParams::default())
let pipeline: PipelineKind = "eigen".parse()?;    // → Eigen
"engery".parse::<PipelineKind>()                  // → Err(InvalidPipelineError)
```

The parse error type is `arrowspace::builder::InvalidPipelineError` (implements
`Display + std::error::Error`, and echoes the offending string plus the valid
names) — replacing the previous `panic!("Invalid pipeline value: …")`.

Behavioral mapping of the old strings:

| 0.26.14 call | 0.27.0 replacement |
|---|---|
| `build_for_persistence(data, "eigen", _)` | `build_for_persistence(data, PipelineKind::Eigen)` |
| `build_for_persistence(data, "energy", Some(p))` | `build_for_persistence(data, PipelineKind::Energy(p))` |
| `build_for_persistence(data, "energy", None)` | panicked before; now `PipelineKind::Energy(EnergyParams::default())` is available — pick params explicitly |
| `build_for_persistence(data, "default", Some(p))` | `build_for_persistence(data, PipelineKind::Energy(p))` |
| `build_for_persistence(data, <typo>, _)` | panicked before; now does not compile — parse errors surface as `InvalidPipelineError` |

### Deprecated — panicking query wrappers (#153)

`ArrowSpace::prepare_query_item` and `ArrowSpace::search_lambda_aware` are
now `#[deprecated]`. They remain fully functional (same signatures, same
panic behaviour, same `expect` sites) so existing callers keep compiling with
warnings. Deprecation, not removal, is the policy going forward.

Both panic on recoverable input conditions — non-finite query, dimension
mismatch, degenerate λ (~0) — which is exactly the failure class the `try_*`
twins (added in 0.26.7, #122) return as typed `ArrowSpaceError` values.

```rust
// before (panics on degenerate λ / wrong dims / NaN)
let lambda = aspace.prepare_query_item(&q, &gl);
let hits = aspace.search_lambda_aware(&item, k, alpha);

// after (typed, catchable across FFI)
let lambda = aspace.try_prepare_query_item(&q, &gl)?;          // f64
let hits  = aspace.try_search_lambda_aware(&item, k, alpha)?;  // Vec<(usize, f64)>
```

Not deprecated: `ArrowSpace::search_lambda_aware_hybrid` (no `try_*` twin
exists; downstream bindings call it directly).

Rustdoc reordering: the `try_*` variants are now the primary documented entry
points with the authoritative examples; the panicking wrappers carry a
deprecation notice pointing at their fallible twins.

### Added

- `builder::PipelineKind` enum (`Eigen`, `Energy(EnergyParams)`) with
  `FromStr` (`Err = InvalidPipelineError`) — #154.
- `builder::InvalidPipelineError` typed parse error — #154.
- `PartialEq` derive on `EnergyParams` (needed to compare parsed pipelines;
  harmless for all other uses).

### Deprecated

- `builder::Pipeline` enum — superseded by `PipelineKind`. Still parses
  `"eigen"` / `"energy"` / `"default"` for code that holds a `Pipeline`
  value, but new code should not reference it.
- `ArrowSpace::prepare_query_item` — use `try_prepare_query_item` — #153.
- `ArrowSpace::search_lambda_aware` — use `try_search_lambda_aware` — #153.

### Fixed

- Internal query-path callers (`search_linear_sorted`, `range_search`,
  `EigenMaps::search`, `search_energy`, energy build arms) migrated to the
  `try_*` twins, so the crate itself no longer routes through the deprecated
  surface.

### Deferred

- #155 (`try_build_energy` / `EnergyParams::validate` typed validation for
  the energy builder): postponed — energymaps is lower priority this cycle;
  `build_energy` keeps its current `assert!`-based validation.
