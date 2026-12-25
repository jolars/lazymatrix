# TODO

## Out-of-core storage

- [x] Measure cold-I/O throughput and peak memory with a filesystem array larger
  than the scan's memory budget. See the [Zarr scan
  measurements](benches/zarr_read_overlap.md).

## Buffered matrices

Keep the adapter and binary reader usable with Rust 1.84 and no optional
dependencies. Keep solver state, validation policies, and active-column caches
in Shrinkage.

### Implemented and measured

- [x] Generalize Shrinkage's `BufferedDesign` into `BufferedMatrix` over
  `ReadBlock`. Support owned and caller-provided buffers, fallible block scans,
  forward and transpose products, and forwarding of existing column statistics.
- [x] Add rectangular `MatrixTraversal` and streaming `ColumnStats` for readers
  that only implement `ReadBlock`. Preserve optimized fitting hooks where
  available. Measure passes and workspace for exact quantiles and verify
  normalized products against the dense oracle.
- [x] Add a standard-library `BinaryMatrix` reader for row-major and column-major
  files. Support `f32`, `f64`, byte offsets, and explicit endianness. Check
  offset arithmetic, truncated files, and partial reads.
- [x] Prototype `BufferedMatrix` in Shrinkage's experimental adapter. Compare
  file-backed and in-memory fits and verify the R build on Rust 1.84.
- [x] Preserve packed row-major and column-major order through block reads,
  traversal, fitting, and products. Support direct reads of complete columns
  from R matrices without a transpose buffer.
- [x] Expose optional `ReadBlock::block_access` hints for packed files and
  regular Zarr grids. Describe efficient scans and expensive selections.
  Verify chunk reads and the outer shard shape.
- [x] Benchmark full scans and single-column `ReadBlock` requests in
  Shrinkage's `benches/buffered_reads.rs`. Compare block shapes, storage
  orders, bytes read, and peak memory. Existing rectangular reads support
  both direct columns and gathering from full rows. Keep `RawColumns` free
  of I/O.
- [x] Widen `f32` storage to `f64` in the caller's block buffer with
  `WidenF32`. Test both byte orders, partial reads, and missing values.
- [x] Decode packed byte codes in place with `ByteLookupMatrix` and an
  explicit table of 256 double-precision values.
- [x] Decode packed integers exactly with `IntegerMatrix` and an optional
  missing-value sentinel.
- [x] Stream selected rows through fitting and products without materializing
  fold matrices. Preserve source coordinates and logical selection order.
- [x] Benchmark [read-only mapping against buffered reads](benches/binary_mmap.md)
  for full scans and repeated column access. Require an immutable file for
  the mapping lifetime and copy blocks into caller-provided storage.
- [x] Borrow compatible mapped columns through indexed row selections and
  apply fitted normalization to supplied raw columns. Keep ordinary file reads
  fallible and separate from borrowing.
- [x] Use positioned reads on Unix so concurrent readers can share a binary
  file without sharing a seek position.
- [x] Stream multiple right-hand sides in one forward scan with `MatMatInto`.
  Compute two transpose products in one scan, reusing supplied columns and
  reading only the gaps. Support disjoint column ranges so callers can
  schedule independent scans with private buffers. See the [buffered product
  tests](tests/buffered.rs) and [binary reader tests](tests/binary.rs).

### Release

- [ ] Review the buffered API and verify the packaged crate with Shrinkage
  on Rust 1.84 without optional storage dependencies. Check the optional
  `mmap` feature separately.
- [ ] Publish the LazyMatrix release containing the buffered APIs before
  Shrinkage switches from its local Cargo override to the registry.

### Future storage backends

- [ ] Evaluate an optional dense HDF5 reader and fallible sparse column and row
  reads for CSC and CSR datasets in HDF5 and Zarr. Preserve sparsity and
  coalesce duplicates before normalization.

## Normalization methods

Use [scikit-learn's preprocessing
methods](https://scikit-learn.org/stable/modules/preprocessing.html) as a
coverage reference. Evaluate additions against the library's scope rather than
assuming full API or numerical parity.

- [x] Preserve exact centers and zero standard deviations for finite constant
  columns.
  - Cover dense, CSC, CSR, indexed, and chunked inputs, including implicit zeros
    and coalesced duplicates. Preserve undefined standard deviations when the
    degrees of freedom exhaust the samples.
  - Share constant detection with the fitting reductions so consumers can drop
    separate minimum and range scans.

- [x] Give the Rust column-normalization types explicit axis names.
  - Use `ColumnNormalization`, `ColumnNormalizationParams`, and
    `ColumnNormalizationStats` before introducing row normalization.

- [x] Add median centering and configurable quantile-range scaling.
  - Use exact linear quantiles, with the interquartile range as the default.
    Reuse `ColumnNormalizationParams` and preserve sparse duplicates and
    implicit zeros.
  - Dense and CSC fitting reuse one working column; CSR and Zarr use O(ncols)
    selection state and exact repeated scans without storage conversion.
    Document scan costs, workspace, and numerical differences from scikit-learn.

- [x] Add optional standard-normal calibration (`unit_variance`) for
  quantile-range scaling, as provided by `RobustScaler`.

- [ ] Consider explicitly approximate quantiles if storage-backed consumers need
  fewer fitting scans. Keep exact quantiles as the default.

- [x] Extend min-max scaling beyond the default `[0, 1]` range.

- [ ] Evaluate a separate entrywise clipping adapter for min-max and
  max-absolute scaling. Products must clamp logical entries before
  accumulation, including the transformed implicit zeros in sparse storage.

- [ ] Evaluate weighted and incremental fitting of normalization parameters.
  - Cover weighted means and population standard deviations, as supported by
    `StandardScaler.fit(sample_weight=...)`. Weighted products and Gram matrices
    do not provide weighted fitting.
  - Consider mergeable statistics for `partial_fit` equivalents of
    `StandardScaler`, `MinMaxScaler`, and `MaxAbsScaler`. Streaming a fixed Zarr
    array is distinct from updating fitted parameters as new batches arrive.

- [x] Expose the existing Rust normalization choices in Python.
  - Include minimum and median centering and range, quantile-range,
    maximum-absolute, L1, and L2 scaling.

- [ ] Document intentional numerical differences from scikit-learn.
  - Compare IEEE NaN propagation with skipping missing values during fitting,
    and exact-zero scale replacement with near-constant feature handling.
  - Evaluate any compatibility options explicitly against the current numerical
    invariants before changing behavior.

- [ ] Assess broader transforms before extending the column-normalization scope.
  - `QuantileTransformer` maps features to uniform or normal distributions.
  - `PowerTransformer` supports Box-Cox and Yeo-Johnson transformations, with
    optional standardization afterward.
  - `KernelCenterer` requires kernel double centering, including fitted
    statistics for transforming test-versus-training kernel matrices.
  - PCA whitening mixes features rather than only scaling columns.
  - Evaluate separate operators, adapters, or downstream implementations for
    these methods. Specify sparse-storage and bounded-workspace contracts rather
    than representing them only through column centers and scales.

## Lazy design matrices

- [ ] Prototype a programmatic API for numeric column selection and
  interactions.
  - Borrow source columns and store term descriptions, including an optional
    intercept. For numeric inputs, `~ x1 + x2 + x2:x3` represents the columns
    `[1, x1, x2, x2 * x3]` without allocating the interaction column.
  - Implement `MatrixShape`, `MatrixErrorType`, forward and transpose products,
    and their reusable-output counterparts. Evaluate interactions directly into
    outputs or accumulators.
  - Start with borrowed dense columns. Efficient interactions require aligned
    access to source values; operator products alone are insufficient.
  - Expose logical column operations for dots, norms, weighted products, and
    scaled additions so coordinate-wise consumers can use the same terms.
  - Test products and column operations against a materialized dense oracle,
    including the adjoint identity, empty inputs, and nonfinite values.

- [ ] Compose lazy design terms with column normalization.
  - Implement `ColumnStats` and its combined `normalization_stats` hook by
    scanning source values without materializing expanded columns.
  - Normalize the expanded terms by default. Centering an interaction is
    different from multiplying centered predictors; document and test that
    distinction.
  - Define how to preserve an intercept with effective center zero and scale one
    when normalizing the remaining columns.

- [ ] Evaluate sparse and chunked interaction strategies with concrete
  consumers.
  - Preserve `SparseColumns` as a borrowed-slice capability; computed sparse
    interactions must not claim to expose stored product values as slices.
  - Preserve IEEE nonfinite behavior when exploiting structural zeros.
  - For storage-backed inputs, evaluate terms from aligned chunks and share
    reads across terms while retaining fallible operations.
  - Document scan costs and working memory. Benchmark repeated evaluation
    against materialization before adding optional caching.

- [ ] Add an optional formula frontend after the numeric representation settles.
  - Translate formula syntax into the programmatic representation. In R-style
    syntax, `a:b` denotes an interaction and `a*b` expands to `a + b + a:b`.
  - Keep parsing and data-schema concerns separate from the dependency-light
    numerical core; evaluate a separate crate or optional feature.
  - Define categorical levels, contrasts, term and column ordering, and
    missing-value handling. Preserve the training schema for prediction,
    including an explicit policy for unseen levels.
  - Keep response handling and model fitting in consuming crates.

## Submatrices

- [x] Add borrowed contiguous submatrices after row and column views.
  - `lazy.submatrix(rows, cols)` restricts the already normalized matrix and
    borrows the logical parent operator without refitting. `Submatrix<'a, O>`
    exposes its parent with `as_inner()` and its source ranges with
    `row_range()` and `column_range()`.
  - Nested selections use local coordinates and flatten to the original parent.
    A block is a rectangular submatrix, not a separate logical abstraction.
  - Support allocating, reusable, and fused forward and transpose products,
    filtered columns and sparse rows, and explicit dense conversion across all
    in-memory backend versions.
  - Filter and rebase sparse indices through view adapters; preserve the full
    CSC/CSR slice-borrowing capabilities without pretending restricted indices
    remain contiguous borrowed slices.
  - Raw selection followed by normalization remains a distinct operation with
    different statistical semantics.
- [x] Generalize submatrix vector products to row normalization and supported
  chains through `RectangularProducts`.
  - Preserve the parent's fitted transformation and original coordinates,
    including row stages fitted using columns outside the selection. Retain
    column-only weighted operations, eager conversion, and borrowing.
- [x] Extend submatrices to bounded Zarr reads and weighted operations.
  - Zarr selections stream forward and transpose products, eager conversion, and
    weighted column sums through intersecting chunks without refitting. Empty
    ranges and zero-alpha products skip storage reads.
  - Weighted Gram products normalize entries in bounded panels across all
    backend releases, combining sparse duplicates before multiplication. Weights
    use local row indices; signed and nonfinite values retain IEEE behavior.
  - Shared oracle tests and injected storage failures cover selection semantics
    and errors. [Measurements](benches/submatrix/README.md) document bounded
    workspace and the cost of repeated scans and chunk decoding.
- [x] Add borrowed indexed logical columns for Shrinkage screening.
  - `LazyMatrix::select_columns` borrows indices in caller order, including
    repetitions. It maps compact product coordinates to the fitted parent.
  - Centered CSC forward products apply one shared offset across the selection.
    [Measurements](benches/column_selection/README.md) cover kernel costs,
    workspace, and complete Shrinkage screening fits.
- [x] Add weighted Gram products and weighted sums for indexed logical columns.
  - `ColumnSelection` reuses the parent's fitted normalization and preserves
    order, repetitions, and transformed implicit zeros. It supports signed
    weights, caller-owned scratch, weighted Gram diagonals, and intercept cross
    terms through `WithIntercept`.
  - The [assembly
    benchmark](benches/column_selection/README.md#indexed-weighted-gram)
    compares bounded panels with packing. The [SLOPE
    example](examples/slope_primitives.rs) supplies signed groups and checks a
    reduced semismooth Newton solve.
- [x] Add borrowed indexed rows for column-normalized matrices.
  - `LazyMatrix::select_rows` borrows strictly increasing, unique row indices
    and the parent's fitted column parameters. It uses the same dense, CSC, and
    CSR traversal as raw indexed rows.
- [ ] Evaluate indexed logical rows for row normalization and ordered chains.
- [x] Add raw indexed-row selection for fitting normalization on a subset.
  - `IndexedRows::new(source, indices)` selects raw rows before fitting, without
    copying dense, CSC, or CSR designs. It supports every in-memory backend
    release and accepts owned storage, references, and backend views. Existing
    `Submatrix` views continue to restrict an already normalized matrix.
  - Provides `MatrixShape`, `MatrixErrorType`, `ColumnStats`, its combined
    `normalization_stats` hook, and native allocating, reusable, and fused
    forward and transpose products. `RawColumns` requires natural parent column
    borrowing; sparse rows retain their original slices. Statistics and products
    combine duplicate cells and preserve implicit zeros.
  - Indices must be strictly increasing, unique, and in bounds. Empty selections
    are valid. The view borrows indices and exposes local-to-source mapping.
    [Measurements](benches/indexed_rows/README.md) document ownership,
    allocation, scan costs, and the tradeoff between borrowed traversal and
    explicit copies.
  - Shared tests compare all normalization choices and products with explicit
    raw subsets, including sparse inputs, empty selections, local indices,
    unselected outliers, and held-out parameter reuse without refitting.
    Borrowed sparse views also cover duplicates, stored zeros, offsets, and
    spare capacity. Folds, scoring, path workspaces, and model selection remain
    in Shrinkage.
- [ ] Expose submatrix selection in Python after defining indexing and
  ownership.

## Parallel execution

- [x] Parallelize weighted column sums and squared norms on dense and CSC
  designs, including indexed column selections. Share weight metadata and
  any range sums across workers so centered sparse columns can account for
  implicit zeros. Measure complete IRLS fits as well as the reductions. See
  the [weighted-column benchmarks](benches/weighted_columns/README.md).

- [x] Extend parallel products to borrowed views. Start with `ColumnSelection`
  transpose for screening, then cover independent output ranges in
  `IndexedRows` and `Submatrix`. Base dispatch on the selected work and
  preserve index order, repetitions, fitted parameters, and the bounds of
  the underlying reads. Benchmark both small and large working sets. See the
  [borrowed-view benchmarks](benches/parallel_vectors.md#borrowed-views).

- [x] Extend dense vector parallelism to remaining directions and layouts.
  Benchmark column-major faer and nalgebra forward products, centered
  ndarray transpose, and strided operands. Compare packing and direct
  traversal before introducing extra scratch for strided inputs or outputs.
  See the [dense layout
  benchmarks](benches/parallel_vectors.md#dense-layouts-and-strided-operands).

- [x] Evaluate parallel sparse products in the directions that scatter into
  shared outputs, specifically CSC forward and CSR transpose. Compare
  bounded partial outputs and reductions with serial traversal on uniform
  and skewed inputs. Preserve storage orientation and account for scratch as
  the output length and worker count grow. See the [sparse scatter
  benchmarks](benches/parallel_vectors.md#sparse-scatter-products).

- [x] Benchmark parallel batches beyond the centered dense kernels. Compare
  outer tiling with native threading for uncentered dense batches. For
  sparse batches, compare independent response panels with partitioning
  along the storage axis so large batches can share reads of sparse entries.
  See the [batched product
  benchmarks](benches/parallel_batched_products.md).

- [x] Extend weighted Gram parallelism where consumers spend time in indexed or
  rectangular assembly. Evaluate the serial panel kernels used by
  `ColumnSelection` and `Submatrix`, and assess missing native Gram coverage
  for dense nalgebra and for CSR in faer and nalgebra. Preserve direct
  centering before accumulation and bound tile workspace. See the [parallel
  Gram
  benchmarks](benches/weighted_gram.md#parallel-indexed-rectangular-and-native-gram-products).

- [x] Extend parallel normalization fitting to dense and CSR row ranges. Allow
  exact median and quantile-range fitting on independent dense and CSC
  columns with a cap on scratch buffers. Balance CSC fitting ranges by
  stored entries, and measure direct column statistics and fitted-center
  override paths that bypass the combined fitting hook. See the [parallel
  fitting benchmarks](benches/parallel_fitting.md).

- [x] Assess parallel column statistics on CSR and indexed rows. Compare row
  partitions with mergeable summaries while respecting the CSR O(ncols)
  workspace contract. Preserve coalesced duplicates, implicit zeros, and
  stable centered statistics. Measure exact streaming quantiles separately
  because they revisit the selected storage. See the [CSR and indexed-row
  column statistics benchmarks](benches/parallel_column_stats.md).

- [x] Carry execution policy through row normalization and ordered chains. Look
  for independent work within a stage during fitting and in vector, batched,
  and weighted products. Preserve the order of fitted stages and apply the
  saved parameters in source coordinates for views. See the [row and chain
  benchmarks](benches/parallel_pipelines.md).

- [x] Evaluate parallel eager conversion on large in-memory inputs. Split
  writable dense storage into disjoint regions for in-place normalization,
  and benchmark bounded panels for generic output destinations. Include
  sparse-to-dense conversion and the bandwidth cost of writing the result.
  See the [eager conversion benchmarks](benches/parallel_eager.md).

- [x] Evaluate overlapping computation with serial Zarr reads after the
  [out-of-core measurements](#out-of-core-storage). Bound decoded data and
  codec scratch by chunk or outer-shard size. Preserve selected reads, fill
  values, edge handling, and backend error behavior. See the [overlap
  benchmarks](benches/zarr_read_overlap.md).

- [ ] Route Python's matrix-matrix products through Rust's batched kernels. The
  extension currently copies each right-hand-side column and runs a separate
  vector product. Compare forward and transpose batches at several response
  counts for ndarray and SciPy sparse inputs, including copying and
  concurrent calls. Evaluate enabling `parallel` in the extension and give
  callers a way to control native workers alongside BLAS and other Python
  thread pools.

- [x] Tune dispatch with kernel and downstream measurements. Compare small and
  large workloads, storage layouts, sparsity, nested callers, and BLAS
  configurations. Revisit tile scheduling for centered batches and weighted
  Gram, and verify that `Execution::serial()` survives composed operators.
  See the [two-host dispatch audit](benches/parallel_dispatch.md).

## SIMD acceleration

Keep CPU detection and kernel selection private in
[`dense_kernels`](src/dense_kernels.rs). Honor `Execution::with_simd`
independently of thread scheduling. Compare specialized kernels with the existing
portable reductions and native backend implementations. Measure generic and
native compiler targets, short inputs, cache-resident and streaming working
sets, and both scalar types. Check complete Shrinkage fits and the
normalization, norm, and product workloads used by clustlasso-cd.

### Runtime dispatch roadmap

- [x] Expose `Simd::Auto` and `Simd::Portable` through
  [`Execution`](src/execution.rs). Preserve restrictions across composed
  operators, borrowed logical columns, and Rayon workers.
- [ ] Consolidate private kernel selection. Share CPU capability checks and
  scalar-width cutoffs while keeping layout and size decisions specific to
  each operation.
- [x] Reduce [SIMD policy overhead on short borrowed column dots](benches/column_reductions/README.md#borrowed-column-dispatch).
- [x] Compare cached flags, function pointers, and dispatch once per column
  sweep against current kernels and complete Shrinkage paths. See the
  [dispatch comparison](benches/column_reductions/dispatch/README.md).
- [x] Benchmark moving dispatch outside batched product and weighted Gram
  panel loops. Keep per-tile and per-panel checks given the small measured
  differences. See the [matrix product comparison](benches/batched_products/dispatch/README.md).
- [x] Compare runtime AVX2 with generic builds across both scalar types,
  layouts, and 17 matrix shapes. See the [normalization sweep](benches/dense_normalization.md#runtime-avx2-across-shapes-and-layouts).
- [x] Add [selective AVX2 dispatch](benches/dense_normalization.md#conversion-lane-cutoffs)
  for eager and in-place row and chain conversion. Keep short slices and
  standalone column conversion on the portable path.
- [x] Compare [conversion on Ryzen and Xeon](benches/dense_normalization.md#double-precision-conversion-and-scalar-tails).
  Keep the 64-element `f32` cutoff. Both CPUs benefited.
- [ ] Repeat the `f64` sweep on a consumer Intel CPU. Test a two-element
  vector tail before changing the 32-element cutoff or adding CPU-specific
  dispatch. Check eager scaling separately at lengths 34 and 38.
- [x] Isolate the constant-column slowdown and benchmark [selective AVX2
  fitting](benches/dense_normalization.md#selective-avx2-fitting). Dispatch
  row-major means, standard deviations, and raw and centered L1 and L2 norms,
  plus column-major row fits. Keep extrema portable.
- [x] Compare [`Auto` and `Portable` in Shrinkage and clustlasso-cd](benches/consumer_simd/README.md)
  with one and four workers. Check complete Gaussian lasso fits, paths and
  cross-validation, plus dense and CSC normalization, norms and products.
  The [fold layout experiment](benches/consumer_simd/README.md#shrinkage-fold-layout)
  identifies a separate optimization for Shrinkage's ndarray adapter.
- [ ] If solver benchmarks show conflicting preferences for reductions and
  updates, evaluate separate policies for those operations. Keep instruction
  set selection private.
- [ ] If distributed Python or R packages need performance diagnostics,
  evaluate a read-only report of compiled and runtime CPU capabilities.
  Distinguish available features from the kernel selected for a given input.

### Kernel work

- [x] Add private CPU feature detection and portable fallback selection.
  Accelerate contiguous `f64` raw dots with AVX2 and FMA, and zero-offset
  checked updates with AVX2. See the [BRCA1 path and update
  benchmarks](benches/column_reductions/README.md#brca1-path-and-checked-updates).

- [x] Extend the dense kernels to centered, weighted, and centered weighted
  dots. Preserve the portable accumulation and multiplication order. See the
  [centered and weighted dot
  benchmarks](benches/column_reductions/README.md#centered-and-weighted-avx2-dots).

- [x] Accelerate contiguous centered scaled additions and remaining affine
  updates, including checked updates with nonzero offsets. Preserve the
  update order, direct subtraction of centers, exceptional multiplier
  fallback, and complete destination updates on a failed finiteness check.
  See the [dense update and solver
  benchmarks](benches/column_reductions/README.md#centered-updates-and-weighted-column-statistics).

- [x] Specialize weighted squared norms, scaled weighted column sums, and the
  fused sum and squared-norm reduction used by IRLS. Preserve per-entry
  normalization, weighted term order, and the existing reduction orders.
  Share the dense kernels across serial, parallel, and selected-column
  paths. See the [weighted summary and IRLS
  benchmarks](benches/column_reductions/README.md#centered-updates-and-weighted-column-statistics).

- [x] Evaluate SIMD for contiguous raw and centered sums, centered sums of
  squares, and the vector dots and norms that still use portable reductions.
  Add arithmetic-preserving AVX2 vector reductions and centered column sums
  and squared norms. Use memory-order reductions for reversed unit-stride
  views where valid. Raw column sums and long vector dots use the portable
  reductions based on the streaming measurements. Preserve native scaled
  norms. See the [vector and single-column
  benchmarks](benches/column_reductions/README.md#vector-and-single-column-simd-reductions).

- [x] Tune dense-kernel dispatch and extend measured specializations to `f32`.
  Select operation-specific cutoffs, reuse the ordered dot for `f32`, and
  use a 32-entry block to vectorize the paired weighted summary while
  preserving the reduction order. Enable scaled weighted sums on shorter
  inputs and retain portable long-vector paths and generic scalars. See the
  [dispatch tuning and single-precision
  benchmarks](benches/column_reductions/README.md#dispatch-tuning-and-single-precision-kernels).
  The remaining tradeoff for unchecked `f64` updates is working-set
  dependent: the same column lengths benefit from AVX2 in cache and favor
  portable loops on wide streaming designs. Revisit this with a consumer
  that can expose its working set. Short `f32` raw weighted dots incur
  sub-nanosecond overhead.

- [x] Evaluate AArch64 NEON implementations of the profitable dense kernels. The
  [ARM64 benchmarks](benches/column_reductions/README.md#arm64-benchmarks)
  compare generic and native compilation targets, the blocked paired
  summary, the ordered weighted sum, and the fused raw dot. The specialized
  and portable paths pass the ARM64 correctness suite. Retain the existing
  compiler-vectorized generic kernels based on the measurements.

- [x] Assess wider instruction sets on suitable hardware. The [AVX-512
  comparison](benches/column_reductions/README.md#avx-512-target-comparison)
  shows gains for centered `f64` reductions and checked updates alongside
  regressions in some `f32` reductions. Revisit selective AVX-512 dispatch
  when the minimum supported Rust version permits it and consumer
  measurements justify the additional variants.

- [x] Accelerate centered dense vector and batched products using ordered
  contiguous scaled reductions, AVX2 output panels, packed RHS coefficients,
  and fixed response-width accumulators. Preserve entry-wise normalization,
  alpha and beta handling, reduction order, and bounded panels. See the
  [SIMD centered product
  benchmarks](benches/dense_products/README.md#simd-centered-products) for
  comparisons against native GEMV and GEMM on each layout.

- [x] Vectorize the shared weighted Gram panels used by indexed and rectangular
  products. Group four rows to reuse the accumulators, and dispatch to AVX2
  for sufficiently wide panels. Preserve signed weights, direct centering,
  and accumulation order. See [weighted Gram panel
  SIMD](benches/weighted_gram.md#weighted-gram-panel-simd) for portable,
  native, and backend GEMM comparisons.

- [ ] Profile normalization fitting and eager conversion for remaining SIMD
  opportunities. Preserve exact finite constants, scale and nonfinite
  semantics, stage order, and bounded workspace.
  - [x] Profile dense ndarray fitting and eager conversion in both layouts.
    Vectorize row-major column means and centered sums of squares, and
    traverse large row-major rectangles by row. See the [dense normalization
    profiles](benches/dense_normalization.md).
  - [x] Optimize row-statistics fitting on column-major dense storage with
    bounded row panels, ordered means and centered sums of squares, and exact
    finite constant detection. See [row fitting in column-major
    storage](benches/dense_normalization.md#row-fitting-in-column-major-storage).
  - [x] Optimize mean and standard deviation fitting on the logical intermediate
    of mixed row and column normalization chains. Reuse bounded traversal
    buffers and preserve the fitted stage order. See [mixed-chain column
    fitting](benches/dense_normalization.md#mixed-chain-column-fitting).
  - [x] Measure column reductions and constant detection in both ndarray
    layouts. Vectorize row-major L1 and L2 norms, minima, ranges, and
    maximum absolute values. See [dense column reductions](benches/dense_normalization.md#dense-column-reductions).
  - [x] Profile contiguous eager and in-place normalization passes. Vectorize
    row and ordered-chain stages on contiguous ndarray storage. See
    [eager conversion measurements](benches/dense_normalization.md#contiguous-eager-conversion).
  - [x] Benchmark faer and nalgebra fitting and conversion. Share the
    leading row fitter and contiguous conversion kernels across dense
    backends. See [dense backend measurements](benches/dense_normalization.md#faer-and-nalgebra).
  - [ ] Profile computation on decoded Zarr chunks relative to decoding and
    storage reads. Reuse profitable kernels over valid chunk entries where
    computation accounts for a significant part of scan time.

- [ ] Evaluate indirect access after contiguous kernels. Compare scalar
  traversal, SIMD gathers, contiguous index runs, and bounded packing for
  strided dense views, indexed rows, and sparse products. Include different
  strides, sparsities, and index distributions. Preserve storage
  orientation, duplicate coalescing where required, implicit zeros, and
  sparse update order.

## Surface ownership decisions

- [ ] Revisit whole-operator logical reductions only with a concrete consumer.
  - Column sums and squared norms are already available through `LogicalColumn`;
    do not duplicate them as matrix-wide allocation-returning methods merely for
    symmetry.
  - [x] Benchmark a fused bilinear form `u^T A v` against both orders of the
    existing product and dot with reusable buffers. The matched benchmarks
    separate the effect of removing the intermediate from the gains from
    choosing a product order or partitioning work. Keep using composed
    products until a consumer benefits from the sparse cases or needs the
    smaller workspace. See the [bilinear form
    benchmarks](benches/bilinear_forms/README.md).
  - Evaluate a scalar weighted projection norm `sum_i w_i (A v)_i^2` for
    consumers that need only directional curvature. Compare a fused row
    reduction with a reusable forward product and weighted dot. Start with
    row-major dense and CSR storage. For column-major and chunked inputs, finish
    each row panel's projection across all columns before squaring it.

- [ ] Prototype a blocked weighted normal-operator product `A^T W A v` for
  workloads that need the full output vector. Compute the projection and
  transpose contribution while the same row panel is in cache. Preserve
  fitted normalization and account for sparse implicit zeros. For parallel
  execution, cap the memory used by private coefficient outputs and their
  merge. For Zarr, start with chunks spanning the full column axis, where
  both products can share one decode. Measure reads and peak memory before
  extending to column-tiled layouts. Compare against composed products with
  reusable buffers in the [weighted ADMM
  example](examples/weighted_admm.rs).

- [ ] Keep general vector algebra outside the normalization trait surface.
  - Hadamard products, arbitrary maps and reductions, vector construction, and
    proximal operations belong to backends or solver-facing crates.
  - Promote a vector primitive here only when it is required to implement a
    matrix capability across multiple backends.
