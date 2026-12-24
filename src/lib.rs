//! Lazy normalized design matrices.
//!
//! A [`LazyMatrix`] wraps a matrix `X` with fitted row or column parameters.
//! Column normalization combines optional **centers** `c` and **scales** `s`
//! and presents the *normalized* matrix
//!
//! ```text
//! X̃ = (X − 1cᵀ) S⁻¹,   S = diag(s)
//! ```
//!
//! as a linear operator — **without ever materializing `X − 1cᵀ`**. Centering a
//! sparse matrix turns its structural zeros into nonzeros, destroying sparsity;
//! factoring the normalization into the matrix–vector products avoids that:
//!
//! ```text
//! X̃ v  = X (S⁻¹ v) − 1 · (cᵀ S⁻¹ v)
//! X̃ᵀ u = S⁻¹ (Xᵀ u − c · Σu)
//! ```
//!
//! Centering and scaling are independently optional. Centered dense products
//! subtract each column's center and apply its scale before accumulating, which
//! avoids subtracting large, nearly equal raw products. This numerical policy
//! applies to allocating, reusable-output, fused, and workspace products across
//! faer, nalgebra, and ndarray. It requires no normalized matrix or heap-allocated
//! design buffer. Uncentered products retain the backend's raw multiplication path.
//! Sparse and chunked storage use the algebraic identities above to preserve
//! their storage and access patterns.
//!
//! # Row normalization
//!
//! [`RowNormalization`] offers the same independent centering and scaling
//! choices as [`ColumnNormalization`]. [`LazyMatrix::new`] accepts either
//! recipe, and row normalization presents
//! `D⁻¹(X − r1ᵀ)` with one center and scale per row. It supports allocating and
//! reusable forward and transpose vector products over all dense backends,
//! strided views, sparse CSC/CSR storage, and chunked Zarr arrays. [`RowStats`]
//! provides fitted row statistics, and [`RowNormalizationKernel`] provides the
//! products. Dense products normalize entries before accumulation. Sparse kernels
//! combine duplicate cells and include implicit zeros while preserving storage and using
//! O(nrows + ncols) workspace. CSR fitting buffers one coalesced row, and CSC
//! fitting streams native column scans. Zarr fitting streams chunks with
//! O(nrows) state plus chunk and codec buffers, including outer shards. Exact
//! row quantiles use repeated scans. New samples need independently fitted
//! row parameters. Fused products use the same fitted kernels, with one temporary
//! product vector in addition to backend workspace. Workspace methods reuse
//! a caller-provided product vector instead. Dense kernels need no additional
//! workspace; sparse traversal and chunk decoding retain their backend buffers.
//! Borrowed logical rows require [`SparseRows`]; columns require [`RawColumns`]
//! or [`SparseColumns`]. Views preserve fitted row or composed normalization
//! without copying or refitting. Weighted column sums and Gram products use
//! [`MatrixTraversal`], applying fitted parameters before accumulation with
//! bounded workspace. Explicit eager conversion supports row and composed
//! normalization through the same traversal capability, including mixed chains
//! with explicitly supplied parameters on sparse or chunked storage.
//!
//! For column-normalized designs with borrowed raw columns,
//! [`LazyMatrix::weighted_column_sums_and_squared_norms_into`] computes both
//! weighted summaries together. Use [`WeightedColumnWorkspace`] to retain
//! scratch between calls with updated weights.
//!
//! [`ColumnNormalization::fit`] and [`RowNormalization::fit`] fit parameters
//! independently of a matrix wrapper. Their results own the fitted vectors
//! without retaining the input data. Use `params.view().apply(data)` to share
//! column parameters, or `params.apply(data)` to move them into a lazy operator.
//! Row parameters use `apply_frozen(data)` to reapply values for particular rows.
//! Both recipes provide `fit_apply(data)` to fit and wrap in one call, using the
//! same fitting path as [`LazyMatrix::new`]. Application performs no fitting or
//! parameter copies and stores the supplied owned or borrowed data handle.
//!
//! Implement [`NormalizationRecipe<M, P>`](NormalizationRecipe) to integrate a
//! custom fitting method with generic consumers, [`LazyMatrix::new`], and
//! [`NormalizationRecipe::fit_apply`]. Recipes select their own fitting error
//! type and return supported, validated parameter types. Built-in recipes keep
//! the backend error type; fitted operators always use the backend's errors for
//! matrix operations.
//!
//! [`ColumnNormalizationParamsView`] and [`RowNormalizationParamsView`] borrow
//! the fitted vectors as slices. They share the owned forms' operator
//! capabilities and must not outlive their source parameters. A consuming
//! application of owned parameters can return an operator without borrowing
//! temporary fitted values.
//!
//! # Ordered normalization
//!
//! Compose recipes with [`.then()`](RowNormalization::then), reading from left
//! to right. Each stage fits the logical output of its predecessors:
//!
//! ```
//! # #[cfg(feature = "ndarray_v0_17")]
//! # {
//! use lazymatrix::{ColumnNormalization, RowNormalization};
//! use ndarray::array;
//! let training = array![[1., 3., 2.], [7., 3., 8.], [2., 8., 5.]];
//! let validation = array![[100., 120., 90.]];
//! let recipe = RowNormalization::standardize()
//!     .then(ColumnNormalization::standardize());
//! let fitted = recipe.fit(&training).unwrap();
//! let train = fitted.view().apply_frozen(training.view());
//! let valid = fitted.view().for_new_samples(validation.view()).unwrap();
//! # }
//! ```
//!
//! Repeated axes are supported. Reversing the order changes the transformation,
//! and later stages may change statistics established by earlier stages.
//! [`apply_frozen`](NormalizationChainParams::apply_frozen) reuses every saved
//! stage for matching rows and columns. [`for_new_samples`](NormalizationChainParams::for_new_samples)
//! refits row stages after their predecessors while reusing training column
//! parameters. New row values are owned; views borrow training column values.
//! Ordinary products only execute fitted stages.
//!
//! [`NormalizationChainParams`] preserves the recipe tree. Its `first()` and
//! `next()` accessors expose column parameters and [`FittedRowNormalization`]
//! stages, which retain the row recipe and its axis-specific parameters.
//! [`LazyMatrix::from_parts`] reconstructs a pipeline without refitting.
//! Mixed and row-only chains support dense indexed access; column-only chains
//! also support native sparse CSC/CSR and Zarr scans. Chains currently expose
//! allocating, reusable, and fused forward and transpose vector products, including
//! caller-owned product workspace. They also support batched products, weighted
//! column sums, and weighted Gram products. All these
//! products use bounded workspace without an intermediate normalized design matrix.
//! Sparse products use transformed implicit backgrounds and missing index ranges;
//! exceptional IEEE cases can evaluate individual missing contributions.
//! Borrowed columns use [`NormalizedColumn`] and require only raw column access,
//! even for explicit mixed chains on sparse storage. Their reductions apply
//! each stage directly to coalesced entries and visit transformed implicit zeros.
//!
//! The fitted parameter type selects the axis and scalar:
//! `LazyMatrix<M, ColumnNormalizationParams<F>>` or
//! `LazyMatrix<M, RowNormalizationParams<F>>`. The default is column parameters
//! with `f64`, so column-only annotations can use `LazyMatrix<M>`. Read centers
//! and scales through [`LazyMatrix::normalization`]. Consuming a wrapper with
//! [`LazyMatrix::into_parts`] returns raw data and the fitted parameter object
//! without copying; [`LazyMatrix::from_parts`] rebuilds the lazy operator from
//! those parts. Supply explicit vectors with [`LazyMatrix::from_column_parts`]
//! or [`LazyMatrix::from_row_parts`], which infer the dimension from the matrix.
//! [`EagerMatrix`] uses the same typed metadata API, with its retained parameters
//! already applied to the data.
//!
//! # Multiple right-hand sides
//!
//! [`MatMat`] and [`MatTransposeMat`] apply forward and transpose products to
//! dense matrices of responses. The caller selects allocating output through
//! its return type. [`MatMatInto`] and [`MatTransposeMatInto`] instead overwrite
//! reusable storage, including strided views. [`MatrixRead`] borrows in-memory
//! entries without cloning; [`MatrixWrite`] and [`MatrixOwned`] describe output.
//! Every supported backend release provides these products. Sparse kernels
//! retain their storage, and Zarr scans chunks once for the entire batch.
//! Row normalization and column-only chains use [`MatrixTraversal`]; mixed chains
//! require [`MatrixRead`]. Stages transform entries in fitted order before
//! accumulation. Sparse row and chain products scan once per panel of up to 16
//! responses, with O(nrows + ncols) scratch independent of the batch width.
//! Dense and chunked traversal scans once for the entire batch. Decoding and
//! sparse coalescing retain their backend workspace.
//! [`LazyMatrix`], [`EagerMatrix`], and [`WithIntercept`] preserve their vector
//! normalization semantics. Internal scratch is permitted. Batched submatrix,
//! fused coefficient, and explicit workspace APIs remain future work.
//!
//! # Transpose views
//!
//! [`Transpose::new`] borrows any operator as its transpose, swapping dimensions
//! and forward and transpose products. Vector, fused, reusable-output, and
//! batched capabilities delegate independently to the corresponding original
//! products. Transposing a fitted [`LazyMatrix`] preserves its normalization;
//! it does not refit columns of the transposed data. The view allocates no
//! matrix storage and grants no column or row borrowing capabilities. The
//! `ridge_primal_dual` example uses one normal-equation solver for both
//! `Aᵀ A + lambda I` and `A Aᵀ + lambda I`, choosing the smaller system.
//!
//! # Row-scaled operators
//!
//! [`RowScaled::new`] applies fixed row multipliers to an operator, including
//! a fitted [`LazyMatrix`] over sparse storage. For weighted least squares,
//! supply square roots of the weights and multiply the working response by
//! the same factors. Transpose and fused vector products can reuse an
//! `nrows` workspace through the methods on [`RowScaled`].
//!
//! # Submatrices
//!
//! [`LazyMatrix::submatrix`] borrows contiguous row and column ranges of the
//! logical parent without refitting. [`Submatrix`] supports vector products for
//! column and row normalization and supported chains. Row parameters retain the
//! values fitted across the original columns, and nested selections flatten to
//! the original parent. Column normalization also supports filtered column and
//! sparse-row access, weighted column sums and Gram products, and explicit eager
//! conversion. Zarr column products and conversion read only intersecting chunks,
//! serially. Chunk and codec workspace includes outer shards. Weighted Gram
//! products use bounded normalized panels and may decode chunks repeatedly.
//! Construction allocates nothing; sparse products use working vectors and
//! never materialize the selected design matrix.
//!
//! [`LazyMatrix::select_columns`] borrows an index slice for a fitted
//! column-normalized design. [`ColumnSelection`] preserves the supplied order
//! and repetitions, with compact forward inputs and transpose outputs.
//! [`LazyMatrix::select_rows`] borrows strictly increasing, unique row indices
//! from a fitted column-normalized matrix. It retains all columns and uses the
//! parent's fitted parameters, with compact forward outputs and transpose inputs.
//!
//! # Fit normalization on selected raw rows
//!
//! [`IndexedRows::new`] selects strictly increasing, unique raw row indices.
//! Pass a borrowed matrix or backend view to avoid copying a training design.
//! [`LazyMatrix::new`] then fits only those rows, excluding unselected outliers.
//! Use [`LazyMatrix::from_parts`] to apply the fitted parameters to a
//! second selection without refitting. Products use local row coordinates.
//! Dense, CSC, and CSR sources from every supported in-memory backend release
//! implement [`IndexedRowSource`]. See [`IndexedRows`] for allocation and scan costs.
//!
//! ```
//! use lazymatrix::{IndexedRows, IndexedRowSource, LazyMatrix, ColumnNormalization};
//!
//! fn fit_selected<'a, M: IndexedRowSource<f64>>(
//!     raw: &'a M,
//!     rows: &'a [usize],
//! ) -> Result<LazyMatrix<IndexedRows<'a, &'a M>>, M::Error> {
//!     LazyMatrix::new(IndexedRows::new(raw, rows), ColumnNormalization::standardize())
//! }
//! ```
//!
//! # Eager normalization
//!
//! [`LazyMatrix::to_eager`] explicitly materializes normalized dense data from
//! a dense, sparse, or Zarr input. The caller chooses the destination backend.
//! [`LazyMatrix::to_eager_into`] fills existing dense storage and returns an
//! [`EagerMatrix`] borrowing it. [`LazyMatrix::into_eager`] consumes writable
//! dense data and normalizes it in its existing allocation. All three conversions
//! support column, row, and ordered normalization chains. Row and chain
//! materialization uses one [`MatrixTraversal`] scan, with backend traversal
//! buffers as workspace. Each cell undergoes all saved stages in order, after
//! sparse duplicates have been coalesced; implicit zeros are transformed too.
//! Mixed chains can be explicitly applied to sparse or chunked inputs for eager
//! conversion independently of their fitting and product capabilities.
//!
//! Eager operations use the already normalized backend data. Original fitted
//! centers and scales remain available through [`EagerMatrix::normalization`]
//! and can be reused with [`LazyMatrix::from_parts`] for prediction.
//! Conversion does not recompute statistics. Sparse and Zarr materialization
//! requires O(nrows * ncols) dense output storage; the lazy path remains the
//! default. Arithmetic order changes, so rounding and nonfinite product results
//! can differ from lazy products.
//!
//! ```
//! use lazymatrix::{ColumnStats, EagerMatrix, LazyMatrix, MaterializeDense,
//!                  MatrixOwned, ColumnNormalization};
//!
//! fn eager_design<M, D>(x: &M, spec: ColumnNormalization)
//!     -> Result<EagerMatrix<D>, M::Error>
//! where
//!     M: ColumnStats<f64> + MaterializeDense<f64>,
//!     D: MatrixOwned<f64>,
//! {
//!     LazyMatrix::new(x, spec)?.to_eager()
//! }
//! ```
//!
//! # Backends
//!
//! The core is generic over the backend matrix `M` and scalar `F` and pulls in
//! no linear-algebra dependency by itself. Concrete implementations are provided
//! behind feature flags:
//!
//! * `faer` — `faer::Mat`, `faer::sparse::SparseColMat`, and
//!   `faer::sparse::SparseRowMat`, including immutable and mutable borrowed
//!   views, over `faer::Col`. CSC views support fitted normalization, borrowed
//!   columns, products, Gram matrices, and explicit dense conversion without
//!   cloning their sparse storage.
//! * `nalgebra` — `nalgebra::DMatrix`, `nalgebra_sparse::CscMatrix`, and
//!   `nalgebra_sparse::CsrMatrix` over
//!   `nalgebra::DVector`.
//! * `ndarray` — `ndarray::Array2` and borrowed, strided matrix views over
//!   `ndarray::Array1`.
//! * `sprs` — CSC and CSR `sprs::CsMat` matrices and borrowed views over `Vec`.
//!   Supports `Array1` vectors from every enabled ndarray release.
//!   `SprsCsc` checks CSC orientation for borrowed columns; `SprsCsr` checks
//!   CSR orientation for borrowed rows.
//! * `zarrs` — synchronous chunked `ZarrMatrix` arrays over `Vec`, with
//!   fallible products and statistics. Supports `f32` and `f64`.
//! * `parallel` — enables Rayon for eligible column fits, weighted column
//!   reductions and Gram products, selected matrix–vector products, and dense
//!   batched products.
//!
//! Unversioned features select the newest supported release. Use a versioned
//! feature to stay on a particular release line:
//!
//! | Backend | Versioned features | Unversioned feature selects |
//! | --- | --- | --- |
//! | faer | `faer_v0_22`, `faer_v0_23`, `faer_v0_24` | 0.24 |
//! | nalgebra | `nalgebra_v0_32`, `nalgebra_v0_33`, `nalgebra_v0_34`, `nalgebra_v0_35` | 0.35 |
//! | ndarray | `ndarray_v0_15`, `ndarray_v0_16`, `ndarray_v0_17` | 0.17 |
//! | sprs | `sprs_v0_11` | 0.11 |
//! | zarrs | `zarrs_v0_22`, `zarrs_v0_23` | 0.23 |
//!
//! If Cargo enables several releases of one backend, every enabled release
//! receives its own trait implementations. Another dependency enabling a newer
//! adapter does not remove support for existing types. Select a matching version
//! feature for each direct backend dependency. The `*_all` features are internal
//! markers and cannot be enabled without a version feature.
//!
//! Use [`MatrixShape::with_execution`] to set the CPU scheduling policy on
//! an owned or borrowed matrix. [`Execution::serial`] keeps LazyMatrix work
//! on the caller's thread, for example when fitting several folds in parallel.
//! [`Execution::default()`](Default::default) lets eligible kernels use Rayon
//! when `parallel` is enabled. Both settings work without that feature.
//!
//! Faer, nalgebra, and ndarray can use Rayon for large dense forward and
//! transpose products, including column-normalized matrices. Workers split the
//! output and read the native matrix layout. Ndarray also supports strided
//! input and output vectors in these kernels.
//! Faer, nalgebra, and sprs can parallelize CSR forward and CSC transpose
//! products with contiguous input and output vectors, including column-normalized matrices.
//! Large compressed CSC forward and CSR transpose products can also split the
//! stored entries across private outputs and merge those outputs. The partial
//! buffers use at most 8 MiB per call. Summation order can change with the
//! worker budget, and exceptional arithmetic uses the serial kernels.
//! Contiguous-vector products on borrowed views can also use Rayon.
//! [`ColumnSelection`] supports transpose products on dense and CSC designs.
//! [`IndexedRows`] and in-memory [`Submatrix`] kernels can split dense outputs,
//! CSR forward outputs, and CSC transpose outputs.
//! Row normalization and ordered chains carry the execution policy through
//! fitting and products. Eligible in-memory kernels split fitting work within
//! a stage, vector and batched outputs, weighted column sums, and Gram tiles.
//! Fitted stages run in order, and submatrices use their parent's fitted
//! coordinates.
//! Uncentered ndarray products use the BLAS provider when BLAS is enabled.
//! Faer, nalgebra, and ndarray can parallelize large dense batched products,
//! including centered and scale-only lazy products. For uncentered batches,
//! Rayon workers pack output tiles and use single-threaded backend kernels.
//! The matching ndarray BLAS feature delegates threading to the BLAS provider.
//! Large compressed sparse batches on faer, nalgebra, and sprs can also use
//! Rayon. CSR forward and CSC transpose workers share packed coefficients and
//! own distinct output rows. CSC forward and CSR transpose workers process
//! independent response panels. The parallel sparse workspace uses up to 8 MiB
//! for packed coefficients and output buffers.
//! Large fused weighted column sums and squared norms can run in parallel on
//! dense faer, nalgebra, and ndarray and on CSC faer, nalgebra, and sprs, even
//! when operating on an indexed column selection. Workers share the weights
//! and the range sums used for centered sparse columns.
//! Large weighted Gram products can distribute output tiles across Rayon workers.
//! This applies to dense and CSR faer and nalgebra, dense ndarray, CSC from
//! faer, nalgebra, and sprs, and CSR through `SprsCsr`. In-memory
//! [`ColumnSelection`] and [`Submatrix`] views can also run Gram tiles in parallel.
//! For native ndarray Gram products with a matching BLAS feature, the provider
//! controls threading. Rayon Gram kernels copy row weights once and use
//! bounded tile workspace per worker.
//! To set a Rayon worker budget, run the workload in an application-owned pool
//! using `rayon::ThreadPool::install`.
//!
//! Enable `ndarray-blas` for BLAS acceleration with ndarray 0.17, or select
//! `ndarray_v0_15-blas`, `ndarray_v0_16-blas`, or `ndarray_v0_17-blas` for a
//! specific release. These features enable the matching ndarray adapter and its
//! BLAS support. The application must supply a BLAS provider, such as LP64
//! OpenBLAS, at link time. LazyMatrix selects no provider.
//!
//! BLAS can accelerate `f32` and `f64` uncentered vector and batched products,
//! eager products, and finite weighted Gram products when memory layouts permit.
//! If another dependency enables ndarray's BLAS support, also enable the
//! corresponding LazyMatrix BLAS feature to use GEMV for uncentered products.
//! Centered lazy vector and batched products use directly centered Rust kernels
//! to preserve small variations around large offsets. BLAS threading is
//! controlled by the provider independently of `parallel`.
//!
//! The core requires Rust 1.85. Other backends retain their dependency MSRVs. The `nalgebra` and
//! `nalgebra_v0_35` features require Rust 1.89. The `nalgebra` feature previously
//! selected 0.34; use `nalgebra_v0_34` to retain that release and Rust 1.87 support.
//! The `zarrs` and `zarrs_v0_23` features require Rust 1.91; `zarrs_v0_22`
//! retains Rust 1.87 support.
//! The sprs backend supports Rust 1.85 with sprs 0.11.4, as locked in this
//! repository. sprs 0.11.5 requires Rust 1.88.
//!
//! Any type implementing the [`traits`] surface (a dense matrix, say) works too.
//!
//! # Example
//!
//! ```ignore
//! use lazymatrix::{LazyMatrix, MatVec, ColumnNormalization};
//!
//! // `x` is some backend matrix implementing `MatVec`, `MatTransposeVec`,
//! // `ColumnStats`, `MatrixShape`; `v` a backend vector.
//! let spec = ColumnNormalization::standardize();
//! let lazy = LazyMatrix::new(x, spec).unwrap();
//! let y = lazy.matvec(&v).unwrap(); // == ((X − 1cᵀ)S⁻¹) v, sparsity preserved
//! ```
//!
//! Named presets also provide min-max scaling and robust normalization.
//! Custom combinations remain available through [`ColumnNormalization::new`]:
//!
//! ```
//! use lazymatrix::{Centering, ColumnNormalization, QuantileRange, Scaling};
//!
//! let min_max = ColumnNormalization::min_max();
//! let robust = ColumnNormalization::robust();
//! let custom = ColumnNormalization::new(
//!     Centering::Median,
//!     Scaling::QuantileRange {
//!         range: QuantileRange::new(0.1, 0.9),
//!         unit_variance: false,
//!     },
//! );
//! ```
//!
//! Quantiles use exact selection and linear interpolation at `(nrows - 1) * q`.
//! Sparse duplicates are combined, and implicit zeros contribute to their ranks.
//! Dense and CSC fitting sort one working column at a time. CSR and Zarr fitting
//! use O(ncols) selection state and a data-dependent number of scans. These
//! streaming costs also apply to [`IndexedRows`] for every storage orientation.
//! With `parallel`, large dense and CSC column fits can run on independent
//! column ranges, including exact medians and quantile ranges. Direct column
//! statistics and norm scales fitted with supplied centers can use the same
//! execution policy. Dense and CSR row fitting can also use independent row
//! ranges. CSC column fits and CSR row fits balance work by stored entries.
//! Parallel fitting bounds the combined working buffers across workers.
//! Use [`Execution::serial`] to fit on the calling thread.
//! Custom quantile-range recipes can set `unit_variance: true` to divide the
//! scale by the corresponding standard normal quantile range. This targets unit
//! variance for normally distributed data and requires bounds strictly inside
//! `(0, 1)`.
//! Calibration adds no storage scans; exact zero scales become one afterward.
//! Custom [`ColumnStats`] implementations must provide [`ColumnStats::col_medians`]
//! and [`ColumnStats::col_quantile_ranges`] alongside the existing reductions.
//!
//! With any ndarray version feature, a matrix view borrows the original array:
//!
//! ```
//! # #[cfg(feature = "ndarray_all")]
//! # {
//! # #[cfg(all(feature = "ndarray_v0_15", not(any(feature = "ndarray_v0_16", feature = "ndarray_v0_17"))))]
//! # use ndarray_0_15 as ndarray;
//! # #[cfg(all(feature = "ndarray_v0_16", not(feature = "ndarray_v0_17")))]
//! # use ndarray_0_16 as ndarray;
//! use lazymatrix::{LazyMatrix, MatVec, ColumnNormalization};
//! use ndarray::array;
//!
//! let x = array![[1.0, 0.0], [2.0, 3.0], [0.0, 4.0]];
//! let lazy = LazyMatrix::new(x.view(), ColumnNormalization::standardize()).unwrap();
//! let y = lazy.matvec(&array![1.0, -1.0]).unwrap();
//! assert_eq!(y.len(), 3);
//! # }
//! ```
//!
//! Allocating ndarray products use owned `Array1` vectors. Reusable-output
//! products also support mutable, strided destinations. Lazy forward products
//! require a clonable, mutable input, so convert immutable input views with
//! `to_owned()` first. Logical-column operations and reusable transpose products
//! accept immutable vector views directly. Raw columns borrow in O(1) time;
//! dense logical-column operations take O(nrows) time.
//!
//! [`MatVecScaledInto`] and [`MatTransposeVecScaledInto`] fuse a product with
//! output scaling for all supported matrix backends, including normalized
//! [`LazyMatrix`] and [`WithIntercept`] wrappers. Exact zero `alpha` skips the
//! product; exact zero `beta` ignores previous output values. Algebraic
//! normalization can require O(ncols) coefficient scratch. The optional
//! [`LazyMatrix::matvec_scaled_with_workspace`] and
//! [`LazyMatrix::mat_transpose_vec_scaled_with_workspace`] methods let callers
//! reuse that storage across calls. For row normalization and chains, these
//! methods instead take product scratch of length `nrows` for forward products
//! or `ncols` for transpose products. They allocate no product vector and leave
//! the final output unchanged on backend errors. Backend traversal and decoding
//! may still allocate internal workspace.
//! [`WithIntercept::matvec_scaled_with_workspace`] and
//! [`WithIntercept::mat_transpose_vec_scaled_with_workspace`] reuse the wrapper's
//! predictor buffer, whose length excludes the intercept. Inner normalization
//! may still allocate its own scratch. Fusing an operation alone does not
//! guarantee fewer allocations or faster products; see the consumer benchmarks.
//!
//! sprs products and statistics work directly on either CSC or CSR storage.
//! They visit stored entries without copying or materializing a normalized
//! matrix. CSC reductions take O(ncols + nnz) time and can
//! use Rayon with `parallel`. CSR statistics scan rows serially in
//! O(nrows + ncols + nnz) time using O(ncols) workspace. `sprs` does not select an
//! ndarray backend version.
//!
//! To borrow columns, pass CSC storage or a view to `SprsCsc::try_new` before
//! constructing a `LazyMatrix`. The wrapper checks orientation in O(1) time
//! without copying, and returns CSR inputs unchanged as `Err`. Logical columns
//! accept any sprs index type; `SparseColumns` requires `usize` row indices.
//! Raw columns borrow in O(1) time. With column normalization, a centered dot
//! takes O(nrows + nnz_column), or O(nnz_column) with `dot_with_sum`.
//! Row and composed normalization return [`NormalizedColumn`]. Logical reads
//! apply every saved stage after coalescing raw duplicates. Reductions and
//! dense updates visit every logical row, including transformed implicit zeros.
//! Sorted, unique sparse columns need constant workspace; other storage orders
//! and duplicates use one O(nrows) working column. Sparse views expose borrowed
//! indices and values, a background through `implicit_value(row)`, and scaled
//! raw entries through `stored_corrections()`. The background can vary by row.
//!
//! [`SparseRows`] borrows raw column-index and value slices from CSR storage in
//! O(1) time, preserving explicitly stored zeros. It is available for faer's
//! `SparseRowMat`, `SparseRowMatRef`, and `SparseRowMatMut` with `usize` indices,
//! and nalgebra-sparse's `CsrMatrix`. These CSR types also implement products and
//! column statistics, so [`LazyMatrix::new`] fits normalization directly from
//! CSR storage. Products use native kernels without converting orientation.
//! Statistics scan rows serially in O(nrows + ncols + nnz) time with O(ncols)
//! workspace, including when `parallel` is enabled. Duplicate values are summed
//! at each cell, and faer scans exclude spare capacity.
//! With sprs, wrap a CSR matrix or view in `SprsCsr::try_new`. The wrapper
//! returns CSC inputs unchanged as `Err` and forwards existing products and
//! statistics. Borrowing rows requires `usize` column indices, while pointer
//! indices may use any supported width. The slices describe the original
//! matrix, before normalization.
//!
//! [`LazyMatrix::row`] requires [`SparseRows`] and returns a borrowed [`LazyRow`]
//! in O(1) time without allocation for column, row, and composed normalization.
//! The view exposes raw storage and borrows all fitted parameters through
//! [`LazyRow::normalization`]. Column-normalized views also expose their full
//! optional center and scale slices. Its logical length is the number of columns,
//! even for an empty raw row. Centering generally makes the logical row dense:
//! [`LazyRow::implicit_value`] exposes the background at a column, and
//! [`LazyRow::stored_corrections`] iterates over the scaled raw entries.
//! [`LazyRow::get`] sums duplicate raw entries before applying each stage, and
//! [`LazyRow::normalize_value`] applies the stages to an already coalesced value.
//! Borrowing explicit mixed chains does not require dense storage, although
//! fitting and products for mixed chains still do.
//! The `least_squares_sgd` example uses these parts for sparse single-observation
//! and minibatch updates, keeping deferred coefficient state in the consumer.

//! # An implicit intercept
//!
//! [`WithIntercept`] represents `[1, predictors]`. Normalize predictors first,
//! then wrap them so the intercept remains one. It also accepts unnormalized
//! operators and borrowed inputs. Coefficient zero is always the intercept.
//! Products retain backend errors and use coefficient scratch without allocating
//! a column of ones. Fitting and coefficient transformations stay downstream.
//!
//! ```
//! # #[cfg(feature = "ndarray_all")]
//! # {
//! # #[cfg(all(feature = "ndarray_v0_15", not(any(feature = "ndarray_v0_16", feature = "ndarray_v0_17"))))]
//! # use ndarray_0_15 as ndarray;
//! # #[cfg(all(feature = "ndarray_v0_16", not(feature = "ndarray_v0_17")))]
//! # use ndarray_0_16 as ndarray;
//! use lazymatrix::{ColumnNormalizationParams, LazyMatrix, MatVec, WithIntercept};
//! use ndarray::array;
//!
//! let x = array![[1.0], [3.0]];
//! let params = ColumnNormalizationParams::from_parts(1, Some(vec![2.0]), None);
//! let predictors = LazyMatrix::from_parts(x.view(), params);
//! let design = WithIntercept::new(&predictors);
//! assert_eq!(design.matvec(&array![3.0, 2.0]).unwrap(), array![1.0, 5.0]);
//! # }
//! ```
//!
//! Intercept Gram products require [`WeightedGramInto`] and
//! [`WeightedColumnSumsInto`] on the predictors. Cross terms use a separate pass
//! with direct centering, preserving the existing Gram kernels' numerical policy.
//! [`WeightedColumnSumsKernel`] supplies explicit backend normalization, and
//! [`VectorOwned`] supplies owned scratch compatible with backend vector views.
//!
//! # Operational errors and out-of-core storage
//!
//! [`WeightedGramInto`] computes `Aᵀ diag(weights) A` for dense ndarray and faer,
//! including borrowed and mutable views, and `usize`-index CSC inputs from
//! faer, nalgebra, and `SprsCsc` (when enabled),
//! as well as CSR inputs through `SprsCsr`. CSR kernels use bounded row panels
//! with O(nrows × ncols²) arithmetic and no storage conversion.
//! [`MatrixWrite`] destinations include owned and mutable-view dense matrices
//! from ndarray, faer, and nalgebra. The output backend is independent of the
//! input backend. Both triangles are overwritten, and weights can be signed,
//! zero, or nonfinite. Kernels center values before accumulation, avoiding
//! cancellation from subtracting large raw moments. Bounded dense panels or
//! sparse working vectors avoid materializing the full logical design matrix.
//! Dense faer Gram kernels use native multiplication and require
//! `Scalar + faer_traits::ComplexField`. Dense faer weighted-column sums require
//! only [`Scalar`] and center entries directly before accumulation.
//! Row normalization and column-only chains support weighted sums and Gram
//! products through [`MatrixTraversal`], including dense nalgebra, sparse CSC/CSR,
//! and Zarr storage. Mixed and row-only chains require [`MatrixRead`] and
//! [`MatrixErrorType`]. Each stage transforms coalesced raw entries and implicit
//! zeros before multiplication. Full-storage sums use one scan; sparse sums and
//! all these Gram products use logical panels of at most 32 by 32. Gram products
//! read panels again for each column-panel pair, so chunks may be decoded more
//! than once. Backend coalescing and codec workspace is additional.
//! See `examples/weighted_gram.rs` for a borrowed-input demonstration.
//!
//! Products, [`ColumnStats`] methods, and [`LazyMatrix::new`] return `Result`.
//! [`MatrixErrorType`] gives each backend one shared error type. In-memory
//! backends use [`std::convert::Infallible`]; storage backends propagate read
//! and decoding errors. Dimension mismatches still panic. After a failed
//! reusable-output product, discard the partial output or overwrite it with a
//! successful product. Borrowed views and explicit normalization parameters do
//! not require I/O and retain their infallible APIs.
//!
//! [`ColumnNormalizationParams::from_parts`] and
//! [`RowNormalizationParams::from_parts`] panic on explicit zero scales,
//! including negative zero. Explicit parameters are otherwise
//! preserved unchanged, including negative scales and nonfinite centers or
//! scales. Computed normalization through [`LazyMatrix::new`] replaces exact
//! zero scales with one while preserving nonfinite statistics.
//!
//! For raw files of packed `f32` or `f64` values, open a [`BinaryMatrix`] with
//! the matrix dimensions and [`BinaryLayout`]. Use [`BinaryMatrix::open_with_options`]
//! to specify the byte order and skip a file header. Blocks preserve the file's
//! storage order. For column-major files, read complete columns when possible.
//! With the `mmap` feature, `BinaryMatrix::into_mapped` can map the payload
//! read-only if you can guarantee that the file remains unchanged until drop.
//! Wrap an `f32` reader in [`WidenF32`] for double-precision statistics and products.
//! Use [`IntegerMatrix`] for packed integers with an optional missing-value sentinel.
//! For one-byte codes with an explicit table of 256 values, open a [`ByteLookupMatrix`].
//!
//! Use [`SelectedRows`] to stream a subset in logical row order. When the
//! reader can borrow a contiguous column, [`ReadBlock::borrow_column`] also
//! works through one row selection. Pass the resulting [`BlockColumn`] to
//! [`LazyMatrix::normalize_column`] to use the fitted parameters without
//! gathering the selected values.
//!
//! For custom storage, implement [`ReadBlock`] and wrap the reader in
//! [`BufferedMatrix`]. No optional features are required. The adapter reuses
//! one block buffer for products, rectangular traversal, and column fitting.
//! Use [`ReadBlock::block_access`] to choose a block shape that fits your
//! buffer and follows the file layout or storage chunk boundaries.
//! Streaming statistics need O(ncols) additional workspace. Exact medians
//! and quantile ranges may require many passes over the data.
//!
//! With `zarrs`, `ZarrMatrix` wraps an opened synchronous array without reading
//! its chunks. Reads and decoding are serial. With `parallel`, eligible scans
//! can overlap decoding the next chunk with computing on the current chunk.
//! Column fitting shares work through [`ColumnStats::normalization_stats`]
//! and needs at most two scans without quantiles.
//! Row fitting uses [`RowStats::row_normalization_stats`]
//! with O(nrows) state. Row standardization takes two scans; other row recipes
//! without quantiles need up to three scans. Exact quantile fitting along either
//! axis may need many scans. Missing chunks retain fill values, and scans exclude
//! edge padding. Working vectors stay in RAM. Memory for data and codecs depends
//! on chunk size, including the outer shard for sharded storage; no strict byte
//! budget is imposed. The backing array must remain unchanged throughout
//! normalization and use.
//! Filesystem, gzip, sharding, and CRC32C support are enabled; additional codecs
//! can be selected through a direct zarrs dependency. No ndarray backend is
//! selected by `zarrs`.
//!
//! ```
//! # #[cfg(feature = "zarrs_all")]
//! # {
//! use std::sync::Arc;
//! use lazymatrix::{Centering, LazyMatrix, MatVec, ColumnNormalization, Scaling, ZarrMatrix};
//! # #[cfg(all(feature = "zarrs_v0_22", not(feature = "zarrs_v0_23")))]
//! # use zarrs_0_22 as zarrs;
//! use zarrs::{array::ArrayBuilder, storage::store::MemoryStore};
//! # #[cfg(feature = "zarrs_v0_23")]
//! use zarrs::array::data_type::float64;
//! # #[cfg(all(feature = "zarrs_v0_22", not(feature = "zarrs_v0_23")))]
//! # let float64 = || zarrs::array::DataType::Float64;
//!
//! let array = ArrayBuilder::new(vec![3, 2], vec![2, 2], float64(), 1.0f64)
//!     .build(Arc::new(MemoryStore::new()), "/matrix")?;
//! let matrix = ZarrMatrix::<_, f64>::try_new(array)?;
//! let rows = LazyMatrix::new(&matrix, lazymatrix::RowNormalization::standardize())?;
//! assert_eq!(rows.matvec(&vec![1.0, 2.0])?, vec![0.0; 3]);
//! let lazy = LazyMatrix::new(matrix, ColumnNormalization::new(Centering::Mean, Scaling::Sd { df: 0 }))?;
//! assert_eq!(lazy.matvec(&vec![1.0, 2.0])?, vec![0.0; 3]);
//! # }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! Borrowed ndarray views can also wrap memory-mapped `.npy` data. The
//! `ndarray_mmap` example uses ndarray 0.17 and a private, immutable backing file.
//! The `zarrs_chunked` example creates a filesystem array chunk by chunk. Both
//! accept row and column counts and print normalization and product timings.

// Each enabled release keeps its own crate identity and implementations.
#[cfg(feature = "faer_v0_22")]
extern crate faer_0_22;

#[cfg(feature = "faer_v0_22")]
extern crate faer_traits_0_22;

#[cfg(feature = "faer_v0_23")]
extern crate faer_0_23;

#[cfg(feature = "faer_v0_23")]
extern crate faer_traits_0_23;

#[cfg(feature = "faer_v0_24")]
extern crate faer as faer_0_24;

#[cfg(feature = "faer_v0_24")]
extern crate faer_traits as faer_traits_0_24;

#[cfg(feature = "nalgebra_v0_32")]
extern crate nalgebra_0_32;

#[cfg(feature = "nalgebra_v0_32")]
extern crate nalgebra_sparse_0_9;

#[cfg(feature = "nalgebra_v0_33")]
extern crate nalgebra_0_33;

#[cfg(feature = "nalgebra_v0_33")]
extern crate nalgebra_sparse_0_10;

#[cfg(feature = "nalgebra_v0_34")]
extern crate nalgebra_0_34;

#[cfg(feature = "nalgebra_v0_34")]
extern crate nalgebra_sparse_0_11;

#[cfg(feature = "nalgebra_v0_35")]
extern crate nalgebra as nalgebra_0_35;

#[cfg(feature = "nalgebra_v0_35")]
extern crate nalgebra_sparse as nalgebra_sparse_0_12;

#[cfg(feature = "ndarray_v0_15")]
extern crate ndarray_0_15;

#[cfg(feature = "ndarray_v0_16")]
extern crate ndarray_0_16;

#[cfg(feature = "ndarray_v0_17")]
extern crate ndarray as ndarray_0_17;

#[cfg(feature = "sprs_v0_11")]
extern crate sprs;

#[cfg(feature = "zarrs_v0_22")]
extern crate zarrs_0_22;

#[cfg(feature = "zarrs_v0_23")]
extern crate zarrs as zarrs_0_23;

#[cfg(all(
    feature = "faer_all",
    not(any(feature = "faer_v0_22", feature = "faer_v0_23", feature = "faer_v0_24"))
))]
compile_error!("`faer_all` is internal; enable `faer` or a `faer_v*` feature");

#[cfg(all(
    feature = "nalgebra_all",
    not(any(
        feature = "nalgebra_v0_32",
        feature = "nalgebra_v0_33",
        feature = "nalgebra_v0_34",
        feature = "nalgebra_v0_35"
    ))
))]
compile_error!("`nalgebra_all` is internal; enable `nalgebra` or a `nalgebra_v*` feature");

#[cfg(all(
    feature = "ndarray_all",
    not(any(
        feature = "ndarray_v0_15",
        feature = "ndarray_v0_16",
        feature = "ndarray_v0_17"
    ))
))]
compile_error!("`ndarray_all` is internal; enable `ndarray` or a `ndarray_v*` feature");

#[cfg(all(feature = "sprs_all", not(feature = "sprs_v0_11")))]
compile_error!("`sprs_all` is internal; enable `sprs` or a `sprs_v*` feature");

#[cfg(all(
    feature = "zarrs_all",
    not(any(feature = "zarrs_v0_22", feature = "zarrs_v0_23"))
))]
compile_error!("`zarrs_all` is internal; enable `zarrs` or a `zarrs_v*` feature");

mod backends;
mod buffered;
mod column;
mod column_selection;
mod column_stats;
#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
mod csc_stats;
#[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
mod csr_stats;
mod dense_kernels;
#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all"
))]
mod dense_products;
mod eager;
mod execution;
mod fused_normalization;
mod gram;
mod indexed_rows;
#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all",
    feature = "sprs_all"
))]
mod indexed_rows_kernels;
mod intercept;
mod materialize;
mod matmat;
mod matrix;
mod normalization;
mod quantiles;
mod rectangular;
mod reductions;
mod row;
mod row_normalization;
mod row_scaled;
#[cfg(all(
    feature = "parallel",
    any(
        feature = "faer_all",
        feature = "nalgebra_all",
        feature = "ndarray_all",
        feature = "sprs_all"
    )
))]
mod selected_products;
mod selected_rows;
#[cfg(all(
    feature = "parallel",
    any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all")
))]
mod sparse_batches;
#[cfg(all(
    feature = "parallel",
    any(feature = "sprs_all", feature = "faer_all", feature = "nalgebra_all")
))]
mod sparse_scatter;
mod streaming_stats;
mod submatrix;
#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all",
    feature = "sprs_all"
))]
mod submatrix_kernels;
mod submatrix_weighted;
pub mod traits;
mod transpose;
mod weight_sums;
mod weighted_columns;
mod weighted_panels;
mod weighted_sums;
mod widen;

pub use backends::binary::{BinaryMatrix, ByteLookupMatrix, ByteOrder, IntegerMatrix};
#[cfg(feature = "sprs_all")]
pub use backends::sprs::{SprsCsc, SprsCsr};
#[cfg(feature = "zarrs_all")]
pub use backends::zarrs::{ZarrArray, ZarrMatrix, ZarrMatrixError};
pub use buffered::BufferedMatrix;
pub use column::{LazyColumn, LazySparseColumn, NormalizedColumn, SparseColumnRef};
pub use column_selection::ColumnSelection;
pub use eager::EagerMatrix;
pub use execution::{Execution, Simd, WithExecution};
pub use indexed_rows::{IndexedRawColumn, IndexedRows};
pub use intercept::WithIntercept;
pub use matrix::LazyMatrix;
pub use normalization::{
    Centering, ColumnNormalization, ColumnNormalizationFitError, ColumnNormalizationOverrides,
    ColumnNormalizationParams, ColumnNormalizationParamsError, ColumnNormalizationParamsView,
    ColumnNormalizationStats, FittedRowNormalization, InvalidFeatureRange, MinMaxFitError,
    MinMaxNormalization, NormalizationChain, NormalizationChainParams, NormalizationParams,
    NormalizationRecipe, PrepareNewSamples, QuantileRange, RowNormalization,
    RowNormalizationParams, RowNormalizationParamsView, RowNormalizationStats, Scaling,
};
pub use row::LazyRow;
pub use row_scaled::RowScaled;
pub use selected_rows::{BlockColumn, SelectedRows};
pub use submatrix::{FilteredRawColumn, Submatrix, SubmatrixRow, SubmatrixSparseColumn};
/// Storage order of the values in a [`BinaryMatrix`].
pub use traits::BlockLayout as BinaryLayout;
pub use traits::{
    BlockAccess, BlockLayout, ColumnStats, Columns, DenseBlock, DenseNormalize, DotProduct,
    DotSlice, ElemDivAssign, IndexedRowSource, L2Norm, LogicalColumn, MatMat, MatMatInto,
    MatTransposeMat, MatTransposeMatInto, MatTransposeVec, MatTransposeVecInto,
    MatTransposeVecScaledInto, MatVec, MatVecInto, MatVecScaledInto, MaterializeDense,
    MatrixErrorType, MatrixOwned, MatrixRead, MatrixShape, MatrixTraversal, MatrixWrite,
    ProductBlockVisitor, RawColumn, RawColumns, ReadBlock, RectangularProducts,
    RowNormalizationKernel, RowStats, Scalar, ScaleAssign, ScaledAddAssign, ScaledSubSlice,
    SparseColumns, SparseRows, SubScalarAssign, SubmatrixKernel, SumEntries, TraversalLayout,
    VectorOwned, VectorView, VectorViewMut, WeightedColumnSumsInto, WeightedColumnSumsKernel,
    WeightedGramInto, WeightedGramKernel, dense_for_each_entry,
};
pub use transpose::Transpose;
pub use weighted_columns::WeightedColumnWorkspace;
pub use weighted_panels::WeightedGramWorkspace;
pub use widen::WidenF32;
