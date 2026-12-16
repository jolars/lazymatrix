//! Backend-agnostic trait surface for [`LazyMatrix`](crate::LazyMatrix).
//!
//! The traits separate numeric operations from matrix capabilities:
//!
//! * [`Scalar`] — the numeric element type, a blanket-implemented bundle of
//!   `num-traits` bounds.
//! * [`MatrixErrorType`] — the shared operational error type for a backend.
//! * [`MatrixShape`], [`MatVec`] / [`MatTransposeVec`], and their reusable-output
//!   [`MatVecInto`] / [`MatTransposeVecInto`] counterparts — the matrix-free
//!   linear-operator interface, implemented both by concrete backend matrices
//!   and by [`LazyMatrix`](crate::LazyMatrix) itself. Products return `Result`.
//!   [`MatVecScaledInto`] and [`MatTransposeVecScaledInto`] provide fused
//!   `alpha`/`beta` products for all supported backends and [`crate::WithIntercept`].
//! * [`MatMat`] / [`MatTransposeMat`] and [`MatMatInto`] /
//!   [`MatTransposeMatInto`] batch multiple right-hand sides. [`MatrixRead`]
//!   borrows dense inputs, and [`MatrixOwned`] selects allocating output storage.
//! * Solver-facing vector algebra ([`DotProduct`], [`L2Norm`],
//!   [`ScaledAddAssign`], and [`ScaleAssign`]).
//! * [`WeightedGramInto`] computes dense coefficient-space products into
//!   [`MatrixWrite`] storage. [`WeightedGramKernel`] lets backends apply
//!   normalization during accumulation to preserve small centered variations.
//! * [`WeightedColumnSumsInto`] and [`WeightedColumnSumsKernel`] compute stable
//!   weighted sums for intercept Gram cross terms.
//! * [`VectorOwned`] constructs backend-compatible coefficient scratch for lazy
//!   operator components.
//! * The five normalization-specific *vector* traits ([`ElemDivAssign`], [`DotSlice`],
//!   [`SubScalarAssign`], [`SumEntries`], [`ScaledSubSlice`]) — the elementwise
//!   primitives that fold the lazy normalization into a backend vector. They are
//!   phrased as a backend vector against a coefficient slice `&[F]`, which is
//!   exactly the shape the centering/scaling math needs.
//! * [`ColumnStats`] — column statistics computed directly over a (possibly
//!   sparse) backend matrix, used by [`LazyMatrix::new`](crate::LazyMatrix::new).
//! * [`RowStats`] and [`RowNormalizationKernel`] — fitted row statistics and
//!   row-normalized vector products over dense, sparse, or chunked Zarr storage.
//! * [`IndexedRowSource`] — native raw traversal for [`crate::IndexedRows`],
//!   which fits normalization on selected rows without copying the design.
//! * [`MatrixTraversal`] — bounded raw rectangle traversal for fitting and
//!   applying normalization chains on downstream dense and sparse backends.
//! * [`RectangularProducts`] — products on logical operator rectangles, used by
//!   [`crate::Submatrix`] without copying normalization metadata.
//! * [`VectorView`] / [`VectorViewMut`] — storage-independent borrowed vector
//!   access, including strided backend views.
//! * [`RawColumn`] / [`RawColumns`] and [`LogicalColumn`] / [`Columns`] — the
//!   backend and normalized sides of storage-independent column access.
//! * [`SparseColumns`] — the stronger borrowed access capability for
//!   contiguous sparse columns.
//! * [`SparseRows`] — borrowed access to contiguous sparse rows.
//! * [`MaterializeDense`] — explicit normalized dense materialization from any
//!   supported input. [`MatrixOwned`] allocates the selected dense backend, and
//!   [`DenseNormalize`] permits infallible in-place dense normalization.
//! * [`SubmatrixKernel`] — rectangular products, weighted operations, and
//!   materialization over raw storage, used by borrowed [`crate::Submatrix`] views.
//! * [`ReadBlock`] — experimental fallible rectangular reads into caller-owned
//!   storage, returning [`DenseBlock`] views without hiding I/O in borrowing.

/// Numeric scalar element type.
///
/// This is a blanket-implemented alias for the bound bundle the crate relies on,
/// so any floating-point type that satisfies the underlying `num-traits` bounds
/// (notably `f32` and `f64`) is a `Scalar` automatically.
pub trait Scalar:
    num_traits::Float + num_traits::FromPrimitive + std::iter::Sum + std::fmt::Debug
{
}

mod blocks;
mod columns;
mod gram;
mod indexed_rows;
mod materialize;
mod matmat;
mod operator;
mod rectangular;
mod row_normalization;
mod rows;
mod stats;
mod submatrix;
mod traversal;
mod vectors;
mod weighted_sums;

#[cfg(feature = "zarrs_all")]
pub(crate) use blocks::validate_rectangle;
pub(crate) use operator::scale_output;
pub(crate) use operator::{mat_transpose_vec_normalized_into, matvec_normalized_into};

pub use crate::normalization::{
    Centering, ColumnNormalization, ColumnNormalizationFitError, ColumnNormalizationOverrides,
    ColumnNormalizationParams, ColumnNormalizationParamsError, ColumnNormalizationParamsView,
    ColumnNormalizationStats, FittedRowNormalization, InvalidFeatureRange, MinMaxFitError,
    MinMaxNormalization, NormalizationChain, NormalizationChainParams, NormalizationParams,
    NormalizationRecipe, PrepareNewSamples, QuantileRange, RowNormalization,
    RowNormalizationParams, RowNormalizationParamsView, RowNormalizationStats, Scaling,
};
pub use blocks::{DenseBlock, ReadBlock};
pub use columns::{Columns, LogicalColumn, RawColumn, RawColumns, SparseColumns};
pub use gram::{MatrixWrite, WeightedGramInto, WeightedGramKernel};
pub use indexed_rows::IndexedRowSource;
pub use materialize::{DenseNormalize, MaterializeDense, MatrixOwned};
pub(crate) use matmat::forward_batched;
pub use matmat::{MatMat, MatMatInto, MatTransposeMat, MatTransposeMatInto, MatrixRead};
pub use operator::{
    MatTransposeVec, MatTransposeVecInto, MatTransposeVecScaledInto, MatVec, MatVecInto,
    MatVecScaledInto, MatrixErrorType, MatrixShape,
};
pub use rectangular::RectangularProducts;
pub use row_normalization::{RowNormalizationKernel, RowStats};
pub use rows::SparseRows;
pub use stats::ColumnStats;
#[cfg(feature = "parallel")]
pub use stats::ParallelColumnStats;
pub(crate) use stats::normalization_stats_with_quantiles;
pub use submatrix::SubmatrixKernel;
pub(crate) use traversal::validate_traversal;
pub use traversal::{MatrixTraversal, TraversalLayout, dense_for_each_entry};
pub use vectors::{
    DotProduct, DotSlice, ElemDivAssign, L2Norm, ScaleAssign, ScaledAddAssign, ScaledSubSlice,
    SubScalarAssign, SumEntries, VectorOwned, VectorView, VectorViewMut,
};

pub use weighted_sums::{WeightedColumnSumsInto, WeightedColumnSumsKernel};
