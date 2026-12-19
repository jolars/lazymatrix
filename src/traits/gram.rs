use super::{MatrixErrorType, MatrixShape, Scalar, VectorView};

/// Writable dense matrix storage, including strided mutable views.
///
/// Each call replaces one entry in O(1) time. Implementations must not depend
/// on the previous value. This capability does not require contiguous storage.
pub trait MatrixWrite<F: Scalar>: MatrixShape {
    /// Replace the entry at `(row, column)`.
    fn set(&mut self, row: usize, column: usize, value: F);

    /// Identify the preferred write orientation when the storage exposes one.
    #[doc(hidden)]
    fn write_rows_first(&self) -> Option<bool> {
        None
    }

    /// Borrow a forward writable row (true) or column (false). Support
    /// must be uniform across all lanes of the requested orientation.
    #[doc(hidden)]
    fn contiguous_entries_mut(&mut self, _rows_first: bool, _outer: usize) -> Option<&mut [F]> {
        None
    }

    /// Run a visitor on disjoint mutable rows or columns, once per lane.
    /// Return false without writing when parallel access is unavailable.
    #[doc(hidden)]
    #[cfg(feature = "parallel")]
    fn try_parallel_lanes(
        &mut self,
        _rows_first: bool,
        _visit: &(dyn Fn(usize, &mut dyn super::VectorViewMut<F>) + Sync),
    ) -> bool
    where
        F: Send + Sync,
    {
        false
    }
}

/// Weighted Gram product `out = Aᵀ diag(weights) A`.
///
/// Overwrites the entire symmetric `ncols × ncols` output, including both
/// triangles. Weights may be signed, zero, or nonfinite. Empty sums are zero.
/// Temporary workspace is internal; reusing output does not imply that the
/// implementation allocates no scratch storage.
///
/// Dense ndarray, faer, and nalgebra kernels use bounded panels and
/// O(nrows × ncols²) work.
/// CSC kernels use O(ncols) workspace without centering, or O(nrows + ncols)
/// with centering. For sorted, unique columns and finite arithmetic, their
/// work is O(nrows + ncols * nnz + ncols²) without centering and at most
/// O(nrows + ncols * nnz * log(nrows + 1) + ncols²) with centering.
/// Centered CSC inputs with enough stored entries instead use bounded panels
/// and O(nrows * ncols²) work to avoid repeated sparse range queries.
/// Noncanonical columns or nonfinite arithmetic can require O(nrows) scratch
/// and O(nrows * ncols² + ncols * nnz) work. Output always occupies O(ncols²).
/// CSR kernels scan borrowed rows into fixed-size panels. Workspace is bounded,
/// and arithmetic costs O(nrows × ncols²). They do not convert storage.
///
/// Row normalization and column-only chains require [`super::MatrixTraversal`];
/// mixed and row-only chains require [`super::MatrixRead`] and
/// [`MatrixErrorType`]. They apply every stage before multiplication, including
/// on implicit zeros, using two logical panels and one accumulator, each at
/// most 32 by 32. Arithmetic costs O(nrows × ncols²), with source panels read
/// again for each column-panel pair. Sparse coalescing and chunk decoding add
/// their own bounded workspace; chunk buffers may include outer shards.
///
/// With `parallel`, Rayon can compute independent output tiles for large
/// products on dense faer, nalgebra, and ndarray matrices, CSC from faer,
/// nalgebra, and sprs, and CSR through faer, nalgebra, or `SprsCsr`. In-memory
/// [`crate::ColumnSelection`] and [`crate::Submatrix`] views can use the same
/// tile scheduler. The parallel implementations require `Send + Sync` for
/// scalars shared with Rayon. Parallel products copy the row weights once.
/// A matching ndarray BLAS feature leaves native Gram threading to the BLAS
/// provider. Traversal-based Gram products run serially.
///
/// # Errors
///
/// Returns the matrix's operational error. After an error, output may be
/// partially overwritten and must not be used as a product result.
///
/// # Panics
///
/// Panics before writing unless weights have length `nrows` and output has
/// shape `(ncols, ncols)`.
pub trait WeightedGramInto<F: Scalar>: MatrixShape + MatrixErrorType {
    fn weighted_gram_into<W, O>(&self, weights: &W, out: &mut O) -> Result<(), Self::Error>
    where
        W: VectorView<F> + ?Sized,
        O: MatrixWrite<F> + ?Sized;

    /// Apply [`Self::weighted_gram_into`] with a caller's execution settings.
    /// Serial implementations can use the default.
    fn weighted_gram_with_execution<W, O>(
        &self,
        weights: &W,
        out: &mut O,
        execution: &crate::Execution,
    ) -> Result<(), Self::Error>
    where
        W: VectorView<F> + ?Sized,
        O: MatrixWrite<F> + ?Sized,
    {
        crate::execution::with_serial_scope(execution, || self.weighted_gram_into(weights, out))
    }
}

/// Backend kernel for a weighted Gram product with explicit normalization.
///
/// Computes the product for logical entries `(X[i,j] - centers[j]) / scales[j]`,
/// using zero centers and unit scales when the corresponding slice is absent.
/// [`LazyMatrix`](crate::LazyMatrix) forwards its parameters to this capability.
/// Backends must center values before accumulating their products: correcting
/// raw cross-products afterward can erase small centered variations.
///
/// The output, weight, and error contracts are those of [`WeightedGramInto`].
/// Negative scales and nonfinite parameters are preserved. No full normalized
/// or weighted design matrix may be materialized.
///
/// # Panics
///
/// In addition to product dimension checks, implementations must reject
/// normalization slices of length other than `ncols` and exact zero scales
/// (including negative zero), before writing output.
pub trait WeightedGramKernel<F: Scalar>: MatrixShape + MatrixErrorType {
    fn weighted_gram_normalized_into<W, O>(
        &self,
        weights: &W,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
    ) -> Result<(), Self::Error>
    where
        W: VectorView<F> + ?Sized,
        O: MatrixWrite<F> + ?Sized;

    /// Apply [`Self::weighted_gram_normalized_into`] with a caller's execution settings.
    /// Serial implementations can use the default.
    fn weighted_gram_normalized_with_execution<W, O>(
        &self,
        weights: &W,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
        _execution: &crate::Execution,
    ) -> Result<(), Self::Error>
    where
        W: VectorView<F> + ?Sized,
        O: MatrixWrite<F> + ?Sized,
    {
        let _simd = _execution.simd().enter();
        self.weighted_gram_normalized_into(weights, centers, scales, out)
    }
}

macro_rules! forward {
    ($wrapper:ty, $this:ident, $inner:expr, $default:expr, $execution:ident, $policy:expr) => {
        impl<M: WeightedGramInto<F> + ?Sized, F: Scalar> WeightedGramInto<F> for $wrapper {
            fn weighted_gram_into<W, O>(
                &$this,
                weights: &W,
                out: &mut O,
            ) -> Result<(), Self::Error>
            where
                W: VectorView<F> + ?Sized,
                O: MatrixWrite<F> + ?Sized,
            {
                $inner.weighted_gram_with_execution(weights, out, $default)
            }

            fn weighted_gram_with_execution<W, O>(
                &$this,
                weights: &W,
                out: &mut O,
                $execution: &crate::Execution,
            ) -> Result<(), Self::Error>
            where
                W: VectorView<F> + ?Sized,
                O: MatrixWrite<F> + ?Sized,
            {
                $inner.weighted_gram_with_execution(weights, out, $policy)
            }
        }
        impl<M: WeightedGramKernel<F> + ?Sized, F: Scalar> WeightedGramKernel<F> for $wrapper {
            fn weighted_gram_normalized_into<W, O>(
                &$this,
                weights: &W,
                centers: Option<&[F]>,
                scales: Option<&[F]>,
                out: &mut O,
            ) -> Result<(), Self::Error>
            where
                W: VectorView<F> + ?Sized,
                O: MatrixWrite<F> + ?Sized,
            {
                $inner.weighted_gram_normalized_with_execution(weights, centers, scales, out, $default)
            }

            fn weighted_gram_normalized_with_execution<W, O>(
                &$this,
                weights: &W,
                centers: Option<&[F]>,
                scales: Option<&[F]>,
                out: &mut O,
                $execution: &crate::Execution,
            ) -> Result<(), Self::Error>
            where
                W: VectorView<F> + ?Sized,
                O: MatrixWrite<F> + ?Sized,
            {
                $inner.weighted_gram_normalized_with_execution(weights, centers, scales, out, $policy)
            }
        }
    };
}
forward!(
    &M,
    self,
    **self,
    &crate::Execution::default(),
    execution,
    execution
);
forward!(
    &mut M,
    self,
    **self,
    &crate::Execution::default(),
    execution,
    execution
);
forward!(
    crate::WithExecution<M>,
    self,
    self.inner,
    self.execution(),
    execution,
    &self.execution().restrict(execution)
);
