use super::{MatrixErrorType, MatrixShape, Scalar, VectorView, VectorViewMut};

/// Weighted logical-column sums `out[j] = sum_i A[i,j] * weights[i]`.
///
/// Unlike a factored normalized transpose product, implementations center
/// entries before accumulation. This preserves small variations around large
/// offsets when constructing an intercept's weighted Gram cross terms.
/// Signed and nonfinite weights are preserved, including IEEE operations on
/// implicit zeros. Empty sums are zero. Every output entry is overwritten.
///
/// Serial dense ndarray and faer take O(nrows * ncols) work and constant scratch space.
/// Canonical finite CSC inputs take O(nrows + ncols + nnz) work without
/// centering, or O(nrows + ncols + nnz * log(nrows + 1)) with centering.
/// Centered CSC uses O(nrows) scratch. Noncanonical columns or nonfinite
/// arithmetic may require O(nrows * ncols + nnz) work and one working column.
/// No full design matrix is materialized. With `parallel`, eligible dense and
/// CSC reductions with contiguous weights use the active Rayon pool. Sparse
/// workers share the weight range sums and can each use one working column.
///
/// Row normalization and column-only chains use [`super::MatrixTraversal`];
/// mixed and row-only chains use [`super::MatrixRead`] and [`MatrixErrorType`].
/// They apply stages in order before multiplying by weights. Full storage
/// takes one scan with constant scratch space. Sparse storage reads logical
/// panels of at most 32 rows and 32 columns, including transformed implicit
/// zeros. Arithmetic costs O(nrows × ncols), plus source traversal. Sparse
/// coalescing and chunk decoding retain their backend workspace.
///
/// # Errors
///
/// Returns the matrix's operational error. Output may be partial on failure.
///
/// # Panics
///
/// Panics before writing unless weights have length `nrows` and output has
/// length `ncols`.
pub trait WeightedColumnSumsInto<F: Scalar>: MatrixShape + MatrixErrorType {
    fn weighted_column_sums_into<W, O>(&self, weights: &W, out: &mut O) -> Result<(), Self::Error>
    where
        W: VectorView<F> + ?Sized,
        O: VectorViewMut<F> + ?Sized;
}

/// Backend weighted-column sums with explicit normalization.
///
/// Accumulate `((X[i,j] - centers[j]) / scales[j]) * weights[i]`, applying
/// subtraction and division only when the corresponding slice is present.
/// [`LazyMatrix`](crate::LazyMatrix) forwards its normalization here.
/// The output and error contracts are those of [`WeightedColumnSumsInto`].
///
/// # Panics
///
/// In addition to product dimensions, validate normalization slice lengths and
/// reject exact zero scales, including negative zero, before writing output.
pub trait WeightedColumnSumsKernel<F: Scalar>: MatrixShape + MatrixErrorType {
    fn weighted_column_sums_normalized_into<W, O>(
        &self,
        weights: &W,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
    ) -> Result<(), Self::Error>
    where
        W: VectorView<F> + ?Sized,
        O: VectorViewMut<F> + ?Sized;
}

macro_rules! forward {
    ($wrapper:ty, $this:ident, $inner:expr, $execution:expr) => {
        impl<M: WeightedColumnSumsInto<F> + ?Sized, F: Scalar> WeightedColumnSumsInto<F> for $wrapper {
            fn weighted_column_sums_into<W, O>(&$this, weights: &W, out: &mut O) -> Result<(), Self::Error>
            where
                W: VectorView<F> + ?Sized,
                O: VectorViewMut<F> + ?Sized,
            {
                crate::execution::with_serial_scope($execution, || $inner.weighted_column_sums_into(weights, out))
            }
        }

        impl<M: WeightedColumnSumsKernel<F> + ?Sized, F: Scalar> WeightedColumnSumsKernel<F> for $wrapper {
            fn weighted_column_sums_normalized_into<W, O>(
                &$this,
                weights: &W,
                centers: Option<&[F]>,
                scales: Option<&[F]>,
                out: &mut O,
            ) -> Result<(), Self::Error>
            where
                W: VectorView<F> + ?Sized,
                O: VectorViewMut<F> + ?Sized,
            {
                crate::execution::with_serial_scope($execution, || $inner.weighted_column_sums_normalized_into(weights, centers, scales, out))
            }
        }
    };
}
forward!(&M, self, **self, &crate::Execution::default());
forward!(&mut M, self, **self, &crate::Execution::default());
forward!(crate::WithExecution<M>, self, self.inner, self.execution());
