//! `nalgebra` sparse backend (feature `nalgebra`).
//!
//! Implements the vector traits on [`nalgebra::DVector`] and the operator,
//! statistics, and sparse-column traits on [`nalgebra_sparse::CscMatrix`]. The
//! Serial products delegate to `spmm_csc_dense`. Transpose products can also
//! split CSC columns across Rayon workers without materializing a transpose. Column statistics and
//! borrowed column access use the CSC arrays via [`CscMatrix::csc_data`],
//! treating absent entries as zero.

use super::{ClosedAddAssign, ClosedMulAssign, nalgebra, nalgebra_sparse};

use nalgebra::DVector;
use nalgebra_sparse::CscMatrix;
use nalgebra_sparse::ops::Op;
use nalgebra_sparse::ops::serial::spmm_csc_dense;

crate::row_normalization::sparse!(CscMatrix<F>);

use crate::SparseColumnRef;
use crate::traits::{
    ColumnStats, MatTransposeVec, MatTransposeVecInto, MatTransposeVecScaledInto, MatVec,
    MatVecInto, MatVecScaledInto, MatrixShape, RawColumns, Scalar, SparseColumns,
};

// --- operator traits on CscMatrix<F> -----------------------------------------

impl<F> MatrixShape for CscMatrix<F> {
    fn nrows(&self) -> usize {
        CscMatrix::nrows(self)
    }

    fn ncols(&self) -> usize {
        CscMatrix::ncols(self)
    }
}

impl<F: Scalar> SparseColumns<F> for CscMatrix<F> {
    fn sparse_column(&self, j: usize) -> (&[usize], &[F]) {
        assert!(j < self.ncols(), "column index out of bounds");
        let (col_offsets, row_indices, values) = self.csc_data();
        let start = col_offsets[j];
        let end = col_offsets[j + 1];
        (&row_indices[start..end], &values[start..end])
    }
}

impl<F: Scalar> RawColumns<F> for CscMatrix<F> {
    type Column<'a>
        = SparseColumnRef<'a, F>
    where
        Self: 'a;

    fn raw_column(&self, j: usize) -> Self::Column<'_> {
        let (rows, values) = self.sparse_column(j);
        SparseColumnRef::new(rows, values, self.nrows())
    }

    #[cfg(feature = "parallel")]
    fn shared_columns<'a>(&'a self) -> Option<impl RawColumns<F> + Sync + 'a>
    where
        F: Send + Sync + 'a,
    {
        Some(self)
    }
}

impl<F> MatVec<DVector<F>> for CscMatrix<F>
where
    F: Scalar
        + crate::execution::ParallelData
        + nalgebra::Scalar
        + ClosedAddAssign
        + ClosedMulAssign,
{
    fn matvec(&self, x: &DVector<F>) -> Result<DVector<F>, Self::Error> {
        let mut out = DVector::zeros(self.nrows());
        self.matvec_into(x, &mut out)?;
        Ok(out)
    }
}

impl<F> MatTransposeVec<DVector<F>> for CscMatrix<F>
where
    F: Scalar
        + crate::execution::ParallelData
        + nalgebra::Scalar
        + ClosedAddAssign
        + ClosedMulAssign,
{
    fn mat_transpose_vec(&self, x: &DVector<F>) -> Result<DVector<F>, Self::Error> {
        let mut out = DVector::zeros(self.ncols());
        self.mat_transpose_vec_into(x, &mut out)?;
        Ok(out)
    }
}

impl<F> MatVecInto<DVector<F>> for CscMatrix<F>
where
    F: Scalar
        + crate::execution::ParallelData
        + nalgebra::Scalar
        + ClosedAddAssign
        + ClosedMulAssign,
{
    fn matvec_into(&self, x: &DVector<F>, out: &mut DVector<F>) -> Result<(), Self::Error> {
        self.matvec_scaled_into(F::one(), x, F::zero(), out)
    }
}

impl<F> MatVecScaledInto<DVector<F>, DVector<F>, F> for CscMatrix<F>
where
    F: Scalar
        + crate::execution::ParallelData
        + nalgebra::Scalar
        + ClosedAddAssign
        + ClosedMulAssign,
{
    fn matvec_scaled_into(
        &self,
        alpha: F,
        x: &DVector<F>,
        beta: F,
        out: &mut DVector<F>,
    ) -> Result<(), Self::Error> {
        assert_eq!(
            self.ncols(),
            x.len(),
            "matvec_scaled_into: dimension mismatch"
        );
        assert_eq!(
            self.nrows(),
            out.len(),
            "matvec_scaled_into: output dimension mismatch"
        );
        if alpha == F::zero() {
            crate::traits::scale_output(beta, out);
            return Ok(());
        }
        #[cfg(feature = "parallel")]
        if try_parallel_scatter(self.csc_data(), alpha, x, beta, out) {
            return Ok(());
        }
        // The backend multiplies old output by beta, so zero beta alone retains NaNs.
        if beta == F::zero() {
            out.fill(F::zero());
        }
        spmm_csc_dense(
            beta,
            out.as_view_mut(),
            alpha,
            Op::NoOp(self),
            Op::NoOp(x.as_view()),
        );
        Ok(())
    }
}

impl<F> MatTransposeVecInto<DVector<F>> for CscMatrix<F>
where
    F: Scalar
        + crate::execution::ParallelData
        + nalgebra::Scalar
        + ClosedAddAssign
        + ClosedMulAssign,
{
    fn mat_transpose_vec_into(
        &self,
        x: &DVector<F>,
        out: &mut DVector<F>,
    ) -> Result<(), Self::Error> {
        self.mat_transpose_vec_scaled_into(F::one(), x, F::zero(), out)
    }
}

#[cfg(feature = "parallel")]
pub(super) fn try_parallel_scatter<F: Scalar + Send + Sync>(
    (offsets, indices, values): (&[usize], &[usize], &[F]),
    alpha: F,
    x: &DVector<F>,
    beta: F,
    out: &mut DVector<F>,
) -> bool {
    // nalgebra pre-scales its zeroed destination, so an untouched entry
    // starts at negative zero for this beta.
    if beta == F::zero() && beta.is_sign_negative() {
        return false;
    }
    crate::sparse_scatter::try_product(
        |j| offsets[j],
        |j| {
            let range = offsets[j]..offsets[j + 1];
            indices[range.clone()]
                .iter()
                .copied()
                .zip(values[range].iter().copied())
        },
        alpha,
        x.as_slice(),
        beta,
        out.as_mut_slice(),
        |coefficient| move |value| (alpha * value) * coefficient,
    )
}

impl<F> MatTransposeVecScaledInto<DVector<F>, DVector<F>, F> for CscMatrix<F>
where
    F: Scalar
        + crate::execution::ParallelData
        + nalgebra::Scalar
        + ClosedAddAssign
        + ClosedMulAssign,
{
    fn mat_transpose_vec_scaled_into(
        &self,
        alpha: F,
        x: &DVector<F>,
        beta: F,
        out: &mut DVector<F>,
    ) -> Result<(), Self::Error> {
        assert_eq!(
            self.nrows(),
            x.len(),
            "mat_transpose_vec_scaled_into: dimension mismatch"
        );
        assert_eq!(
            self.ncols(),
            out.len(),
            "mat_transpose_vec_scaled_into: output dimension mismatch"
        );
        if alpha == F::zero() {
            crate::traits::scale_output(beta, out);
            return Ok(());
        }
        #[cfg(feature = "parallel")]
        if super::csr::try_parallel_product(self.csc_data(), alpha, x, beta, out) {
            return Ok(());
        }
        // The backend multiplies old output by beta, so zero beta alone retains NaNs.
        if beta == F::zero() {
            out.fill(F::zero());
        }
        spmm_csc_dense(
            beta,
            out.as_view_mut(),
            alpha,
            Op::Transpose(self),
            Op::NoOp(x.as_view()),
        );
        Ok(())
    }
}

// --- column statistics over the CSC arrays ------------------------------------

impl<F: Scalar + nalgebra::Scalar + crate::execution::ParallelData> ColumnStats<F>
    for CscMatrix<F>
{
    #[cfg(feature = "parallel")]
    fn normalization_stats_with_execution(
        &self,
        spec: crate::ColumnNormalization,
        execution: &crate::Execution,
    ) -> Result<crate::ColumnNormalizationStats<F>, Self::Error> {
        crate::csc_stats::fit_ranges::<_, F, false>(self, spec, execution, self.nnz())
    }

    crate::csc_stats::methods!(false);
}

impl<F> crate::MatrixErrorType for CscMatrix<F> {
    type Error = std::convert::Infallible;
}

impl<F: Scalar + crate::execution::ParallelData> crate::MaterializeDense<F> for CscMatrix<F> {
    fn materialize_normalized_into<O: crate::MatrixWrite<F> + ?Sized>(
        &self,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
    ) -> Result<(), Self::Error> {
        crate::materialize::sparse(self, true, true, centers, scales, out, |outer, visit| {
            let (indices, values) = self.sparse_column(outer);
            for (&index, &value) in indices.iter().zip(values) {
                visit(index, value);
            }
        });
        Ok(())
    }
}

impl<F: Scalar + crate::execution::ParallelData> crate::SubmatrixKernel<F> for CscMatrix<F> {
    crate::submatrix_weighted::in_memory_gram!(self, self);

    fn submatrix_matvec_into<
        X: crate::VectorView<F> + ?Sized,
        Y: crate::VectorViewMut<F> + ?Sized,
    >(
        &self,
        rows: std::ops::Range<usize>,
        columns: std::ops::Range<usize>,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        alpha: F,
        x: &X,
        beta: F,
        out: &mut Y,
    ) -> Result<(), Self::Error> {
        crate::submatrix_kernels::sparse_product(
            self,
            rows,
            columns,
            true,
            |outer| {
                let (indices, values) = crate::SparseColumns::sparse_column(self, outer);
                indices.iter().copied().zip(values.iter().copied())
            },
            centers,
            scales,
            false,
            alpha,
            x,
            beta,
            out,
        );
        Ok(())
    }
    fn submatrix_transpose_into<
        X: crate::VectorView<F> + ?Sized,
        Y: crate::VectorViewMut<F> + ?Sized,
    >(
        &self,
        rows: std::ops::Range<usize>,
        columns: std::ops::Range<usize>,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        alpha: F,
        x: &X,
        beta: F,
        out: &mut Y,
    ) -> Result<(), Self::Error> {
        crate::submatrix_kernels::sparse_product(
            self,
            rows,
            columns,
            true,
            |outer| {
                let (indices, values) = crate::SparseColumns::sparse_column(self, outer);
                indices.iter().copied().zip(values.iter().copied())
            },
            centers,
            scales,
            true,
            alpha,
            x,
            beta,
            out,
        );
        Ok(())
    }
    fn materialize_submatrix_into<O: crate::MatrixWrite<F> + ?Sized>(
        &self,
        rows: std::ops::Range<usize>,
        columns: std::ops::Range<usize>,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
    ) -> Result<(), Self::Error> {
        crate::submatrix_kernels::sparse_materialize(
            self,
            rows,
            columns,
            true,
            |outer, f| {
                let (indices, values) = crate::SparseColumns::sparse_column(self, outer);
                for (&i, &v) in indices.iter().zip(values) {
                    f(i, v);
                }
            },
            centers,
            scales,
            out,
        );
        Ok(())
    }
}

crate::indexed_rows_kernels::sparse_source!(
    CscMatrix<F>,
    true,
    crate::SparseColumns::sparse_column
);

crate::normalization::pipeline::sparse_source!(
    CscMatrix<F>,
    true,
    crate::SparseColumns::sparse_column
);
