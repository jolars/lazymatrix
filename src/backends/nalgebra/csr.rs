//! Products, column statistics, and borrowed raw rows for nalgebra-sparse CSR matrices.
//!
//! CSC storage does not provide contiguous rows:
//!
//! ```compile_fail
//! # #[cfg(all(feature = "nalgebra_v0_32", not(any(feature = "nalgebra_v0_33", feature = "nalgebra_v0_34", feature = "nalgebra_v0_35"))))]
//! # use nalgebra_sparse_0_9 as nalgebra_sparse;
//! # #[cfg(all(feature = "nalgebra_v0_33", not(any(feature = "nalgebra_v0_34", feature = "nalgebra_v0_35"))))]
//! # use nalgebra_sparse_0_10 as nalgebra_sparse;
//! # #[cfg(all(feature = "nalgebra_v0_34", not(feature = "nalgebra_v0_35")))]
//! # use nalgebra_sparse_0_11 as nalgebra_sparse;
//! use lazymatrix::SparseRows;
//! fn needs_rows<M: SparseRows<f64>>() {}
//! needs_rows::<nalgebra_sparse::CscMatrix<f64>>();
//! ```

use super::{ClosedAddAssign, ClosedMulAssign, nalgebra, nalgebra_sparse};
use crate::{
    MatTransposeVec, MatTransposeVecInto, MatTransposeVecScaledInto, MatVec, MatVecInto,
    MatVecScaledInto,
};
use nalgebra::DVector;
use nalgebra_sparse::ops::{Op, serial::spmm_csr_dense};

use nalgebra_sparse::CsrMatrix;

crate::row_normalization::sparse!(CsrMatrix<F>, self, self, data, data.nnz(), |i| {
    crate::SparseRows::sparse_row(data, i)
});

use crate::{MatrixShape, Scalar, SparseRows};

impl<F> MatrixShape for CsrMatrix<F> {
    fn nrows(&self) -> usize {
        CsrMatrix::nrows(self)
    }

    fn ncols(&self) -> usize {
        CsrMatrix::ncols(self)
    }
}

impl<F: Scalar> SparseRows<F> for CsrMatrix<F> {
    fn sparse_row(&self, i: usize) -> (&[usize], &[F]) {
        assert!(i < self.nrows(), "row index out of bounds");
        let (offsets, columns, values) = self.csr_data();
        let range = offsets[i]..offsets[i + 1];
        (&columns[range.clone()], &values[range])
    }
}

impl<F> crate::MatrixErrorType for CsrMatrix<F> {
    type Error = std::convert::Infallible;
}

impl<F: Scalar + crate::execution::ParallelData> crate::MaterializeDense<F> for CsrMatrix<F> {
    fn materialize_normalized_into<O: crate::MatrixWrite<F> + ?Sized>(
        &self,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
    ) -> Result<(), Self::Error> {
        crate::materialize::sparse(self, false, true, centers, scales, out, |outer, visit| {
            let (indices, values) = self.sparse_row(outer);
            for (&index, &value) in indices.iter().zip(values) {
                visit(index, value);
            }
        });
        Ok(())
    }
}

impl<F> MatVec<DVector<F>> for CsrMatrix<F>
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

impl<F> MatTransposeVec<DVector<F>> for CsrMatrix<F>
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

impl<F> MatVecInto<DVector<F>> for CsrMatrix<F>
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

impl<F> MatVecScaledInto<DVector<F>, DVector<F>, F> for CsrMatrix<F>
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
        if try_parallel_product(self.csr_data(), alpha, x, beta, out) {
            return Ok(());
        }
        // The backend multiplies old output by beta, so zero beta alone retains NaNs.
        if beta == F::zero() {
            out.fill(F::zero());
        }
        spmm_csr_dense(
            beta,
            out.as_view_mut(),
            alpha,
            Op::NoOp(self),
            Op::NoOp(x.as_view()),
        );
        Ok(())
    }
}

impl<F> MatTransposeVecInto<DVector<F>> for CsrMatrix<F>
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

impl<F> MatTransposeVecScaledInto<DVector<F>, DVector<F>, F> for CsrMatrix<F>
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
        if super::sparse::try_parallel_scatter(self.csr_data(), alpha, x, beta, out) {
            return Ok(());
        }
        // The backend multiplies old output by beta, so zero beta alone retains NaNs.
        if beta == F::zero() {
            out.fill(F::zero());
        }
        spmm_csr_dense(
            beta,
            out.as_view_mut(),
            alpha,
            Op::Transpose(self),
            Op::NoOp(x.as_view()),
        );
        Ok(())
    }
}

#[cfg(feature = "parallel")]
pub(super) fn try_parallel_product<F: Scalar + nalgebra::Scalar + Send + Sync>(
    (offsets, indices, values): (&[usize], &[usize], &[F]),
    alpha: F,
    x: &DVector<F>,
    beta: F,
    out: &mut DVector<F>,
) -> bool {
    let Some(workers) = crate::execution::vector_workers(values.len(), out.len()) else {
        return false;
    };
    let input = x.as_slice();
    let cost = |i: usize| offsets[i].saturating_add(i);
    let write = |i: usize, out: &mut F| {
        let range = offsets[i]..offsets[i + 1];
        // Match nalgebra's serial accumulation and coefficient order.
        let dot = values[range.clone()]
            .iter()
            .zip(&indices[range])
            .fold(F::zero(), |sum, (&value, &col)| sum + value * input[col]);
        let previous = if beta == F::zero() { F::zero() } else { *out };
        *out = beta * previous + alpha * dot;
    };
    crate::execution::for_each_weighted_output(out.as_mut_slice(), 0, workers, &cost, &write);
    true
}

crate::csr_stats::impl_column_stats!(
    CsrMatrix<F>,
    self,
    self.nnz(),
    i,
    Some(self.row_offsets()[i])
);

impl<F: Scalar + crate::execution::ParallelData> crate::SubmatrixKernel<F> for CsrMatrix<F> {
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
            false,
            |outer| {
                let (indices, values) = crate::SparseRows::sparse_row(self, outer);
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
            false,
            |outer| {
                let (indices, values) = crate::SparseRows::sparse_row(self, outer);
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
            false,
            |outer, f| {
                let (indices, values) = crate::SparseRows::sparse_row(self, outer);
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

crate::indexed_rows_kernels::sparse_source!(CsrMatrix<F>, false, crate::SparseRows::sparse_row);

crate::normalization::pipeline::sparse_source!(CsrMatrix<F>, false, crate::SparseRows::sparse_row);
