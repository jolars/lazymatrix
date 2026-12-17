//! Products, column statistics, and borrowed raw rows for faer CSR matrices and views.
//!
//! CSC storage does not provide contiguous rows:
//!
//! ```compile_fail
//! # #[cfg(all(feature = "faer_v0_22", not(any(feature = "faer_v0_23", feature = "faer_v0_24"))))]
//! # use faer_0_22 as faer;
//! # #[cfg(all(feature = "faer_v0_23", not(feature = "faer_v0_24")))]
//! # use faer_0_23 as faer;
//! use lazymatrix::SparseRows;
//! fn needs_rows<M: SparseRows<f64>>() {}
//! needs_rows::<faer::sparse::SparseColMat<usize, f64>>();
//! ```
//!
//! Other index widths cannot provide borrowed `usize` slices:
//!
//! ```compile_fail
//! # #[cfg(all(feature = "faer_v0_22", not(any(feature = "faer_v0_23", feature = "faer_v0_24"))))]
//! # use faer_0_22 as faer;
//! # #[cfg(all(feature = "faer_v0_23", not(feature = "faer_v0_24")))]
//! # use faer_0_23 as faer;
//! use lazymatrix::SparseRows;
//! fn needs_rows<M: SparseRows<f64>>() {}
//! needs_rows::<faer::sparse::SparseRowMat<u32, f64>>();
//! ```

use super::faer;

use faer::prelude::Reborrow;
use faer::sparse::{SparseRowMat, SparseRowMatMut, SparseRowMatRef};

use crate::{MatrixShape, Scalar, SparseRows};

impl<F> MatrixShape for SparseRowMat<usize, F> {
    fn nrows(&self) -> usize {
        self.symbolic().nrows()
    }

    fn ncols(&self) -> usize {
        self.symbolic().ncols()
    }
}

impl<F> MatrixShape for SparseRowMatRef<'_, usize, F> {
    fn nrows(&self) -> usize {
        self.symbolic().nrows()
    }

    fn ncols(&self) -> usize {
        self.symbolic().ncols()
    }
}

impl<F> MatrixShape for SparseRowMatMut<'_, usize, F> {
    fn nrows(&self) -> usize {
        self.symbolic().nrows()
    }

    fn ncols(&self) -> usize {
        self.symbolic().ncols()
    }
}

impl<F: Scalar> SparseRows<F> for SparseRowMatRef<'_, usize, F> {
    fn sparse_row(&self, i: usize) -> (&[usize], &[F]) {
        assert!(i < self.nrows(), "row index out of bounds");
        // A row can reserve more capacity than it actually stores.
        let range = self.row_range(i);
        (&self.col_idx()[range.clone()], &self.val()[range])
    }
}

impl<F: Scalar> SparseRows<F> for SparseRowMat<usize, F> {
    fn sparse_row(&self, i: usize) -> (&[usize], &[F]) {
        assert!(i < self.nrows(), "row index out of bounds");
        let range = self.row_range(i);
        (&self.col_idx()[range.clone()], &self.val()[range])
    }
}

impl<F: Scalar> SparseRows<F> for SparseRowMatMut<'_, usize, F> {
    fn sparse_row(&self, i: usize) -> (&[usize], &[F]) {
        assert!(i < self.nrows(), "row index out of bounds");
        let view = self.rb();
        let range = view.row_range(i);
        (&view.col_idx()[range.clone()], &view.val()[range])
    }
}

impl<F> crate::MatrixErrorType for SparseRowMat<usize, F> {
    type Error = std::convert::Infallible;
}

impl<F: Scalar + crate::execution::ParallelData> crate::MaterializeDense<F>
    for SparseRowMat<usize, F>
{
    fn materialize_normalized_into<O: crate::MatrixWrite<F> + ?Sized>(
        &self,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
    ) -> Result<(), Self::Error> {
        crate::materialize::sparse(self, false, false, centers, scales, out, |outer, visit| {
            let (indices, values) = self.sparse_row(outer);
            for (&index, &value) in indices.iter().zip(values) {
                visit(index, value);
            }
        });
        Ok(())
    }
}

impl<F> crate::MatrixErrorType for SparseRowMatRef<'_, usize, F> {
    type Error = std::convert::Infallible;
}

impl<F: Scalar + crate::execution::ParallelData> crate::MaterializeDense<F>
    for SparseRowMatRef<'_, usize, F>
{
    fn materialize_normalized_into<O: crate::MatrixWrite<F> + ?Sized>(
        &self,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
    ) -> Result<(), Self::Error> {
        crate::materialize::sparse(self, false, false, centers, scales, out, |outer, visit| {
            let (indices, values) = self.sparse_row(outer);
            for (&index, &value) in indices.iter().zip(values) {
                visit(index, value);
            }
        });
        Ok(())
    }
}

impl<F> crate::MatrixErrorType for SparseRowMatMut<'_, usize, F> {
    type Error = std::convert::Infallible;
}

impl<F: Scalar + crate::execution::ParallelData> crate::MaterializeDense<F>
    for SparseRowMatMut<'_, usize, F>
{
    fn materialize_normalized_into<O: crate::MatrixWrite<F> + ?Sized>(
        &self,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
    ) -> Result<(), Self::Error> {
        crate::materialize::sparse(self, false, false, centers, scales, out, |outer, visit| {
            let (indices, values) = self.sparse_row(outer);
            for (&index, &value) in indices.iter().zip(values) {
                visit(index, value);
            }
        });
        Ok(())
    }
}

macro_rules! impl_products {
    ($matrix:ty) => {
        impl<F: Scalar + crate::execution::ParallelData + super::faer_traits::ComplexField>
            crate::MatVec<faer::Col<F>> for $matrix
        {
            fn matvec(&self, x: &faer::Col<F>) -> Result<faer::Col<F>, Self::Error> {
                let mut out = faer::Col::zeros(self.nrows());
                crate::MatVecInto::matvec_into(self, x, &mut out)?;
                Ok(out)
            }
        }
        impl<F: Scalar + crate::execution::ParallelData + super::faer_traits::ComplexField>
            crate::MatTransposeVec<faer::Col<F>> for $matrix
        {
            fn mat_transpose_vec(&self, x: &faer::Col<F>) -> Result<faer::Col<F>, Self::Error> {
                let mut out = faer::Col::zeros(self.ncols());
                crate::MatTransposeVecInto::mat_transpose_vec_into(self, x, &mut out)?;
                Ok(out)
            }
        }
        impl<F: Scalar + crate::execution::ParallelData + super::faer_traits::ComplexField>
            crate::MatVecInto<faer::Col<F>> for $matrix
        {
            fn matvec_into(
                &self,
                x: &faer::Col<F>,
                out: &mut faer::Col<F>,
            ) -> Result<(), Self::Error> {
                crate::MatVecScaledInto::matvec_scaled_into(self, F::one(), x, F::zero(), out)
            }
        }
        impl<F: Scalar + crate::execution::ParallelData + super::faer_traits::ComplexField>
            crate::MatTransposeVecInto<faer::Col<F>> for $matrix
        {
            fn mat_transpose_vec_into(
                &self,
                x: &faer::Col<F>,
                out: &mut faer::Col<F>,
            ) -> Result<(), Self::Error> {
                crate::MatTransposeVecScaledInto::mat_transpose_vec_scaled_into(
                    self,
                    F::one(),
                    x,
                    F::zero(),
                    out,
                )
            }
        }
        impl<F: Scalar + crate::execution::ParallelData + super::faer_traits::ComplexField>
            crate::MatVecScaledInto<faer::Col<F>, faer::Col<F>, F> for $matrix
        {
            fn matvec_scaled_into(
                &self,
                alpha: F,
                x: &faer::Col<F>,
                beta: F,
                out: &mut faer::Col<F>,
            ) -> Result<(), Self::Error> {
                assert_eq!(
                    x.nrows(),
                    self.ncols(),
                    "matvec_scaled_into: dimension mismatch"
                );
                assert_eq!(
                    out.nrows(),
                    self.nrows(),
                    "matvec_scaled_into: output dimension mismatch"
                );
                if alpha == F::zero() {
                    crate::traits::scale_output(beta, out);
                    return Ok(());
                }
                #[cfg(feature = "parallel")]
                if try_parallel_forward(self.rb(), alpha, x, beta, out) {
                    return Ok(());
                }
                let accumulation = if beta == F::zero() {
                    faer::Accum::Replace
                } else {
                    crate::traits::scale_output(beta, out);
                    faer::Accum::Add
                };
                super::transpose::multiply_csr(
                    self.rb(),
                    x,
                    out,
                    alpha,
                    accumulation,
                    faer::Par::Seq,
                );
                Ok(())
            }
        }
        impl<F: Scalar + crate::execution::ParallelData + super::faer_traits::ComplexField>
            crate::MatTransposeVecScaledInto<faer::Col<F>, faer::Col<F>, F> for $matrix
        {
            fn mat_transpose_vec_scaled_into(
                &self,
                alpha: F,
                x: &faer::Col<F>,
                beta: F,
                out: &mut faer::Col<F>,
            ) -> Result<(), Self::Error> {
                assert_eq!(
                    x.nrows(),
                    self.nrows(),
                    "mat_transpose_vec_scaled_into: dimension mismatch"
                );
                assert_eq!(
                    out.nrows(),
                    self.ncols(),
                    "mat_transpose_vec_scaled_into: output dimension mismatch"
                );
                if alpha == F::zero() {
                    crate::traits::scale_output(beta, out);
                    return Ok(());
                }
                #[cfg(feature = "parallel")]
                if super::sparse::try_parallel_scatter(self.rb().transpose(), alpha, x, beta, out) {
                    return Ok(());
                }
                let accumulation = if beta == F::zero() {
                    faer::Accum::Replace
                } else {
                    crate::traits::scale_output(beta, out);
                    faer::Accum::Add
                };
                faer::sparse::linalg::matmul::sparse_dense_matmul(
                    out.as_mat_mut(),
                    accumulation,
                    self.rb().transpose(),
                    x.as_mat(),
                    alpha,
                    faer::Par::Seq,
                );
                Ok(())
            }
        }
    };
}

#[cfg(feature = "parallel")]
pub(super) fn try_parallel_forward<F: Scalar + Send + Sync>(
    matrix: SparseRowMatRef<'_, usize, F>,
    alpha: F,
    x: &faer::Col<F>,
    beta: F,
    out: &mut faer::Col<F>,
) -> bool {
    let symbolic = matrix.symbolic();
    let Some(workers) = crate::execution::vector_workers(symbolic.compute_nnz(), symbolic.nrows())
    else {
        return false;
    };

    // Compressed pointers already count stored entries. For uncompressed
    // rows, build the work offsets from occupied entries and skip capacity.
    let occupied_offsets;
    let offsets = if let Some(counts) = symbolic.row_nnz() {
        let mut offsets = Vec::with_capacity(symbolic.nrows() + 1);
        offsets.push(0usize);
        for &count in counts {
            offsets.push(offsets.last().unwrap() + count);
        }
        occupied_offsets = offsets;
        &occupied_offsets
    } else {
        symbolic.row_ptr()
    };
    let input = x.as_ref().try_as_col_major().unwrap().as_slice();
    let columns = matrix.col_idx();
    let values = matrix.val();
    let cost = |j: usize| offsets[j].saturating_add(j);
    let write = |i, out: &mut F| {
        let range = matrix.row_range(i);
        // Keep faer's reduction order, including repeated stored column indices.
        let dot = columns[range.clone()]
            .iter()
            .zip(&values[range])
            .fold(F::zero(), |sum, (&col, &value)| sum + input[col] * value);
        let product = alpha * dot;
        *out = if beta == F::zero() {
            product
        } else if beta == F::one() {
            *out + product
        } else {
            beta * *out + product
        };
    };
    crate::execution::for_each_weighted_output(
        out.try_as_col_major_mut().unwrap().as_slice_mut(),
        0,
        workers,
        &cost,
        &write,
    );
    true
}

impl_products!(SparseRowMat<usize, F>);
impl_products!(SparseRowMatRef<'_, usize, F>);
impl_products!(SparseRowMatMut<'_, usize, F>);
macro_rules! impl_stats {
    ($matrix:ty) => {
        crate::csr_stats::impl_column_stats!($matrix, self, self.symbolic().compute_nnz(), i, {
            let symbolic = self.symbolic();
            symbolic.row_nnz().is_none().then(|| symbolic.row_ptr()[i])
        });
    };
}
impl_stats!(SparseRowMat<usize, F>);
impl_stats!(SparseRowMatRef<'_, usize, F>);
impl_stats!(SparseRowMatMut<'_, usize, F>);

impl<F: Scalar + crate::execution::ParallelData> crate::SubmatrixKernel<F>
    for SparseRowMat<usize, F>
{
    crate::submatrix_weighted::in_memory_gram!(self, self.rb());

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
        let data = self.rb();
        crate::submatrix_kernels::sparse_product(
            self,
            rows,
            columns,
            false,
            |outer| {
                let (indices, values) = crate::SparseRows::sparse_row(&data, outer);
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
        let data = self.rb();
        crate::submatrix_kernels::sparse_product(
            self,
            rows,
            columns,
            false,
            |outer| {
                let (indices, values) = crate::SparseRows::sparse_row(&data, outer);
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

impl<F: Scalar + crate::execution::ParallelData> crate::SubmatrixKernel<F>
    for SparseRowMatRef<'_, usize, F>
{
    crate::submatrix_weighted::in_memory_gram!(self, self.rb());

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
        let data = self.rb();
        crate::submatrix_kernels::sparse_product(
            self,
            rows,
            columns,
            false,
            |outer| {
                let (indices, values) = crate::SparseRows::sparse_row(&data, outer);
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
        let data = self.rb();
        crate::submatrix_kernels::sparse_product(
            self,
            rows,
            columns,
            false,
            |outer| {
                let (indices, values) = crate::SparseRows::sparse_row(&data, outer);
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

impl<F: Scalar + crate::execution::ParallelData> crate::SubmatrixKernel<F>
    for SparseRowMatMut<'_, usize, F>
{
    crate::submatrix_weighted::in_memory_gram!(self, self.rb());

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
        let data = self.rb();
        crate::submatrix_kernels::sparse_product(
            self,
            rows,
            columns,
            false,
            |outer| {
                let (indices, values) = crate::SparseRows::sparse_row(&data, outer);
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
        let data = self.rb();
        crate::submatrix_kernels::sparse_product(
            self,
            rows,
            columns,
            false,
            |outer| {
                let (indices, values) = crate::SparseRows::sparse_row(&data, outer);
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

crate::indexed_rows_kernels::sparse_source!(SparseRowMat<usize, F>, false, crate::SparseRows::sparse_row);

crate::row_normalization::sparse!(SparseRowMat<usize, F>, self, self.rb(), data, data.symbolic().compute_nnz(), |i| crate::SparseRows::sparse_row(&data, i));
crate::row_normalization::sparse!(
    SparseRowMatRef<'_, usize, F>,
    self,
    self.rb(),
    data,
    data.symbolic().compute_nnz(),
    |i| { crate::SparseRows::sparse_row(&data, i) }
);
crate::row_normalization::sparse!(
    SparseRowMatMut<'_, usize, F>,
    self,
    self.rb(),
    data,
    data.symbolic().compute_nnz(),
    |i| { crate::SparseRows::sparse_row(&data, i) }
);

crate::indexed_rows_kernels::sparse_source!(
    SparseRowMatRef<'_, usize, F>,
    false,
    crate::SparseRows::sparse_row
);

crate::indexed_rows_kernels::sparse_source!(
    SparseRowMatMut<'_, usize, F>,
    false,
    crate::SparseRows::sparse_row
);

crate::normalization::pipeline::sparse_source!(SparseRowMat<usize, F>, false, crate::SparseRows::sparse_row);

crate::normalization::pipeline::sparse_source!(
    SparseRowMatRef<'_, usize, F>,
    false,
    crate::SparseRows::sparse_row
);

crate::normalization::pipeline::sparse_source!(
    SparseRowMatMut<'_, usize, F>,
    false,
    crate::SparseRows::sparse_row
);
