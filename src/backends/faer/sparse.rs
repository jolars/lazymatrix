//! `faer` sparse backend (feature `faer`).
//!
//! Implements the vector traits on [`faer::Col`] and the operator,
//! statistics, and sparse-column traits on owned CSC matrices and their borrowed
//! immutable and mutable views. Matrix–vector products delegate to faer's sparse
//! multiplication routines without materializing a transposed matrix. Column
//! borrowing takes O(1) time and exposes only occupied storage, preserving its
//! order and duplicates. Statistics include implicit zeros and combine duplicate
//! cells before computing nonlinear reductions.
//!
//! Means, standard deviations, extrema, and norms take O(nnz + ncols) time and
//! allocate only their output for sorted, unique columns. Columns with unsorted
//! or repeated row indices use O(k log k) time and O(k) workspace to combine k
//! stored entries per active column. Quantiles sort one working column at a time.

use super::{faer, faer_traits};

use faer::prelude::Reborrow;
use faer::sparse::linalg::matmul::sparse_dense_matmul;
use faer::sparse::{SparseColMat, SparseColMatMut, SparseColMatRef};
use faer::{Accum, Col, Par};

use crate::SparseColumnRef;
use crate::traits::{
    ColumnStats, MatTransposeVec, MatTransposeVecInto, MatTransposeVecScaledInto, MatVec,
    MatVecInto, MatVecScaledInto, MatrixShape, RawColumns, Scalar, SparseColumns,
};

macro_rules! impl_storage {
    ($matrix:ty) => {
        impl<F> MatrixShape for $matrix {
            fn nrows(&self) -> usize {
                self.symbolic().nrows()
            }

            fn ncols(&self) -> usize {
                self.symbolic().ncols()
            }
        }

        impl<F: Scalar> SparseColumns<F> for $matrix {
            fn sparse_column(&self, j: usize) -> (&[usize], &[F]) {
                assert!(j < self.ncols(), "column index out of bounds");
                // A column can reserve more capacity than it actually stores.
                let matrix = self.rb();
                let range = matrix.col_range(j);
                (&matrix.row_idx()[range.clone()], &matrix.val()[range])
            }
        }

        impl<F: Scalar> RawColumns<F> for $matrix {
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
                Some(self.rb())
            }
        }
    };
}

macro_rules! impl_products {
    ($matrix:ty) => {
        impl<F> MatVec<Col<F>> for $matrix
        where
            F: Scalar + crate::execution::ParallelData + faer_traits::ComplexField,
        {
            fn matvec(&self, x: &Col<F>) -> Result<Col<F>, Self::Error> {
                let mut y = Col::<F>::zeros(self.nrows());
                self.matvec_into(x, &mut y)?;
                Ok(y)
            }
        }

        impl<F> MatTransposeVec<Col<F>> for $matrix
        where
            F: Scalar + crate::execution::ParallelData + faer_traits::ComplexField,
        {
            fn mat_transpose_vec(&self, x: &Col<F>) -> Result<Col<F>, Self::Error> {
                let mut y = Col::<F>::zeros(self.ncols());
                self.mat_transpose_vec_into(x, &mut y)?;
                Ok(y)
            }
        }

        impl<F> MatVecInto<Col<F>> for $matrix
        where
            F: Scalar + crate::execution::ParallelData + faer_traits::ComplexField,
        {
            fn matvec_into(&self, x: &Col<F>, out: &mut Col<F>) -> Result<(), Self::Error> {
                self.matvec_scaled_into(F::one(), x, F::zero(), out)
            }
        }

        impl<F> MatVecScaledInto<Col<F>, Col<F>, F> for $matrix
        where
            F: Scalar + crate::execution::ParallelData + faer_traits::ComplexField,
        {
            fn matvec_scaled_into(
                &self,
                alpha: F,
                x: &Col<F>,
                beta: F,
                out: &mut Col<F>,
            ) -> Result<(), Self::Error> {
                assert_eq!(
                    self.ncols(),
                    x.nrows(),
                    "matvec_scaled_into: dimension mismatch"
                );
                assert_eq!(
                    self.nrows(),
                    out.nrows(),
                    "matvec_scaled_into: output dimension mismatch"
                );
                if alpha == F::zero() {
                    crate::traits::scale_output(beta, out);
                    return Ok(());
                }
                #[cfg(feature = "parallel")]
                if try_parallel_scatter(self.rb(), alpha, x, beta, out) {
                    return Ok(());
                }
                let accumulation = if beta == F::zero() {
                    Accum::Replace
                } else {
                    crate::traits::scale_output(beta, out);
                    Accum::Add
                };
                sparse_dense_matmul(
                    out.as_mat_mut(),
                    accumulation,
                    self.rb(),
                    x.as_mat(),
                    alpha,
                    Par::Seq,
                );
                Ok(())
            }
        }

        impl<F> MatTransposeVecInto<Col<F>> for $matrix
        where
            F: Scalar + crate::execution::ParallelData + faer_traits::ComplexField,
        {
            fn mat_transpose_vec_into(
                &self,
                x: &Col<F>,
                out: &mut Col<F>,
            ) -> Result<(), Self::Error> {
                self.mat_transpose_vec_scaled_into(F::one(), x, F::zero(), out)
            }
        }

        impl<F> MatTransposeVecScaledInto<Col<F>, Col<F>, F> for $matrix
        where
            F: Scalar + crate::execution::ParallelData + faer_traits::ComplexField,
        {
            fn mat_transpose_vec_scaled_into(
                &self,
                alpha: F,
                x: &Col<F>,
                beta: F,
                out: &mut Col<F>,
            ) -> Result<(), Self::Error> {
                assert_eq!(
                    self.nrows(),
                    x.nrows(),
                    "mat_transpose_vec_scaled_into: dimension mismatch"
                );
                assert_eq!(
                    self.ncols(),
                    out.nrows(),
                    "mat_transpose_vec_scaled_into: output dimension mismatch"
                );
                if alpha == F::zero() {
                    crate::traits::scale_output(beta, out);
                    return Ok(());
                }
                #[cfg(feature = "parallel")]
                if super::csr::try_parallel_forward(self.rb().transpose(), alpha, x, beta, out) {
                    return Ok(());
                }
                let accumulation = if beta == F::zero() {
                    Accum::Replace
                } else {
                    crate::traits::scale_output(beta, out);
                    Accum::Add
                };
                super::transpose::multiply(self.rb(), x, out, alpha, accumulation, Par::Seq);
                Ok(())
            }
        }
    };
}

#[cfg(feature = "parallel")]
pub(super) fn try_parallel_scatter<F: Scalar + Send + Sync>(
    matrix: SparseColMatRef<'_, usize, F>,
    alpha: F,
    x: &Col<F>,
    beta: F,
    out: &mut Col<F>,
) -> bool {
    let symbolic = matrix.symbolic();
    // Compressed pointers count live entries and can balance the work in O(log n)
    // per split. Keep the native path for columns with spare capacity.
    if symbolic.col_nnz().is_some() {
        return false;
    }
    let offsets = symbolic.col_ptr();
    let indices = matrix.row_idx();
    let values = matrix.val();
    crate::sparse_scatter::try_product(
        |j| offsets[j],
        |j| {
            let range = matrix.col_range(j);
            indices[range.clone()]
                .iter()
                .copied()
                .zip(values[range].iter().copied())
        },
        alpha,
        x.as_ref().try_as_col_major().unwrap().as_slice(),
        beta,
        out.try_as_col_major_mut().unwrap().as_slice_mut(),
        |coefficient| {
            let coefficient = coefficient * alpha;
            move |value| value * coefficient
        },
    )
}

// --- column statistics over the CSC arrays ------------------------------------

macro_rules! impl_column_stats {
    ($matrix:ty) => {
        impl<F: Scalar + crate::execution::ParallelData> ColumnStats<F> for $matrix {
            #[cfg(feature = "parallel")]
            fn normalization_stats_with_execution(
                &self,
                spec: crate::ColumnNormalization,
                execution: &crate::Execution,
            ) -> Result<crate::ColumnNormalizationStats<F>, Self::Error> {
                crate::csc_stats::fit_ranges::<_, F, true>(
                    &self.rb(),
                    spec,
                    execution,
                    self.symbolic().compute_nnz(),
                )
            }

            crate::csc_stats::methods!(true);
        }
    };
}

macro_rules! impl_materialization {
    ($matrix:ty) => {
        impl<F> crate::MatrixErrorType for $matrix {
            type Error = std::convert::Infallible;
        }

        impl<F: Scalar + crate::execution::ParallelData> crate::MaterializeDense<F> for $matrix {
            fn materialize_normalized_into<O: crate::MatrixWrite<F> + ?Sized>(
                &self,
                centers: Option<&[F]>,
                scales: Option<&[F]>,
                out: &mut O,
            ) -> Result<(), Self::Error> {
                crate::materialize::sparse(
                    self,
                    true,
                    false,
                    centers,
                    scales,
                    out,
                    |outer, visit| {
                        let (indices, values) = self.sparse_column(outer);
                        for (&index, &value) in indices.iter().zip(values) {
                            visit(index, value);
                        }
                    },
                );
                Ok(())
            }
        }

        impl<F: Scalar + crate::execution::ParallelData> crate::SubmatrixKernel<F> for $matrix {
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
                    true,
                    |outer| {
                        let (indices, values) = crate::SparseColumns::sparse_column(&data, outer);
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
                    true,
                    |outer| {
                        let (indices, values) = crate::SparseColumns::sparse_column(&data, outer);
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
    };
}

macro_rules! impl_csc {
    ($matrix:ty) => {
        impl_storage!($matrix);
        impl_products!($matrix);
        impl_column_stats!($matrix);
        impl_materialization!($matrix);
    };
}

impl_csc!(SparseColMat<usize, F>);
impl_csc!(SparseColMatRef<'_, usize, F>);
impl_csc!(SparseColMatMut<'_, usize, F>);

crate::row_normalization::sparse!(SparseColMat<usize, F>);
crate::row_normalization::sparse!(SparseColMatRef<'_, usize, F>);
crate::row_normalization::sparse!(SparseColMatMut<'_, usize, F>);

crate::indexed_rows_kernels::sparse_source!(SparseColMat<usize, F>, true, crate::SparseColumns::sparse_column);

crate::indexed_rows_kernels::sparse_source!(
    SparseColMatRef<'_, usize, F>,
    true,
    crate::SparseColumns::sparse_column
);

crate::indexed_rows_kernels::sparse_source!(
    SparseColMatMut<'_, usize, F>,
    true,
    crate::SparseColumns::sparse_column
);

crate::normalization::pipeline::sparse_source!(SparseColMat<usize, F>, true, crate::SparseColumns::sparse_column);

crate::normalization::pipeline::sparse_source!(
    SparseColMatRef<'_, usize, F>,
    true,
    crate::SparseColumns::sparse_column
);

crate::normalization::pipeline::sparse_source!(
    SparseColMatMut<'_, usize, F>,
    true,
    crate::SparseColumns::sparse_column
);
