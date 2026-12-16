use super::{faer, faer_traits};
use crate::{MatMatInto, MatTransposeMatInto, MatrixRead, MatrixWrite, Scalar};
use faer::prelude::Reborrow;
use faer::sparse::{
    SparseColMat, SparseColMatMut, SparseColMatRef, SparseRowMat, SparseRowMatMut, SparseRowMatRef,
};
use faer::{Accum, Mat, MatMut, MatRef, Par};

fn dense_parallelism(_execution: &crate::Execution) -> Par {
    #[cfg(feature = "parallel")]
    if !_execution.is_serial() {
        return Par::rayon(0);
    }
    Par::Seq
}

macro_rules! dense {
    ($matrix:ty) => {
        impl<F: Scalar> MatrixRead<F> for $matrix {
            fn get(&self, row: usize, column: usize) -> F {
                self[(row, column)]
            }
        }
        dense_product!(
            $matrix,
            MatMatInto,
            matmat_into,
            matmat_normalized_into,
            matmat_with_execution,
            matmat_normalized_with_execution,
            normalized,
            false
        );
        dense_product!(
            $matrix,
            MatTransposeMatInto,
            mat_transpose_mat_into,
            mat_transpose_mat_normalized_into,
            mat_transpose_mat_with_execution,
            mat_transpose_mat_normalized_with_execution,
            transpose_normalized,
            true
        );
    };
}

macro_rules! dense_product {
    ($matrix:ty, $trait:ident, $product:ident, $normalized:ident, $configured:ident,
     $configured_normalized:ident, $helper:ident, $transpose:expr) => {
        impl<F: Scalar + crate::execution::ParallelData + faer_traits::ComplexField> $trait<F>
            for $matrix
        {
            fn $product<R, O>(&self, rhs: &R, out: &mut O) -> Result<(), Self::Error>
            where
                R: MatrixRead<F> + ?Sized,
                O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
            {
                self.$configured(rhs, out, &crate::Execution::default())
            }
            fn $configured<R, O>(
                &self,
                rhs: &R,
                out: &mut O,
                execution: &crate::Execution,
            ) -> Result<(), Self::Error>
            where
                R: MatrixRead<F> + ?Sized,
                O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
            {
                native(self, rhs, out, $transpose, execution);
                Ok(())
            }
            fn $normalized<R, O>(
                &self,
                rhs: &R,
                centers: Option<&[F]>,
                scales: Option<&[F]>,
                out: &mut O,
            ) -> Result<(), Self::Error>
            where
                R: MatrixRead<F> + ?Sized,
                O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
            {
                self.$configured_normalized(rhs, centers, scales, out, &crate::Execution::default())
            }
            fn $configured_normalized<R, O>(
                &self,
                rhs: &R,
                centers: Option<&[F]>,
                scales: Option<&[F]>,
                out: &mut O,
                execution: &crate::Execution,
            ) -> Result<(), Self::Error>
            where
                R: MatrixRead<F> + ?Sized,
                O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
            {
                if let Some(centers) = centers {
                    crate::matmat::dense::centered(
                        &self.as_ref().as_dyn_stride(),
                        rhs,
                        centers,
                        scales,
                        out,
                        $transpose,
                        execution,
                    );
                    Ok(())
                } else {
                    crate::matmat::$helper(self, rhs, centers, scales, out, execution)
                }
            }
        }
    };
}
dense!(Mat<F>);
dense!(MatRef<'_, F>);
dense!(MatMut<'_, F>);

fn native<F, M, R, O>(
    matrix: &M,
    rhs: &R,
    out: &mut O,
    transpose: bool,
    execution: &crate::Execution,
) where
    F: Scalar + faer_traits::ComplexField,
    M: MatrixRead<F> + ?Sized,
    R: MatrixRead<F> + ?Sized,
    O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
{
    let parallelism = dense_parallelism(execution);
    crate::matmat::dense::native(
        matrix,
        rhs,
        out,
        transpose,
        |left: &Mat<F>, right: &Mat<F>, output: &mut Mat<F>, (rows, depth, responses), first| {
            faer::linalg::matmul::matmul(
                output.as_mut().submatrix_mut(0, 0, rows, responses),
                if first { Accum::Replace } else { Accum::Add },
                left.as_ref().submatrix(0, 0, rows, depth),
                right.as_ref().submatrix(0, 0, depth, responses),
                F::one(),
                parallelism,
            );
        },
    );
}

// The supported faer releases run sparse-dense products serially.
macro_rules! csc {
    ($matrix:ty) => {
        impl<F: Scalar + faer_traits::ComplexField> MatMatInto<F> for $matrix {
            fn matmat_into<R, O>(&self, rhs: &R, out: &mut O) -> Result<(), Self::Error>
            where
                R: MatrixRead<F> + ?Sized,
                O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
            {
                crate::matmat::validate(self, rhs, out, false);
                crate::matmat::sparse_panels(
                    rhs,
                    out,
                    |input: &Mat<F>, output: &mut Mat<F>, width| {
                        faer::sparse::linalg::matmul::sparse_dense_matmul(
                            output.as_mut().subcols_mut(0, width),
                            Accum::Replace,
                            self.rb(),
                            input.as_ref().subcols(0, width),
                            F::one(),
                            Par::Seq,
                        );
                    },
                );
                Ok(())
            }
        }
        impl<F: Scalar + faer_traits::ComplexField> MatTransposeMatInto<F> for $matrix {
            fn mat_transpose_mat_into<R, O>(&self, rhs: &R, out: &mut O) -> Result<(), Self::Error>
            where
                R: MatrixRead<F> + ?Sized,
                O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
            {
                crate::matmat::validate(self, rhs, out, true);
                crate::matmat::sparse_panels(
                    rhs,
                    out,
                    |input: &Mat<F>, output: &mut Mat<F>, width| {
                        super::transpose::multiply_transpose_mat(
                            self.rb(),
                            input.as_ref().subcols(0, width),
                            output.as_mut().subcols_mut(0, width),
                            Par::Seq,
                        );
                    },
                );
                Ok(())
            }
        }
    };
}
csc!(SparseColMat<usize, F>);
csc!(SparseColMatRef<'_, usize, F>);
csc!(SparseColMatMut<'_, usize, F>);

macro_rules! csr {
    ($matrix:ty) => {
        impl<F: Scalar + faer_traits::ComplexField> MatMatInto<F> for $matrix {
            fn matmat_into<R, O>(&self, rhs: &R, out: &mut O) -> Result<(), Self::Error>
            where
                R: MatrixRead<F> + ?Sized,
                O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
            {
                crate::matmat::validate(self, rhs, out, false);
                crate::matmat::sparse_panels(
                    rhs,
                    out,
                    |input: &Mat<F>, output: &mut Mat<F>, width| {
                        super::transpose::multiply_csr_mat(
                            self.rb(),
                            input.as_ref().subcols(0, width),
                            output.as_mut().subcols_mut(0, width),
                            Par::Seq,
                        );
                    },
                );
                Ok(())
            }
        }
        impl<F: Scalar + faer_traits::ComplexField> MatTransposeMatInto<F> for $matrix {
            fn mat_transpose_mat_into<R, O>(&self, rhs: &R, out: &mut O) -> Result<(), Self::Error>
            where
                R: MatrixRead<F> + ?Sized,
                O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
            {
                crate::matmat::validate(self, rhs, out, true);
                crate::matmat::sparse_panels(
                    rhs,
                    out,
                    |input: &Mat<F>, output: &mut Mat<F>, width| {
                        faer::sparse::linalg::matmul::sparse_dense_matmul(
                            output.as_mut().subcols_mut(0, width),
                            Accum::Replace,
                            self.rb().transpose(),
                            input.as_ref().subcols(0, width),
                            F::one(),
                            Par::Seq,
                        );
                    },
                );
                Ok(())
            }
        }
    };
}
csr!(SparseRowMat<usize, F>);
csr!(SparseRowMatRef<'_, usize, F>);
csr!(SparseRowMatMut<'_, usize, F>);
