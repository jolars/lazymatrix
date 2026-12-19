use super::{faer, faer_traits};
use crate::{MatMatInto, MatTransposeMatInto, MatrixRead, MatrixWrite, Scalar};
use faer::prelude::Reborrow;
use faer::sparse::{
    SparseColMat, SparseColMatMut, SparseColMatRef, SparseRowMat, SparseRowMatMut, SparseRowMatRef,
};
use faer::{Accum, Mat, MatMut, MatRef, Par};

macro_rules! dense {
    ($matrix:ty) => {
        impl<F: Scalar> MatrixRead<F> for $matrix {
            fn get(&self, row: usize, column: usize) -> F {
                self[(row, column)]
            }

            fn try_fit_rows(
                &self,
                spec: crate::RowNormalization,
            ) -> Option<crate::RowNormalizationParams<F>>
            where
                F: crate::execution::ParallelData,
            {
                Some(spec.fit(self).unwrap())
            }

            #[cfg(feature = "parallel")]
            fn with_shared_read(&self, visit: &mut dyn FnMut(&(dyn MatrixRead<F> + Sync)))
            where
                F: Send + Sync,
            {
                visit(&self.as_ref().as_dyn_stride());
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
                native(self, rhs, out, $transpose, execution, || {
                    self.as_ref().as_dyn_stride()
                });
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

fn native<F, M, R, O, V>(
    matrix: &M,
    rhs: &R,
    out: &mut O,
    transpose: bool,
    execution: &crate::Execution,
    view: impl FnOnce() -> V,
) where
    F: Scalar + crate::execution::ParallelData + faer_traits::ComplexField,
    M: MatrixRead<F> + ?Sized,
    V: MatrixRead<F> + crate::execution::ParallelData,
    R: MatrixRead<F> + ?Sized,
    O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
{
    crate::matmat::dense::native(
        matrix,
        rhs,
        out,
        transpose,
        execution,
        view,
        |left: &Mat<F>, right: &Mat<F>, output: &mut Mat<F>, (rows, depth, responses), first| {
            faer::linalg::matmul::matmul(
                output.as_mut().submatrix_mut(0, 0, rows, responses),
                if first { Accum::Replace } else { Accum::Add },
                left.as_ref().submatrix(0, 0, rows, depth),
                right.as_ref().submatrix(0, 0, depth, responses),
                F::one(),
                Par::Seq,
            );
        },
    );
}

#[cfg(feature = "parallel")]
fn try_sparse_batches<F, R, O>(
    matrix: SparseColMatRef<'_, usize, F>,
    rhs: &R,
    out: &mut O,
    scatter: bool,
    execution: &crate::Execution,
) -> bool
where
    F: Scalar + Send + Sync,
    R: MatrixRead<F> + ?Sized,
    O: MatrixWrite<F> + ?Sized,
{
    let symbolic = matrix.symbolic();
    if symbolic.col_nnz().is_some() {
        return false;
    }
    crate::sparse_batches::Compressed {
        outer: matrix.ncols(),
        offset: |j| symbolic.col_ptr()[j],
        indices: matrix.row_idx(),
        values: matrix.val(),
        index: std::convert::identity,
    }
    .try_product(rhs, out, scatter, execution)
}

// A CSR matrix borrows its transpose as CSC. Flipping the operation then
// preserves the relationship between the native storage axis and the output.
fn sparse_native<F, R, O>(
    matrix: SparseColMatRef<'_, usize, F>,
    rhs: &R,
    out: &mut O,
    transpose: bool,
    _execution: &crate::Execution,
) where
    F: Scalar + crate::execution::ParallelData + faer_traits::ComplexField,
    R: MatrixRead<F> + ?Sized,
    O: MatrixWrite<F> + ?Sized,
{
    crate::matmat::validate(&matrix, rhs, out, transpose);
    #[cfg(feature = "parallel")]
    if try_sparse_batches(matrix, rhs, out, !transpose, _execution) {
        return;
    }
    crate::matmat::sparse_panels(rhs, out, |input: &Mat<F>, output: &mut Mat<F>, width| {
        let input = input.as_ref().subcols(0, width);
        let output = output.as_mut().subcols_mut(0, width);
        if transpose {
            super::transpose::multiply_transpose_mat(matrix, input, output, Par::Seq);
        } else {
            faer::sparse::linalg::matmul::sparse_dense_matmul(
                output,
                Accum::Replace,
                matrix,
                input,
                F::one(),
                Par::Seq,
            );
        }
    });
}

macro_rules! sparse_product {
    ($matrix:ty, $trait:ident, $product:ident, $configured:ident, $transpose:expr $(, $view:ident)?) => {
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
                sparse_native(self.rb()$(.$view())?, rhs, out, $transpose, execution);
                Ok(())
            }
        }
    };
}

macro_rules! sparse {
    ($matrix:ty, $transpose:expr $(, $view:ident)?) => {
        sparse_product!($matrix, MatMatInto, matmat_into, matmat_with_execution, $transpose $(, $view)?);
        sparse_product!($matrix, MatTransposeMatInto, mat_transpose_mat_into, mat_transpose_mat_with_execution, !$transpose $(, $view)?);
    };
}
sparse!(SparseColMat<usize, F>, false);
sparse!(SparseColMatRef<'_, usize, F>, false);
sparse!(SparseColMatMut<'_, usize, F>, false);
sparse!(SparseRowMat<usize, F>, true, transpose);
sparse!(SparseRowMatRef<'_, usize, F>, true, transpose);
sparse!(SparseRowMatMut<'_, usize, F>, true, transpose);
