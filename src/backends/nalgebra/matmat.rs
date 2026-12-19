use super::{ClosedAddAssign, ClosedMulAssign, nalgebra, nalgebra_sparse};
use crate::{MatMatInto, MatTransposeMatInto, MatrixRead, MatrixWrite, Scalar};
use nalgebra::{DMatrix, Dim, Matrix, RawStorage};
use nalgebra_sparse::ops::{
    Op,
    serial::{spmm_csc_dense, spmm_csr_dense},
};
use nalgebra_sparse::{CscMatrix, CsrMatrix};

impl<F, R, C, S> MatrixRead<F> for Matrix<F, R, C, S>
where
    F: Scalar + nalgebra::Scalar,
    R: Dim,
    C: Dim,
    S: RawStorage<F, R, C>,
{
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
        visit(&self.columns(0, self.ncols()));
    }
}

macro_rules! dense {
    ($trait:ident, $product:ident, $configured_raw:ident, $normalized:ident, $configured:ident, $helper:ident, $transpose:expr) => {
        impl<F, R, C, S> $trait<F> for Matrix<F, R, C, S>
        where
            F: Scalar
                + crate::execution::ParallelData
                + nalgebra::Scalar
                + ClosedAddAssign
                + ClosedMulAssign,
            R: Dim,
            C: Dim,
            S: RawStorage<F, R, C>,
        {
            fn $product<X, O>(&self, rhs: &X, out: &mut O) -> Result<(), Self::Error>
            where
                X: MatrixRead<F> + ?Sized,
                O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
            {
                self.$configured_raw(rhs, out, &crate::Execution::default())
            }
            fn $configured_raw<X, O>(
                &self,
                rhs: &X,
                out: &mut O,
                execution: &crate::Execution,
            ) -> Result<(), Self::Error>
            where
                X: MatrixRead<F> + ?Sized,
                O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
            {
                crate::matmat::dense::native(
                    self,
                    rhs,
                    out,
                    $transpose,
                    execution,
                    || self.columns(0, self.ncols()),
                    |left: &DMatrix<F>,
                     right: &DMatrix<F>,
                     output: &mut DMatrix<F>,
                     (rows, depth, responses),
                     first| {
                        output.view_mut((0, 0), (rows, responses)).gemm(
                            F::one(),
                            &left.view((0, 0), (rows, depth)),
                            &right.view((0, 0), (depth, responses)),
                            if first { F::zero() } else { F::one() },
                        );
                    },
                );
                Ok(())
            }
            fn $normalized<X, O>(
                &self,
                rhs: &X,
                centers: Option<&[F]>,
                scales: Option<&[F]>,
                out: &mut O,
            ) -> Result<(), Self::Error>
            where
                X: MatrixRead<F> + ?Sized,
                O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
            {
                self.$configured(rhs, centers, scales, out, &crate::Execution::default())
            }
            fn $configured<X, O>(
                &self,
                rhs: &X,
                centers: Option<&[F]>,
                scales: Option<&[F]>,
                out: &mut O,
                execution: &crate::Execution,
            ) -> Result<(), Self::Error>
            where
                X: MatrixRead<F> + ?Sized,
                O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
            {
                if let Some(centers) = centers {
                    crate::matmat::dense::centered(
                        &self.columns(0, self.ncols()),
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
dense!(
    MatMatInto,
    matmat_into,
    matmat_with_execution,
    matmat_normalized_into,
    matmat_normalized_with_execution,
    normalized,
    false
);
dense!(
    MatTransposeMatInto,
    mat_transpose_mat_into,
    mat_transpose_mat_with_execution,
    mat_transpose_mat_normalized_into,
    mat_transpose_mat_normalized_with_execution,
    transpose_normalized,
    true
);

macro_rules! sparse {
    ($matrix:ident, $kernel:ident, $trait:ident, $product:ident, $configured:ident, $storage:ident, $scatter:expr, $op:ident, $transpose:expr) => {
        impl<
            F: Scalar
                + crate::execution::ParallelData
                + nalgebra::Scalar
                + ClosedAddAssign
                + ClosedMulAssign,
        > $trait<F> for $matrix<F>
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
                _execution: &crate::Execution,
            ) -> Result<(), Self::Error>
            where
                R: MatrixRead<F> + ?Sized,
                O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
            {
                crate::matmat::validate(self, rhs, out, $transpose);
                #[cfg(feature = "parallel")]
                {
                    let (offsets, indices, values) = self.$storage();
                    let storage = crate::sparse_batches::Compressed {
                        outer: offsets.len() - 1,
                        offset: |j| offsets[j],
                        indices,
                        values,
                        index: std::convert::identity,
                    };
                    if storage.try_product(rhs, out, $scatter, _execution) {
                        return Ok(());
                    }
                }
                crate::matmat::sparse_panels(
                    rhs,
                    out,
                    |input: &DMatrix<F>, output: &mut DMatrix<F>, width| {
                        let rows = output.nrows();
                        $kernel(
                            F::zero(),
                            output.view_mut((0, 0), (rows, width)),
                            F::one(),
                            Op::$op(self),
                            Op::NoOp(input.columns(0, width)),
                        );
                    },
                );
                Ok(())
            }
        }
    };
}
sparse!(
    CscMatrix,
    spmm_csc_dense,
    MatMatInto,
    matmat_into,
    matmat_with_execution,
    csc_data,
    true,
    NoOp,
    false
);
sparse!(
    CscMatrix,
    spmm_csc_dense,
    MatTransposeMatInto,
    mat_transpose_mat_into,
    mat_transpose_mat_with_execution,
    csc_data,
    false,
    Transpose,
    true
);
sparse!(
    CsrMatrix,
    spmm_csr_dense,
    MatMatInto,
    matmat_into,
    matmat_with_execution,
    csr_data,
    false,
    NoOp,
    false
);
sparse!(
    CsrMatrix,
    spmm_csr_dense,
    MatTransposeMatInto,
    mat_transpose_mat_into,
    mat_transpose_mat_with_execution,
    csr_data,
    true,
    Transpose,
    true
);
