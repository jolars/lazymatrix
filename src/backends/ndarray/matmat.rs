use super::ndarray;
use crate::{MatMatInto, MatTransposeMatInto, MatrixRead, MatrixWrite, Scalar};
use ndarray::{Array2, ArrayBase, Data, Ix2, s};

impl<F: Scalar, S: Data<Elem = F>> MatrixRead<F> for ArrayBase<S, Ix2> {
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
        visit(&self.view());
    }
}

macro_rules! products {
    ($trait:ident, $product:ident, $configured_raw:ident, $normalized:ident, $configured:ident, $helper:ident, $transpose:expr) => {
        impl<F: Scalar + crate::execution::ParallelData + 'static, S: Data<Elem = F>> $trait<F>
            for ArrayBase<S, Ix2>
        {
            fn $product<R, O>(&self, rhs: &R, out: &mut O) -> Result<(), Self::Error>
            where
                R: MatrixRead<F> + ?Sized,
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
                let execution = if super::BLAS {
                    &crate::Execution::serial()
                } else {
                    execution
                };
                crate::matmat::dense::native(
                    self,
                    rhs,
                    out,
                    $transpose,
                    execution,
                    || self.view(),
                    |left: &Array2<F>,
                     right: &Array2<F>,
                     output: &mut Array2<F>,
                     (rows, depth, responses),
                     first| {
                        ndarray::linalg::general_mat_mul(
                            F::one(),
                            &left.slice(s![..rows, ..depth]),
                            &right.slice(s![..depth, ..responses]),
                            if first { F::zero() } else { F::one() },
                            &mut output.slice_mut(s![..rows, ..responses]),
                        );
                    },
                );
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
                self.$configured(rhs, centers, scales, out, &crate::Execution::default())
            }
            fn $configured<R, O>(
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
                        &self.view(),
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
products!(
    MatMatInto,
    matmat_into,
    matmat_with_execution,
    matmat_normalized_into,
    matmat_normalized_with_execution,
    normalized,
    false
);
products!(
    MatTransposeMatInto,
    mat_transpose_mat_into,
    mat_transpose_mat_with_execution,
    mat_transpose_mat_normalized_into,
    mat_transpose_mat_normalized_with_execution,
    transpose_normalized,
    true
);
