//! Dense faer backend, including arbitrary-stride immutable matrix views.

use super::faer;

use faer::{Col, ColMut, ColRef, Mat, MatMut, MatRef};

use crate::backends::support::{collect_columns, max_or_nan, min_or_nan, range_or_nan};
use crate::traits::{
    ColumnStats, MatTransposeVec, MatTransposeVecInto, MatTransposeVecScaledInto, MatVec,
    MatVecInto, MatVecScaledInto, MatrixShape, RawColumn, RawColumns, Scalar, VectorView,
    VectorViewMut,
};

impl<F: Scalar> VectorView<F> for Col<F> {
    fn len(&self) -> usize {
        self.nrows()
    }

    fn get(&self, index: usize) -> F {
        self[index]
    }

    fn contiguous_values(&self) -> Option<&[F]> {
        self.as_ref()
            .try_as_col_major()
            .map(|column| column.as_slice())
    }
}

impl<F: Scalar> VectorViewMut<F> for Col<F> {
    fn set(&mut self, index: usize, value: F) {
        self[index] = value;
    }
}

impl<F: Scalar> VectorView<F> for ColRef<'_, F> {
    fn len(&self) -> usize {
        self.nrows()
    }

    fn get(&self, index: usize) -> F {
        self[index]
    }

    fn contiguous_values(&self) -> Option<&[F]> {
        self.try_as_col_major().map(|column| column.as_slice())
    }
}

impl<F: Scalar> VectorView<F> for ColMut<'_, F> {
    fn len(&self) -> usize {
        self.nrows()
    }

    fn get(&self, index: usize) -> F {
        self[index]
    }

    fn contiguous_values(&self) -> Option<&[F]> {
        self.as_ref()
            .try_as_col_major()
            .map(|column| column.as_slice())
    }
}

impl<F: Scalar> VectorViewMut<F> for ColMut<'_, F> {
    fn set(&mut self, index: usize, value: F) {
        self[index] = value;
    }
}

fn column_reduction_values<F>(column: ColRef<'_, F>) -> Option<&[F]> {
    // Single-column reductions can borrow reversed unit-stride storage
    // without changing the logical slices used by paired operations.
    let column = if column.row_stride() == -1 {
        column.reverse_rows()
    } else {
        column
    };
    column.try_as_col_major().map(|column| column.as_slice())
}

impl<F: Scalar> RawColumn<F> for ColRef<'_, F> {
    fn len(&self) -> usize {
        self.nrows()
    }

    fn stored_len(&self) -> usize {
        self.nrows()
    }

    fn is_dense(&self) -> bool {
        true
    }

    fn dense_values(&self) -> Option<&[F]> {
        self.contiguous_values()
    }

    fn raw_sum(&self) -> F {
        if let Some(values) = column_reduction_values(*self) {
            return crate::reductions::sum(values);
        }
        (0..self.nrows()).fold(F::zero(), |sum, row| sum + self[row])
    }

    fn centered_sum_squares(&self, center: F) -> Option<F> {
        column_reduction_values(*self)
            .map(|values| crate::reductions::centered_sum_squares(values, center))
    }

    fn for_each_stored(&self, mut f: impl FnMut(usize, F)) {
        for row in 0..self.nrows() {
            f(row, self[row]);
        }
    }

    fn affine_add_to<V>(&self, raw_multiplier: F, offset: F, destination: &mut V)
    where
        V: VectorViewMut<F> + ?Sized,
    {
        assert_eq!(
            destination.len(),
            self.nrows(),
            "destination length must equal column length"
        );
        for row in 0..self.nrows() {
            destination.set(
                row,
                destination.get(row) + raw_multiplier * self[row] + offset,
            );
        }
    }
}

impl<F> MatrixShape for Mat<F> {
    fn nrows(&self) -> usize {
        Mat::nrows(self)
    }

    fn ncols(&self) -> usize {
        Mat::ncols(self)
    }
}

impl<F> MatrixShape for MatRef<'_, F> {
    fn nrows(&self) -> usize {
        MatRef::nrows(self)
    }

    fn ncols(&self) -> usize {
        MatRef::ncols(self)
    }
}

impl<F: Scalar> RawColumns<F> for Mat<F> {
    type Column<'a>
        = ColRef<'a, F>
    where
        Self: 'a;

    fn raw_column(&self, j: usize) -> Self::Column<'_> {
        assert!(j < self.ncols(), "column index out of bounds");
        self.col(j)
    }

    #[cfg(feature = "parallel")]
    fn shared_columns<'a>(&'a self) -> Option<impl RawColumns<F> + Sync + 'a>
    where
        F: Send + Sync + 'a,
    {
        Some(self.as_ref().as_dyn_stride())
    }
}

impl<F: Scalar> RawColumns<F> for MatRef<'_, F> {
    type Column<'a>
        = ColRef<'a, F>
    where
        Self: 'a;

    fn raw_column(&self, j: usize) -> Self::Column<'_> {
        assert!(j < self.ncols(), "column index out of bounds");
        (*self).col(j)
    }

    #[cfg(feature = "parallel")]
    fn shared_columns<'a>(&'a self) -> Option<impl RawColumns<F> + Sync + 'a>
    where
        F: Send + Sync + 'a,
    {
        Some(self.as_ref().as_dyn_stride())
    }
}

macro_rules! impl_dense_ops {
    ($matrix:ty) => {
        impl<F: Scalar> MatVec<Col<F>> for $matrix {
            fn matvec(&self, x: &Col<F>) -> Result<Col<F>, Self::Error> {
                let mut out = Col::from_fn(self.nrows(), |_| F::zero());
                self.matvec_into(x, &mut out)?;
                Ok(out)
            }

            fn matvec_normalized<N: Scalar>(
                &self,
                x: &Col<F>,
                centers: Option<&[N]>,
                scales: Option<&[N]>,
            ) -> Result<Col<F>, Self::Error>
            where
                Col<F>: Clone
                    + crate::ElemDivAssign<N>
                    + crate::DotSlice<N>
                    + crate::SubScalarAssign<N>,
            {
                let mut out = Col::from_fn(self.nrows(), |_| F::zero());
                self.matvec_normalized_into(x, centers, scales, &mut out)?;
                Ok(out)
            }
        }

        impl<F: Scalar + crate::execution::ParallelData> MatTransposeVec<Col<F>> for $matrix {
            fn mat_transpose_vec(&self, x: &Col<F>) -> Result<Col<F>, Self::Error> {
                let mut out = Col::from_fn(self.ncols(), |_| F::zero());
                self.mat_transpose_vec_into(x, &mut out)?;
                Ok(out)
            }

            fn mat_transpose_vec_normalized<N: Scalar>(
                &self,
                x: &Col<F>,
                centers: Option<&[N]>,
                scales: Option<&[N]>,
            ) -> Result<Col<F>, Self::Error>
            where
                Col<F>: crate::SumEntries<N> + crate::ScaledSubSlice<N> + crate::ElemDivAssign<N>,
            {
                let mut out = Col::from_fn(self.ncols(), |_| F::zero());
                self.mat_transpose_vec_normalized_into(x, centers, scales, &mut out)?;
                Ok(out)
            }
        }

        impl<F: Scalar> MatVecScaledInto<Col<F>, Col<F>, F> for $matrix {
            fn matvec_scaled_into(
                &self,
                alpha: F,
                x: &Col<F>,
                beta: F,
                out: &mut Col<F>,
            ) -> Result<(), Self::Error> {
                crate::dense_products::raw_matvec(
                    (self.nrows(), self.ncols()),
                    |i, j| self[(i, j)],
                    self.row_stride().unsigned_abs() <= self.col_stride().unsigned_abs(),
                    alpha,
                    x,
                    beta,
                    out,
                );
                Ok(())
            }

            fn try_matvec_scaled_normalized_into(
                &self,
                alpha: F,
                x: &Col<F>,
                beta: F,
                centers: Option<&[F]>,
                scales: Option<&[F]>,
                out: &mut Col<F>,
            ) -> Option<Result<(), Self::Error>> {
                let centers = centers?;
                crate::dense_products::matvec(
                    (self.nrows(), self.ncols()),
                    |i, j| self[(i, j)],
                    self.row_stride().unsigned_abs() <= self.col_stride().unsigned_abs(),
                    centers,
                    scales,
                    alpha,
                    x,
                    beta,
                    out,
                );
                Some(Ok(()))
            }
        }
        impl<F: Scalar + crate::execution::ParallelData>
            MatTransposeVecScaledInto<Col<F>, Col<F>, F> for $matrix
        {
            fn mat_transpose_vec_scaled_into(
                &self,
                alpha: F,
                x: &Col<F>,
                beta: F,
                out: &mut Col<F>,
            ) -> Result<(), Self::Error> {
                #[cfg(feature = "parallel")]
                if try_parallel_transpose(
                    self.as_ref().as_dyn_stride(),
                    alpha,
                    x,
                    beta,
                    None::<&[F]>,
                    None,
                    out,
                ) {
                    return Ok(());
                }
                crate::dense_products::raw_matvec(
                    (self.ncols(), self.nrows()),
                    |i, j| self[(j, i)],
                    self.col_stride().unsigned_abs() <= self.row_stride().unsigned_abs(),
                    alpha,
                    x,
                    beta,
                    out,
                );
                Ok(())
            }

            fn try_mat_transpose_vec_scaled_normalized_into(
                &self,
                alpha: F,
                x: &Col<F>,
                beta: F,
                centers: Option<&[F]>,
                scales: Option<&[F]>,
                out: &mut Col<F>,
            ) -> Option<Result<(), Self::Error>> {
                let centers = centers?;
                centered_transpose(
                    self.as_ref().as_dyn_stride(),
                    centers,
                    scales,
                    alpha,
                    x,
                    beta,
                    out,
                );
                Some(Ok(()))
            }
        }

        impl<F: Scalar> MatVecInto<Col<F>> for $matrix {
            fn matvec_into(&self, x: &Col<F>, out: &mut Col<F>) -> Result<(), Self::Error> {
                self.matvec_scaled_into(F::one(), x, F::zero(), out)
            }

            fn matvec_normalized_into<N: Scalar>(
                &self,
                x: &Col<F>,
                centers: Option<&[N]>,
                scales: Option<&[N]>,
                out: &mut Col<F>,
            ) -> Result<(), Self::Error>
            where
                Col<F>: Clone + crate::ElemDivAssign<N> + crate::DotSlice<N>,
                Col<F>: crate::SubScalarAssign<N>,
            {
                if let Some(centers) = centers {
                    crate::dense_products::matvec(
                        (self.nrows(), self.ncols()),
                        |i, j| self[(i, j)],
                        self.row_stride().unsigned_abs() <= self.col_stride().unsigned_abs(),
                        centers,
                        scales,
                        F::one(),
                        x,
                        F::zero(),
                        out,
                    );
                    Ok(())
                } else {
                    crate::traits::matvec_normalized_into(self, x, centers, scales, out)
                }
            }
        }

        impl<F: Scalar + crate::execution::ParallelData> MatTransposeVecInto<Col<F>> for $matrix {
            fn mat_transpose_vec_into(
                &self,
                x: &Col<F>,
                out: &mut Col<F>,
            ) -> Result<(), Self::Error> {
                self.mat_transpose_vec_scaled_into(F::one(), x, F::zero(), out)
            }

            fn mat_transpose_vec_normalized_into<N: Scalar>(
                &self,
                x: &Col<F>,
                centers: Option<&[N]>,
                scales: Option<&[N]>,
                out: &mut Col<F>,
            ) -> Result<(), Self::Error>
            where
                Col<F>: crate::SumEntries<N>,
                Col<F>: crate::ScaledSubSlice<N> + crate::ElemDivAssign<N>,
            {
                if let Some(centers) = centers {
                    centered_transpose(
                        self.as_ref().as_dyn_stride(),
                        centers,
                        scales,
                        F::one(),
                        x,
                        F::zero(),
                        out,
                    );
                    Ok(())
                } else {
                    crate::traits::mat_transpose_vec_normalized_into(self, x, centers, scales, out)
                }
            }
        }
    };
}

impl_dense_ops!(Mat<F>);
impl_dense_ops!(MatRef<'_, F>);
impl_dense_ops!(MatMut<'_, F>);

fn centered_transpose<F: Scalar + crate::execution::ParallelData, N: Scalar>(
    matrix: MatRef<'_, F>,
    centers: &[N],
    scales: Option<&[N]>,
    alpha: F,
    x: &Col<F>,
    beta: F,
    out: &mut Col<F>,
) {
    #[cfg(feature = "parallel")]
    if try_parallel_transpose(matrix, alpha, x, beta, Some(centers), scales, out) {
        return;
    }
    crate::dense_products::transpose(
        (matrix.nrows(), matrix.ncols()),
        |i, j| matrix[(i, j)],
        matrix.row_stride().unsigned_abs() <= matrix.col_stride().unsigned_abs(),
        centers,
        scales,
        alpha,
        x,
        beta,
        out,
    );
}

#[cfg(feature = "parallel")]
fn try_parallel_transpose<F: Scalar + Send + Sync, N: Scalar>(
    matrix: MatRef<'_, F>,
    alpha: F,
    x: &Col<F>,
    beta: F,
    centers: Option<&[N]>,
    scales: Option<&[N]>,
    out: &mut Col<F>,
) -> bool {
    matrix.row_stride() == 1
        && crate::dense_products::try_parallel_transpose(
            &matrix,
            alpha,
            x.as_ref().try_as_col_major().unwrap().as_slice(),
            beta,
            centers,
            scales,
            out.try_as_col_major_mut().unwrap().as_slice_mut(),
        )
}

fn means<F>(nrows: usize, ncols: usize, at: impl Fn(usize, usize) -> F) -> Vec<F>
where
    F: Scalar,
{
    collect_columns(ncols, |j| {
        crate::column_stats::entry_mean((0..nrows).map(|i| at(i, j)), nrows)
    })
}

fn sds<F>(nrows: usize, ncols: usize, df: usize, at: impl Fn(usize, usize) -> F) -> Vec<F>
where
    F: Scalar,
{
    let centers = means(nrows, ncols, &at);
    let n = crate::normalization::sd_divisor::<F>(nrows, df);
    collect_columns(ncols, |j| {
        ((0..nrows)
            .map(|i| {
                let deviation = at(i, j) - centers[j];
                deviation * deviation
            })
            .sum::<F>()
            / n)
            .sqrt()
    })
}

macro_rules! impl_dense_stats {
    ($matrix:ty) => {
        impl<F> ColumnStats<F> for $matrix
        where
            F: Scalar + crate::execution::ParallelData,
        {
            #[cfg(feature = "parallel")]
            fn normalization_stats_with_execution(
                &self,
                spec: crate::ColumnNormalization,
                execution: &crate::Execution,
            ) -> Result<crate::ColumnNormalizationStats<F>, Self::Error> {
                let matrix = self.as_ref();
                crate::normalization::parallel::fit_ranges(
                    &matrix,
                    spec,
                    execution,
                    self.nrows().saturating_mul(self.ncols()),
                    |columns| {
                        matrix
                            .subcols(columns.start, columns.len())
                            .normalization_stats(spec)
                    },
                )
            }

            crate::quantiles::buffered_stats_methods!(crate::quantiles::dense_columns);

            fn col_means(&self) -> Result<Vec<F>, Self::Error> {
                Ok(means(self.nrows(), self.ncols(), |i, j| self[(i, j)]))
            }

            fn col_sds(&self, df: usize) -> Result<Vec<F>, Self::Error> {
                Ok(sds(self.nrows(), self.ncols(), df, |i, j| self[(i, j)]))
            }

            fn col_mins(&self) -> Result<Vec<F>, Self::Error> {
                Ok(collect_columns(self.ncols(), |j| {
                    min_or_nan((0..self.nrows()).map(|i| self[(i, j)]))
                }))
            }

            fn col_ranges(&self) -> Result<Vec<F>, Self::Error> {
                Ok(collect_columns(self.ncols(), |j| {
                    range_or_nan((0..self.nrows()).map(|i| self[(i, j)]))
                }))
            }

            fn col_maxabs(&self) -> Result<Vec<F>, Self::Error> {
                Ok(collect_columns(self.ncols(), |j| {
                    max_or_nan((0..self.nrows()).map(|i| self[(i, j)].abs()))
                }))
            }

            fn col_l1(&self) -> Result<Vec<F>, Self::Error> {
                Ok(collect_columns(self.ncols(), |j| {
                    (0..self.nrows()).map(|i| self[(i, j)].abs()).sum()
                }))
            }

            fn col_l2(&self) -> Result<Vec<F>, Self::Error> {
                Ok(collect_columns(self.ncols(), |j| {
                    (0..self.nrows())
                        .map(|i| self[(i, j)] * self[(i, j)])
                        .sum::<F>()
                        .sqrt()
                }))
            }

            fn col_l2_centered(&self, centers: &[F]) -> Result<Vec<F>, Self::Error> {
                assert_eq!(
                    centers.len(),
                    self.ncols(),
                    "col_l2_centered: length mismatch"
                );
                Ok(collect_columns(self.ncols(), |j| {
                    (0..self.nrows())
                        .map(|i| {
                            let value = self[(i, j)] - centers[j];
                            value * value
                        })
                        .sum::<F>()
                        .sqrt()
                }))
            }

            fn col_l1_centered(&self, centers: &[F]) -> Result<Vec<F>, Self::Error> {
                assert_eq!(
                    centers.len(),
                    self.ncols(),
                    "col_l1_centered: length mismatch"
                );
                Ok(collect_columns(self.ncols(), |j| {
                    (0..self.nrows())
                        .map(|i| (self[(i, j)] - centers[j]).abs())
                        .sum()
                }))
            }

            fn col_maxabs_centered(&self, centers: &[F]) -> Result<Vec<F>, Self::Error> {
                assert_eq!(
                    centers.len(),
                    self.ncols(),
                    "col_maxabs_centered: length mismatch"
                );
                Ok(collect_columns(self.ncols(), |j| {
                    max_or_nan((0..self.nrows()).map(|i| (self[(i, j)] - centers[j]).abs()))
                }))
            }
        }
    };
}

impl_dense_stats!(Mat<F>);
impl_dense_stats!(MatRef<'_, F>);
impl_dense_stats!(MatMut<'_, F>);

impl<F> crate::MatrixErrorType for Mat<F> {
    type Error = std::convert::Infallible;
}

impl<F> crate::MatrixErrorType for MatRef<'_, F> {
    type Error = std::convert::Infallible;
}

impl<F> crate::MatrixErrorType for MatMut<'_, F> {
    type Error = std::convert::Infallible;
}
impl<F: Scalar> RawColumns<F> for MatMut<'_, F> {
    type Column<'a>
        = ColRef<'a, F>
    where
        Self: 'a;
    fn raw_column(&self, j: usize) -> Self::Column<'_> {
        self.as_ref().col(j)
    }

    #[cfg(feature = "parallel")]
    fn shared_columns<'a>(&'a self) -> Option<impl RawColumns<F> + Sync + 'a>
    where
        F: Send + Sync + 'a,
    {
        Some(self.as_ref().as_dyn_stride())
    }
}
impl<F: Scalar> crate::MatrixOwned<F> for Mat<F> {
    fn zeros(nrows: usize, ncols: usize) -> Self {
        crate::materialize::validate_allocation::<F>(nrows, ncols);
        Mat::from_fn(nrows, ncols, |_, _| F::zero())
    }
}

impl<F: Scalar> crate::MaterializeDense<F> for Mat<F> {
    fn materialize_normalized_into<O: crate::MatrixWrite<F> + ?Sized>(
        &self,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
    ) -> Result<(), Self::Error> {
        crate::materialize::validate_output(self, out, centers, scales);
        for j in 0..self.ncols() {
            for i in 0..self.nrows() {
                out.set(
                    i,
                    j,
                    crate::materialize::normalized(self[(i, j)], j, centers, scales),
                );
            }
        }
        Ok(())
    }
}

impl<F: Scalar> crate::MaterializeDense<F> for MatRef<'_, F> {
    fn materialize_normalized_into<O: crate::MatrixWrite<F> + ?Sized>(
        &self,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
    ) -> Result<(), Self::Error> {
        crate::materialize::validate_output(self, out, centers, scales);
        for j in 0..self.ncols() {
            for i in 0..self.nrows() {
                out.set(
                    i,
                    j,
                    crate::materialize::normalized(self[(i, j)], j, centers, scales),
                );
            }
        }
        Ok(())
    }
}

impl<F: Scalar> crate::MaterializeDense<F> for MatMut<'_, F> {
    fn materialize_normalized_into<O: crate::MatrixWrite<F> + ?Sized>(
        &self,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
    ) -> Result<(), Self::Error> {
        crate::materialize::validate_output(self, out, centers, scales);
        for j in 0..self.ncols() {
            for i in 0..self.nrows() {
                out.set(
                    i,
                    j,
                    crate::materialize::normalized(self[(i, j)], j, centers, scales),
                );
            }
        }
        Ok(())
    }
}

impl<F: Scalar> crate::DenseNormalize<F> for Mat<F> {
    fn normalize_in_place(&mut self, centers: Option<&[F]>, scales: Option<&[F]>) {
        crate::gram::validate_normalization(self.ncols(), centers, scales);
        for j in 0..self.ncols() {
            for i in 0..self.nrows() {
                self[(i, j)] = crate::materialize::normalized(self[(i, j)], j, centers, scales);
            }
        }
    }
}

impl<F: Scalar> crate::DenseNormalize<F> for MatMut<'_, F> {
    fn normalize_in_place(&mut self, centers: Option<&[F]>, scales: Option<&[F]>) {
        crate::gram::validate_normalization(self.ncols(), centers, scales);
        for j in 0..self.ncols() {
            for i in 0..self.nrows() {
                self[(i, j)] = crate::materialize::normalized(self[(i, j)], j, centers, scales);
            }
        }
    }
}

impl<F: Scalar + crate::execution::ParallelData> crate::SubmatrixKernel<F> for Mat<F> {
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
        let data = self.as_ref().as_dyn_stride();
        crate::submatrix_kernels::dense_product(
            self,
            rows,
            columns,
            |i, j| data[(i, j)],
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
        let data = self.as_ref().as_dyn_stride();
        crate::submatrix_kernels::dense_product(
            self,
            rows,
            columns,
            |i, j| data[(i, j)],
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
        crate::submatrix_kernels::dense_materialize(
            self,
            rows,
            columns,
            |i, j| self[(i, j)],
            centers,
            scales,
            out,
        );
        Ok(())
    }
}

impl<F: Scalar + crate::execution::ParallelData> crate::SubmatrixKernel<F> for MatRef<'_, F> {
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
        let data = self.as_ref().as_dyn_stride();
        crate::submatrix_kernels::dense_product(
            self,
            rows,
            columns,
            |i, j| data[(i, j)],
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
        let data = self.as_ref().as_dyn_stride();
        crate::submatrix_kernels::dense_product(
            self,
            rows,
            columns,
            |i, j| data[(i, j)],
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
        crate::submatrix_kernels::dense_materialize(
            self,
            rows,
            columns,
            |i, j| self[(i, j)],
            centers,
            scales,
            out,
        );
        Ok(())
    }
}

impl<F: Scalar + crate::execution::ParallelData> crate::SubmatrixKernel<F> for MatMut<'_, F> {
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
        let data = self.as_ref().as_dyn_stride();
        crate::submatrix_kernels::dense_product(
            self,
            rows,
            columns,
            |i, j| data[(i, j)],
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
        let data = self.as_ref().as_dyn_stride();
        crate::submatrix_kernels::dense_product(
            self,
            rows,
            columns,
            |i, j| data[(i, j)],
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
        crate::submatrix_kernels::dense_materialize(
            self,
            rows,
            columns,
            |i, j| self[(i, j)],
            centers,
            scales,
            out,
        );
        Ok(())
    }
}

crate::indexed_rows_kernels::dense_source!(Mat<F>);

crate::indexed_rows_kernels::dense_source!(MatRef<'_, F>);

crate::indexed_rows_kernels::dense_source!(MatMut<'_, F>);

crate::normalization::pipeline::dense_source!(Mat<F>);

crate::normalization::pipeline::dense_source!(MatRef<'_, F>);

crate::normalization::pipeline::dense_source!(MatMut<'_, F>);

crate::row_normalization::dense!(Mat<F>);
crate::row_normalization::dense!(MatRef<'_, F>);
crate::row_normalization::dense!(MatMut<'_, F>);
