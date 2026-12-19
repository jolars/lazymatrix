//! Dense nalgebra backend over owned matrices and immutable matrix views.

use super::nalgebra;

use nalgebra::base::storage::{RawStorage, RawStorageMut};
use nalgebra::{DVector, Dim, Matrix, MatrixView, U1};

use crate::backends::support::{collect_dense_columns, max_or_nan, min_or_nan, range_or_nan};
use crate::traits::{
    ColumnStats, MatTransposeVec, MatTransposeVecInto, MatTransposeVecScaledInto, MatVec,
    MatVecInto, MatVecScaledInto, MatrixShape, RawColumn, RawColumns, Scalar, VectorView,
    VectorViewMut,
};

impl<F, R, C, S> crate::RowStats<F> for Matrix<F, R, C, S>
where
    F: Scalar + crate::execution::ParallelData + nalgebra::Scalar,
    R: Dim,
    C: Dim,
    S: RawStorage<F, R, C>,
{
    crate::row_normalization::dense_stats!(
        self,
        self.columns(0, self.ncols()),
        self.strides().0 == 1,
        column
    );
}

impl<F, R, C, S> crate::RowNormalizationKernel<F> for Matrix<F, R, C, S>
where
    F: Scalar + crate::execution::ParallelData + nalgebra::Scalar,
    R: Dim,
    C: Dim,
    S: RawStorage<F, R, C>,
{
    crate::row_normalization::dense_products!();
}

impl<F, R, C, S> crate::normalization::pipeline::Source<F> for Matrix<F, R, C, S>
where
    F: Scalar + nalgebra::Scalar,
    R: Dim,
    C: Dim,
    S: RawStorage<F, R, C>,
    Self: ColumnStats<F> + crate::MatrixErrorType,
{
    fn traversal_layout(&self) -> crate::TraversalLayout {
        crate::TraversalLayout::Full
    }
    fn contiguous_entries(&self, rows_first: bool, outer: usize) -> Option<&[F]> {
        if rows_first || self.strides().0 != 1 {
            return None;
        }
        let rows = self.nrows();
        if rows == 0 {
            return Some(&[]);
        }
        // SAFETY: The selected column has unit stride and exactly rows
        // initialized elements. Its borrow is tied to the matrix borrow.
        Some(unsafe { std::slice::from_raw_parts(self.column(outer).as_ptr(), rows) })
    }

    #[cfg(feature = "parallel")]
    crate::normalization::pipeline::source::shared_dense!(self, self.columns(0, self.ncols()));
    fn for_each_entry(
        &self,
        rows: std::ops::Range<usize>,
        columns: std::ops::Range<usize>,
        visit: impl FnMut(usize, usize, F),
    ) -> Result<(), Self::Error> {
        self.dense_for_each_entry(rows, columns, visit)
    }
}

impl<F, R, S> VectorView<F> for Matrix<F, R, U1, S>
where
    F: Scalar + nalgebra::Scalar,
    R: Dim,
    S: RawStorage<F, R, U1>,
{
    fn len(&self) -> usize {
        self.nrows()
    }

    fn get(&self, index: usize) -> F {
        self[index]
    }

    fn contiguous_values(&self) -> Option<&[F]> {
        if self.strides().0 == 1 {
            // A single column with unit row stride contains exactly nrows
            // consecutive initialized entries, even in a view with column gaps.
            Some(unsafe { std::slice::from_raw_parts(self.as_ptr(), self.nrows()) })
        } else {
            None
        }
    }
}

impl<F, R, S> VectorViewMut<F> for Matrix<F, R, U1, S>
where
    F: Scalar + nalgebra::Scalar,
    R: Dim,
    S: RawStorageMut<F, R, U1>,
{
    fn set(&mut self, index: usize, value: F) {
        self[index] = value;
    }

    fn contiguous_values_mut(&mut self) -> Option<&mut [F]> {
        if self.strides().0 == 1 {
            let len = self.nrows();
            if len == 0 {
                return Some(&mut []);
            }
            // SAFETY: A unit-stride column contains len initialized,
            // consecutive entries and the mutable storage owns their borrow.
            Some(unsafe { std::slice::from_raw_parts_mut(self.as_mut_ptr(), len) })
        } else {
            None
        }
    }
}

impl<F, R, S> RawColumn<F> for Matrix<F, R, U1, S>
where
    F: Scalar + nalgebra::Scalar,
    R: Dim,
    S: RawStorage<F, R, U1>,
{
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
        if let (Some(column), Some(output)) =
            (self.dense_values(), destination.contiguous_values_mut())
        {
            crate::dense_kernels::affine_add(column, raw_multiplier, offset, output);
            return;
        }
        for row in 0..self.nrows() {
            destination.set(
                row,
                destination.get(row) + raw_multiplier * self[row] + offset,
            );
        }
    }

    fn affine_add_to_checked<V>(&self, raw_multiplier: F, offset: F, destination: &mut V) -> bool
    where
        V: VectorViewMut<F> + ?Sized,
    {
        crate::dense_kernels::affine_add_to_checked::<_, _, _, true>(
            self,
            raw_multiplier,
            offset,
            destination,
        )
    }
}

impl<F, R, C, S> MatrixShape for Matrix<F, R, C, S>
where
    R: Dim,
    C: Dim,
    S: RawStorage<F, R, C>,
{
    fn nrows(&self) -> usize {
        Matrix::nrows(self)
    }

    fn ncols(&self) -> usize {
        Matrix::ncols(self)
    }
}

impl<F, R, C, S> RawColumns<F> for Matrix<F, R, C, S>
where
    F: Scalar + nalgebra::Scalar,
    R: Dim,
    C: Dim,
    S: RawStorage<F, R, C>,
{
    type Column<'a>
        = MatrixView<'a, F, R, U1, S::RStride, S::CStride>
    where
        Self: 'a;

    fn raw_column(&self, j: usize) -> Self::Column<'_> {
        assert!(j < self.ncols(), "column index out of bounds");
        self.column(j)
    }

    #[cfg(feature = "parallel")]
    fn shared_columns<'a>(&'a self) -> Option<impl RawColumns<F> + Sync + 'a>
    where
        F: Send + Sync + 'a,
    {
        Some(self.columns(0, self.ncols()))
    }
}

impl<F, R, C, S> MatVec<DVector<F>> for Matrix<F, R, C, S>
where
    F: Scalar + crate::execution::ParallelData + nalgebra::Scalar,
    R: Dim,
    C: Dim,
    S: RawStorage<F, R, C>,
{
    fn matvec(&self, x: &DVector<F>) -> Result<DVector<F>, Self::Error> {
        let mut out = DVector::zeros(self.nrows());
        self.matvec_into(x, &mut out)?;
        Ok(out)
    }

    fn matvec_normalized<N: Scalar>(
        &self,
        x: &DVector<F>,
        centers: Option<&[N]>,
        scales: Option<&[N]>,
    ) -> Result<DVector<F>, Self::Error>
    where
        DVector<F>:
            Clone + crate::ElemDivAssign<N> + crate::DotSlice<N> + crate::SubScalarAssign<N>,
    {
        let mut out = DVector::zeros(self.nrows());
        self.matvec_normalized_into(x, centers, scales, &mut out)?;
        Ok(out)
    }
}

impl<F, R, C, S> MatTransposeVec<DVector<F>> for Matrix<F, R, C, S>
where
    F: Scalar + crate::execution::ParallelData + nalgebra::Scalar,
    R: Dim,
    C: Dim,
    S: RawStorage<F, R, C>,
{
    fn mat_transpose_vec(&self, x: &DVector<F>) -> Result<DVector<F>, Self::Error> {
        let mut out = DVector::zeros(self.ncols());
        self.mat_transpose_vec_into(x, &mut out)?;
        Ok(out)
    }

    fn mat_transpose_vec_normalized<N: Scalar>(
        &self,
        x: &DVector<F>,
        centers: Option<&[N]>,
        scales: Option<&[N]>,
    ) -> Result<DVector<F>, Self::Error>
    where
        DVector<F>: crate::SumEntries<N> + crate::ScaledSubSlice<N> + crate::ElemDivAssign<N>,
    {
        let mut out = DVector::zeros(self.ncols());
        self.mat_transpose_vec_normalized_into(x, centers, scales, &mut out)?;
        Ok(out)
    }
}

impl<F, R, C, S> MatVecInto<DVector<F>> for Matrix<F, R, C, S>
where
    F: Scalar + crate::execution::ParallelData + nalgebra::Scalar,
    R: Dim,
    C: Dim,
    S: RawStorage<F, R, C>,
{
    fn matvec_into(&self, x: &DVector<F>, out: &mut DVector<F>) -> Result<(), Self::Error> {
        self.matvec_scaled_into(F::one(), x, F::zero(), out)
    }

    fn matvec_normalized_into<N: Scalar>(
        &self,
        x: &DVector<F>,
        centers: Option<&[N]>,
        scales: Option<&[N]>,
        out: &mut DVector<F>,
    ) -> Result<(), Self::Error>
    where
        DVector<F>: Clone + crate::ElemDivAssign<N> + crate::DotSlice<N>,
        DVector<F>: crate::SubScalarAssign<N>,
    {
        if let Some(centers) = centers {
            centered_product(self, false, centers, scales, F::one(), x, F::zero(), out);
            Ok(())
        } else {
            crate::traits::matvec_normalized_into(self, x, centers, scales, out)
        }
    }
}

impl<F, R, C, S> MatVecScaledInto<DVector<F>, DVector<F>, F> for Matrix<F, R, C, S>
where
    F: Scalar + crate::execution::ParallelData + nalgebra::Scalar,
    R: Dim,
    C: Dim,
    S: RawStorage<F, R, C>,
{
    fn matvec_scaled_into(
        &self,
        alpha: F,
        x: &DVector<F>,
        beta: F,
        out: &mut DVector<F>,
    ) -> Result<(), Self::Error> {
        raw_product(self, false, alpha, x, beta, out);
        Ok(())
    }

    fn try_matvec_scaled_normalized_into(
        &self,
        alpha: F,
        x: &DVector<F>,
        beta: F,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut DVector<F>,
    ) -> Option<Result<(), Self::Error>> {
        let centers = centers?;
        centered_product(self, false, centers, scales, alpha, x, beta, out);
        Some(Ok(()))
    }
}

impl<F, R, C, S> MatTransposeVecInto<DVector<F>> for Matrix<F, R, C, S>
where
    F: Scalar + crate::execution::ParallelData + nalgebra::Scalar,
    R: Dim,
    C: Dim,
    S: RawStorage<F, R, C>,
{
    fn mat_transpose_vec_into(
        &self,
        x: &DVector<F>,
        out: &mut DVector<F>,
    ) -> Result<(), Self::Error> {
        self.mat_transpose_vec_scaled_into(F::one(), x, F::zero(), out)
    }

    fn mat_transpose_vec_normalized_into<N: Scalar>(
        &self,
        x: &DVector<F>,
        centers: Option<&[N]>,
        scales: Option<&[N]>,
        out: &mut DVector<F>,
    ) -> Result<(), Self::Error>
    where
        DVector<F>: crate::SumEntries<N>,
        DVector<F>: crate::ScaledSubSlice<N> + crate::ElemDivAssign<N>,
    {
        if let Some(centers) = centers {
            centered_product(self, true, centers, scales, F::one(), x, F::zero(), out);
            Ok(())
        } else {
            crate::traits::mat_transpose_vec_normalized_into(self, x, centers, scales, out)
        }
    }
}

impl<F, R, C, S> MatTransposeVecScaledInto<DVector<F>, DVector<F>, F> for Matrix<F, R, C, S>
where
    F: Scalar + crate::execution::ParallelData + nalgebra::Scalar,
    R: Dim,
    C: Dim,
    S: RawStorage<F, R, C>,
{
    fn mat_transpose_vec_scaled_into(
        &self,
        alpha: F,
        x: &DVector<F>,
        beta: F,
        out: &mut DVector<F>,
    ) -> Result<(), Self::Error> {
        raw_product(self, true, alpha, x, beta, out);
        Ok(())
    }

    fn try_mat_transpose_vec_scaled_normalized_into(
        &self,
        alpha: F,
        x: &DVector<F>,
        beta: F,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut DVector<F>,
    ) -> Option<Result<(), Self::Error>> {
        let centers = centers?;
        centered_product(self, true, centers, scales, alpha, x, beta, out);
        Some(Ok(()))
    }
}

fn raw_product<F, R, C, S>(
    matrix: &Matrix<F, R, C, S>,
    transpose: bool,
    alpha: F,
    x: &DVector<F>,
    beta: F,
    out: &mut DVector<F>,
) where
    F: Scalar + crate::execution::ParallelData + nalgebra::Scalar,
    R: Dim,
    C: Dim,
    S: RawStorage<F, R, C>,
{
    let (rows, cols) = matrix.shape();
    let (row_stride, col_stride) = matrix.strides();
    let (shape, column_major) = if transpose {
        ((cols, rows), col_stride <= row_stride)
    } else {
        ((rows, cols), row_stride <= col_stride)
    };
    #[cfg(feature = "parallel")]
    {
        let parallel = if transpose && row_stride == 1 {
            try_parallel_transpose(matrix, alpha, x, beta, None::<&[F]>, None, out)
        } else {
            let data = matrix.view((0, 0), (rows, cols));
            crate::dense_products::parallel::try_raw(
                shape,
                |i, j| {
                    if transpose {
                        data[(j, i)]
                    } else {
                        data[(i, j)]
                    }
                },
                column_major,
                alpha,
                x.as_slice(),
                beta,
                out.as_mut_slice(),
            )
        };
        if parallel {
            return;
        }
    }
    crate::dense_products::raw_matvec(
        shape,
        |i, j| {
            if transpose {
                matrix[(j, i)]
            } else {
                matrix[(i, j)]
            }
        },
        column_major,
        alpha,
        x,
        beta,
        out,
    );
}

#[allow(clippy::too_many_arguments)]
fn centered_product<F, N, R, C, S>(
    matrix: &Matrix<F, R, C, S>,
    transpose: bool,
    centers: &[N],
    scales: Option<&[N]>,
    alpha: F,
    x: &DVector<F>,
    beta: F,
    out: &mut DVector<F>,
) where
    F: Scalar + crate::execution::ParallelData + nalgebra::Scalar,
    N: Scalar,
    R: Dim,
    C: Dim,
    S: RawStorage<F, R, C>,
{
    let shape = matrix.shape();
    let (row_stride, col_stride) = matrix.strides();
    let column_major = row_stride <= col_stride;
    #[cfg(feature = "parallel")]
    {
        let parallel = if transpose && row_stride == 1 {
            try_parallel_transpose(matrix, alpha, x, beta, Some(centers), scales, out)
        } else {
            let data = matrix.view((0, 0), shape);
            crate::dense_products::parallel::try_centered(
                shape,
                |i, j| data[(i, j)],
                column_major,
                transpose,
                centers,
                scales,
                alpha,
                x.as_slice(),
                beta,
                out.as_mut_slice(),
            )
        };
        if parallel {
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if transpose
        && row_stride == 1
        && crate::dense_products::try_contiguous_transpose(
            matrix, centers, scales, alpha, x, beta, out,
        )
    {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if !transpose
        && col_stride == 1
        && crate::dense_products::try_contiguous_rows(
            shape,
            |i| {
                let row = matrix.row(i);
                // SAFETY: Unit column stride guarantees that the borrowed row
                // contains shape.1 consecutive initialized entries.
                unsafe { std::slice::from_raw_parts(row.as_ptr(), shape.1) }
            },
            centers,
            scales,
            alpha,
            x,
            beta,
            out,
        )
    {
        return;
    }
    if transpose {
        crate::dense_products::transpose(
            shape,
            |i, j| matrix[(i, j)],
            column_major,
            centers,
            scales,
            alpha,
            x,
            beta,
            out,
        );
    } else {
        crate::dense_products::matvec(
            shape,
            |i, j| matrix[(i, j)],
            column_major,
            centers,
            scales,
            alpha,
            x,
            beta,
            out,
        );
    }
}

#[cfg(feature = "parallel")]
fn try_parallel_transpose<F, N, R, C, S>(
    matrix: &Matrix<F, R, C, S>,
    alpha: F,
    x: &DVector<F>,
    beta: F,
    centers: Option<&[N]>,
    scales: Option<&[N]>,
    out: &mut DVector<F>,
) -> bool
where
    F: Scalar + nalgebra::Scalar + Send + Sync,
    N: Scalar,
    R: Dim,
    C: Dim,
    S: RawStorage<F, R, C>,
{
    matrix.strides().0 == 1
        && crate::dense_products::try_parallel_transpose(
            &matrix.columns(0, matrix.ncols()),
            alpha,
            || x.as_slice().iter().copied(),
            Some(x.as_slice()),
            beta,
            centers,
            scales,
            out.as_mut_slice(),
        )
}

impl<F, R, C, S> ColumnStats<F> for Matrix<F, R, C, S>
where
    F: Scalar + crate::execution::ParallelData + nalgebra::Scalar,
    R: Dim,
    C: Dim,
    S: RawStorage<F, R, C>,
{
    #[cfg(feature = "parallel")]
    fn normalization_stats_with_execution(
        &self,
        spec: crate::ColumnNormalization,
        execution: &crate::Execution,
    ) -> Result<crate::ColumnNormalizationStats<F>, Self::Error> {
        let matrix = self.columns(0, self.ncols());
        crate::normalization::parallel::fit_dense_columns(&matrix, spec, execution, |columns| {
            matrix
                .columns(columns.start, columns.len())
                .normalization_stats(spec)
        })
    }

    crate::quantiles::buffered_stats_methods!(crate::quantiles::dense_columns);

    fn col_means(&self) -> Result<Vec<F>, Self::Error> {
        let data = self.columns(0, self.ncols());
        Ok(collect_dense_columns(self.nrows(), self.ncols(), |j| {
            crate::column_stats::entry_mean((0..data.nrows()).map(|i| data[(i, j)]), data.nrows())
        }))
    }

    fn col_sds(&self, df: usize) -> Result<Vec<F>, Self::Error> {
        let centers = self.col_means()?;
        let n = crate::normalization::sd_divisor::<F>(self.nrows(), df);
        let data = self.columns(0, self.ncols());
        Ok(collect_dense_columns(self.nrows(), self.ncols(), |j| {
            ((0..data.nrows())
                .map(|i| {
                    let deviation = data[(i, j)] - centers[j];
                    deviation * deviation
                })
                .sum::<F>()
                / n)
                .sqrt()
        }))
    }

    fn col_mins(&self) -> Result<Vec<F>, Self::Error> {
        let data = self.columns(0, self.ncols());
        Ok(collect_dense_columns(self.nrows(), self.ncols(), |j| {
            min_or_nan((0..data.nrows()).map(|i| data[(i, j)]))
        }))
    }

    fn col_ranges(&self) -> Result<Vec<F>, Self::Error> {
        let data = self.columns(0, self.ncols());
        Ok(collect_dense_columns(self.nrows(), self.ncols(), |j| {
            range_or_nan((0..data.nrows()).map(|i| data[(i, j)]))
        }))
    }

    fn col_maxabs(&self) -> Result<Vec<F>, Self::Error> {
        let data = self.columns(0, self.ncols());
        Ok(collect_dense_columns(self.nrows(), self.ncols(), |j| {
            max_or_nan((0..data.nrows()).map(|i| data[(i, j)].abs()))
        }))
    }

    fn col_l1(&self) -> Result<Vec<F>, Self::Error> {
        let data = self.columns(0, self.ncols());
        Ok(collect_dense_columns(self.nrows(), self.ncols(), |j| {
            (0..data.nrows()).map(|i| data[(i, j)].abs()).sum()
        }))
    }

    fn col_l2(&self) -> Result<Vec<F>, Self::Error> {
        let data = self.columns(0, self.ncols());
        Ok(collect_dense_columns(self.nrows(), self.ncols(), |j| {
            (0..data.nrows())
                .map(|i| data[(i, j)] * data[(i, j)])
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
        let data = self.columns(0, self.ncols());
        Ok(collect_dense_columns(self.nrows(), self.ncols(), |j| {
            (0..data.nrows())
                .map(|i| {
                    let value = data[(i, j)] - centers[j];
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
        let data = self.columns(0, self.ncols());
        Ok(collect_dense_columns(self.nrows(), self.ncols(), |j| {
            (0..data.nrows())
                .map(|i| (data[(i, j)] - centers[j]).abs())
                .sum()
        }))
    }

    fn col_maxabs_centered(&self, centers: &[F]) -> Result<Vec<F>, Self::Error> {
        assert_eq!(
            centers.len(),
            self.ncols(),
            "col_maxabs_centered: length mismatch"
        );
        let data = self.columns(0, self.ncols());
        Ok(collect_dense_columns(self.nrows(), self.ncols(), |j| {
            max_or_nan((0..data.nrows()).map(|i| (data[(i, j)] - centers[j]).abs()))
        }))
    }
}

impl<F, R, C, S> crate::MatrixErrorType for Matrix<F, R, C, S>
where
    R: Dim,
    C: Dim,
    S: RawStorage<F, R, C>,
{
    type Error = std::convert::Infallible;
}

impl<F: Scalar + nalgebra::Scalar> crate::MatrixOwned<F> for nalgebra::DMatrix<F> {
    fn zeros(nrows: usize, ncols: usize) -> Self {
        crate::materialize::validate_allocation::<F>(nrows, ncols);
        Self::from_element(nrows, ncols, F::zero())
    }
}

impl<F, R, C, S> crate::MaterializeDense<F> for Matrix<F, R, C, S>
where
    F: Scalar + crate::execution::ParallelData + nalgebra::Scalar,
    R: Dim,
    C: Dim,
    S: RawStorage<F, R, C>,
{
    fn materialize_normalized_into<O: crate::MatrixWrite<F> + ?Sized>(
        &self,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
    ) -> Result<(), Self::Error> {
        crate::materialize::dense(&self.columns(0, self.ncols()), centers, scales, out);
        Ok(())
    }
}

impl<F, R, C, S> crate::DenseNormalize<F> for Matrix<F, R, C, S>
where
    F: Scalar + crate::execution::ParallelData + nalgebra::Scalar,
    R: Dim,
    C: Dim,
    S: RawStorageMut<F, R, C>,
{
    fn normalize_in_place(&mut self, centers: Option<&[F]>, scales: Option<&[F]>) {
        crate::materialize::normalize_dense(self, centers, scales);
    }
}

impl<
    F: Scalar + crate::execution::ParallelData + nalgebra::Scalar,
    R: Dim,
    C: Dim,
    S: RawStorage<F, R, C>,
> crate::SubmatrixKernel<F> for Matrix<F, R, C, S>
{
    crate::submatrix_weighted::in_memory_gram!(self, self.columns(0, self.ncols()));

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
        let data = self.view((0, 0), (self.nrows(), self.ncols()));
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
        let data = self.view((0, 0), (self.nrows(), self.ncols()));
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

impl<F: Scalar + nalgebra::Scalar, R: Dim, C: Dim, S: RawStorage<F, R, C>>
    crate::IndexedRowSource<F> for Matrix<F, R, C, S>
{
    const IS_DENSE: bool = true;
    fn for_each_indexed_entry(
        &self,
        rows: &[usize],
        mut visit: impl FnMut(usize, usize, F),
    ) -> Result<(), Self::Error> {
        for j in 0..self.ncols() {
            for (i, &row) in rows.iter().enumerate() {
                visit(i, j, self[(row, j)]);
            }
        }
        Ok(())
    }

    #[cfg(feature = "parallel")]
    fn shared_indexed_source<'a>(
        &'a self,
    ) -> Option<impl crate::IndexedRowSource<F, Error = std::convert::Infallible> + Sync + 'a>
    where
        F: Send + Sync + 'a,
    {
        Some(self.columns(0, self.ncols()))
    }

    #[cfg(feature = "parallel")]
    fn try_parallel_indexed_product<N: Scalar>(
        &self,
        rows: &[usize],
        transpose: bool,
        x: &[F],
        out: &mut [F],
        centers: Option<&[N]>,
        scales: Option<&[N]>,
    ) -> bool
    where
        F: Send + Sync,
    {
        let data = self.view((0, 0), (self.nrows(), self.ncols()));
        crate::indexed_rows_kernels::parallel_dense(
            rows,
            transpose,
            x,
            out,
            centers,
            scales,
            |i, j| data[(i, j)],
        )
    }
}
