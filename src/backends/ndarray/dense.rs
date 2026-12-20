//! Matrix operations and column statistics for two-dimensional ndarray arrays.

use super::ndarray;

use ndarray::linalg::general_mat_vec_mul;
use ndarray::{Array1, ArrayBase, ArrayView1, Data, DataMut, Ix1, Ix2};
#[cfg(feature = "parallel")]
use ndarray::{ArrayView2, ArrayViewMut1};

use crate::backends::support::{collect_dense_columns, max_or_nan, min_or_nan, range_or_nan};
use crate::dense_kernels::dispatch::fit_lanes;
use crate::traits::{
    ColumnStats, MatTransposeVec, MatTransposeVecInto, MatTransposeVecScaledInto, MatVec,
    MatVecInto, MatVecScaledInto, MatrixShape, RawColumns, Scalar,
};

fn raw_matvec<F, S, X, Y>(
    matrix: &ArrayBase<S, Ix2>,
    alpha: F,
    x: &ArrayBase<X, Ix1>,
    beta: F,
    out: &mut ArrayBase<Y, Ix1>,
) where
    F: Scalar + crate::execution::ParallelData + 'static,
    S: Data<Elem = F>,
    X: Data<Elem = F>,
    Y: DataMut<Elem = F>,
{
    let (rows, cols) = matrix.dim();
    assert_eq!(cols, x.len(), "matvec_scaled_into: dimension mismatch");
    assert_eq!(
        rows,
        out.len(),
        "matvec_scaled_into: output dimension mismatch"
    );
    if alpha == F::zero() {
        crate::traits::scale_output(beta, out);
        return;
    }
    // Keep GEMV for opt-in BLAS and ndarray's existing reductions for strided
    // matrices and products that already read contiguous rows.
    let columns = if !super::BLAS && rows > 1 && cols > 1 && matrix.strides() == [1, rows as isize]
    {
        matrix.as_slice_memory_order()
    } else {
        None
    };
    #[cfg(feature = "parallel")]
    if !super::BLAS {
        if let Some(workers) = crate::execution::vector_workers(rows.saturating_mul(cols), rows) {
            if let (Some(values), Some(input), Some(output)) =
                (matrix.as_slice(), x.as_slice(), out.as_slice_mut())
            {
                use rayon::prelude::*;

                let height = rows.div_ceil(workers);
                values
                    .par_chunks(height * cols)
                    .zip(output.par_chunks_mut(height))
                    .for_each(|(values, output)| {
                        let panel = ArrayView2::from_shape((output.len(), cols), values).unwrap();
                        let x = ArrayView1::from(input);
                        let mut out = ArrayViewMut1::from(output);
                        general_mat_vec_mul(alpha, &panel, &x, beta, &mut out);
                    });
                return;
            }
            let matrix = matrix.view();
            let x = x.view();
            crate::dense_products::parallel::for_each_output_range::<F, _>(
                out.view_mut(),
                0,
                workers,
                &|start, out| {
                    if let Some(values) = columns {
                        crate::dense_products::raw_panels(
                            (out.len(), cols),
                            |i, j| values[j * rows + start + i],
                            F::zero(),
                            alpha,
                            &x,
                            beta,
                            out,
                        );
                    } else {
                        let selected = matrix.slice_axis(
                            ndarray::Axis(0),
                            ndarray::Slice::from(start..start + out.len()),
                        );
                        general_mat_vec_mul(alpha, &selected, &x, beta, out);
                    }
                },
            );
            return;
        }
    }
    if let Some(values) = columns {
        crate::dense_products::raw_panels(
            (rows, cols),
            |i, j| values[j * rows + i],
            F::zero(),
            alpha,
            x,
            beta,
            out,
        );
    } else {
        general_mat_vec_mul(alpha, matrix, x, beta, out);
    }
}

#[allow(clippy::too_many_arguments)]
fn centered_product<F, N, S, X, Y>(
    matrix: &ArrayBase<S, Ix2>,
    transpose: bool,
    centers: &[N],
    scales: Option<&[N]>,
    alpha: F,
    x: &ArrayBase<X, Ix1>,
    beta: F,
    out: &mut ArrayBase<Y, Ix1>,
) where
    F: Scalar + crate::execution::ParallelData + 'static,
    N: Scalar,
    S: Data<Elem = F>,
    X: Data<Elem = F>,
    Y: DataMut<Elem = F>,
{
    let (rows, cols) = matrix.dim();
    let column_major = matrix.strides()[0].unsigned_abs() <= matrix.strides()[1].unsigned_abs();
    #[cfg(feature = "parallel")]
    let (input_len, output_len) = if transpose {
        (rows, cols)
    } else {
        (cols, rows)
    };
    #[cfg(feature = "parallel")]
    if alpha != F::zero()
        && x.len() == input_len
        && out.len() == output_len
        && crate::execution::vector_work_is_large(rows.saturating_mul(cols), output_len)
    {
        if !transpose {
            if let (Some(values), Some(input), Some(output)) =
                (matrix.as_slice(), x.as_slice(), out.as_slice_mut())
            {
                if let Some(workers) = crate::execution::vector_workers(values.len(), rows) {
                    crate::dense_products::parallel_centered_rows(
                        values, input, output, centers, scales, alpha, beta, workers,
                    );
                    return;
                }
            }
        }
        let data = matrix.view();
        let x = x.view();
        let parallel = if transpose && matrix.strides()[0] == 1 {
            if let Some(input) = x.as_slice() {
                crate::dense_products::try_parallel_transpose(
                    &data,
                    alpha,
                    || input.iter().copied(),
                    Some(input),
                    beta,
                    Some(centers),
                    scales,
                    out.view_mut(),
                )
            } else {
                crate::dense_products::try_parallel_transpose(
                    &data,
                    alpha,
                    || x.iter().copied(),
                    None,
                    beta,
                    Some(centers),
                    scales,
                    out.view_mut(),
                )
            }
        } else if let Some(values) = matrix.as_slice() {
            crate::dense_products::parallel::try_centered(
                (rows, cols),
                |i, j| values[i * cols + j],
                column_major,
                transpose,
                centers,
                scales,
                alpha,
                &x,
                beta,
                out.view_mut(),
            )
        } else if let Some(values) = matrix
            .as_slice_memory_order()
            .filter(|_| !transpose && matrix.strides() == [1, rows as isize])
        {
            crate::dense_products::parallel::try_centered(
                (rows, cols),
                |i, j| values[j * rows + i],
                true,
                false,
                centers,
                scales,
                alpha,
                &x,
                beta,
                out.view_mut(),
            )
        } else {
            crate::dense_products::parallel::try_centered(
                (rows, cols),
                |i, j| data[(i, j)],
                column_major,
                transpose,
                centers,
                scales,
                alpha,
                &x,
                beta,
                out.view_mut(),
            )
        };
        if parallel {
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if transpose
        && matrix.strides()[0] == 1
        && crate::dense_products::try_contiguous_transpose(
            matrix, centers, scales, alpha, x, beta, out,
        )
    {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if !transpose
        && matrix.strides()[1] == 1
        && crate::dense_products::try_contiguous_rows(
            (rows, cols),
            |i| matrix.row(i).to_slice().unwrap(),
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
            (rows, cols),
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
            (rows, cols),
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

impl<F: Scalar + crate::execution::ParallelData, S: Data<Elem = F>> crate::RowStats<F>
    for ArrayBase<S, Ix2>
{
    crate::row_normalization::dense_stats!(self, self.view(), self.strides()[0] == 1, column);
}

impl<F: Scalar + crate::execution::ParallelData, S: Data<Elem = F>> crate::RowNormalizationKernel<F>
    for ArrayBase<S, Ix2>
{
    crate::row_normalization::dense_products!();
}

impl<F, S> crate::normalization::pipeline::Source<F> for ArrayBase<S, Ix2>
where
    F: Scalar,
    S: Data<Elem = F>,
    Self: ColumnStats<F> + crate::MatrixErrorType,
{
    fn traversal_layout(&self) -> crate::TraversalLayout {
        crate::TraversalLayout::Full
    }
    fn contiguous_entries(&self, rows_first: bool, outer: usize) -> Option<&[F]> {
        let axis = ndarray::Axis(usize::from(!rows_first));
        self.index_axis(axis, outer).to_slice()
    }

    #[cfg(feature = "parallel")]
    crate::normalization::pipeline::source::shared_dense!(self, self.view());
    fn for_each_entry(
        &self,
        rows: std::ops::Range<usize>,
        columns: std::ops::Range<usize>,
        mut visit: impl FnMut(usize, usize, F),
    ) -> Result<(), Self::Error> {
        // The row iterator pays off once a column-wise scan no longer fits
        // comfortably in cache.
        if rows.len().saturating_mul(columns.len()) < 32 * 1024
            || self.strides()[1].unsigned_abs() > self.strides()[0].unsigned_abs()
        {
            return self.dense_for_each_entry(rows, columns, visit);
        }
        crate::traits::validate_traversal(self, &rows, &columns);
        let (row_start, column_start) = (rows.start, columns.start);
        let rectangle = self.slice(ndarray::s![rows, columns]);
        for (i, row) in rectangle.rows().into_iter().enumerate() {
            for (j, &value) in row.iter().enumerate() {
                visit(row_start + i, column_start + j, value);
            }
        }
        Ok(())
    }
}

impl<S: Data> MatrixShape for ArrayBase<S, Ix2> {
    fn nrows(&self) -> usize {
        self.shape()[0]
    }

    fn ncols(&self) -> usize {
        self.shape()[1]
    }
}

impl<F, S> RawColumns<F> for ArrayBase<S, Ix2>
where
    F: Scalar + 'static,
    S: Data<Elem = F>,
{
    type Column<'a>
        = ArrayView1<'a, F>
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
        Some(self.view())
    }
}

impl<F, S> MatVec<Array1<F>> for ArrayBase<S, Ix2>
where
    F: Scalar + crate::execution::ParallelData + 'static,
    S: Data<Elem = F>,
{
    fn matvec(&self, x: &Array1<F>) -> Result<Array1<F>, Self::Error> {
        let mut out = Array1::zeros(self.nrows());
        self.matvec_into(x, &mut out)?;
        Ok(out)
    }

    fn matvec_normalized<N: Scalar>(
        &self,
        x: &Array1<F>,
        centers: Option<&[N]>,
        scales: Option<&[N]>,
    ) -> Result<Array1<F>, Self::Error>
    where
        Array1<F>: Clone + crate::ElemDivAssign<N> + crate::DotSlice<N> + crate::SubScalarAssign<N>,
    {
        let mut out = Array1::zeros(self.nrows());
        self.matvec_normalized_into(x, centers, scales, &mut out)?;
        Ok(out)
    }
}

impl<F, S> MatTransposeVec<Array1<F>> for ArrayBase<S, Ix2>
where
    F: Scalar + crate::execution::ParallelData + 'static,
    S: Data<Elem = F>,
{
    fn mat_transpose_vec(&self, x: &Array1<F>) -> Result<Array1<F>, Self::Error> {
        let mut out = Array1::zeros(self.ncols());
        self.mat_transpose_vec_into(x, &mut out)?;
        Ok(out)
    }

    fn mat_transpose_vec_normalized<N: Scalar>(
        &self,
        x: &Array1<F>,
        centers: Option<&[N]>,
        scales: Option<&[N]>,
    ) -> Result<Array1<F>, Self::Error>
    where
        Array1<F>: crate::SumEntries<N> + crate::ScaledSubSlice<N> + crate::ElemDivAssign<N>,
    {
        let mut out = Array1::zeros(self.ncols());
        self.mat_transpose_vec_normalized_into(x, centers, scales, &mut out)?;
        Ok(out)
    }
}

impl<F, S, X, Y> MatVecInto<ArrayBase<X, Ix1>, ArrayBase<Y, Ix1>> for ArrayBase<S, Ix2>
where
    F: Scalar + crate::execution::ParallelData + 'static,
    S: Data<Elem = F>,
    X: Data<Elem = F>,
    Y: DataMut<Elem = F>,
{
    fn matvec_into(
        &self,
        x: &ArrayBase<X, Ix1>,
        out: &mut ArrayBase<Y, Ix1>,
    ) -> Result<(), Self::Error> {
        self.matvec_scaled_into(F::one(), x, F::zero(), out)
    }

    fn matvec_normalized_into<N: Scalar>(
        &self,
        x: &ArrayBase<X, Ix1>,
        centers: Option<&[N]>,
        scales: Option<&[N]>,
        out: &mut ArrayBase<Y, Ix1>,
    ) -> Result<(), Self::Error>
    where
        ArrayBase<X, Ix1>: Clone + crate::ElemDivAssign<N> + crate::DotSlice<N>,
        ArrayBase<Y, Ix1>: crate::SubScalarAssign<N>,
    {
        if let Some(centers) = centers {
            centered_product(self, false, centers, scales, F::one(), x, F::zero(), out);
            Ok(())
        } else {
            crate::traits::matvec_normalized_into(self, x, centers, scales, out)
        }
    }
}

impl<F, S, X, Y> MatVecScaledInto<ArrayBase<X, Ix1>, ArrayBase<Y, Ix1>, F> for ArrayBase<S, Ix2>
where
    F: Scalar + crate::execution::ParallelData + 'static,
    S: Data<Elem = F>,
    X: Data<Elem = F>,
    Y: DataMut<Elem = F>,
{
    fn matvec_scaled_into(
        &self,
        alpha: F,
        x: &ArrayBase<X, Ix1>,
        beta: F,
        out: &mut ArrayBase<Y, Ix1>,
    ) -> Result<(), Self::Error> {
        raw_matvec(self, alpha, x, beta, out);
        Ok(())
    }

    fn try_matvec_scaled_normalized_into(
        &self,
        alpha: F,
        x: &ArrayBase<X, Ix1>,
        beta: F,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut ArrayBase<Y, Ix1>,
    ) -> Option<Result<(), Self::Error>> {
        let centers = centers?;
        centered_product(self, false, centers, scales, alpha, x, beta, out);
        Some(Ok(()))
    }
}

impl<F, S, X, Y> MatTransposeVecInto<ArrayBase<X, Ix1>, ArrayBase<Y, Ix1>> for ArrayBase<S, Ix2>
where
    F: Scalar + crate::execution::ParallelData + 'static,
    S: Data<Elem = F>,
    X: Data<Elem = F>,
    Y: DataMut<Elem = F>,
{
    fn mat_transpose_vec_into(
        &self,
        x: &ArrayBase<X, Ix1>,
        out: &mut ArrayBase<Y, Ix1>,
    ) -> Result<(), Self::Error> {
        self.mat_transpose_vec_scaled_into(F::one(), x, F::zero(), out)
    }

    fn mat_transpose_vec_normalized_into<N: Scalar>(
        &self,
        x: &ArrayBase<X, Ix1>,
        centers: Option<&[N]>,
        scales: Option<&[N]>,
        out: &mut ArrayBase<Y, Ix1>,
    ) -> Result<(), Self::Error>
    where
        ArrayBase<X, Ix1>: crate::SumEntries<N>,
        ArrayBase<Y, Ix1>: crate::ScaledSubSlice<N> + crate::ElemDivAssign<N>,
    {
        if let Some(centers) = centers {
            centered_product(self, true, centers, scales, F::one(), x, F::zero(), out);
            Ok(())
        } else {
            crate::traits::mat_transpose_vec_normalized_into(self, x, centers, scales, out)
        }
    }
}

impl<F, S, X, Y> MatTransposeVecScaledInto<ArrayBase<X, Ix1>, ArrayBase<Y, Ix1>, F>
    for ArrayBase<S, Ix2>
where
    F: Scalar + crate::execution::ParallelData + 'static,
    S: Data<Elem = F>,
    X: Data<Elem = F>,
    Y: DataMut<Elem = F>,
{
    fn mat_transpose_vec_scaled_into(
        &self,
        alpha: F,
        x: &ArrayBase<X, Ix1>,
        beta: F,
        out: &mut ArrayBase<Y, Ix1>,
    ) -> Result<(), Self::Error> {
        raw_matvec(&self.t(), alpha, x, beta, out);
        Ok(())
    }

    fn try_mat_transpose_vec_scaled_normalized_into(
        &self,
        alpha: F,
        x: &ArrayBase<X, Ix1>,
        beta: F,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut ArrayBase<Y, Ix1>,
    ) -> Option<Result<(), Self::Error>> {
        let centers = centers?;
        centered_product(self, true, centers, scales, alpha, x, beta, out);
        Some(Ok(()))
    }
}

// Accumulate independent columns in storage order. Keep the first row as
// the initial value so extrema use the same tie rules as column scans.
fn row_major_values<F: Scalar, S: Data<Elem = F>>(matrix: &ArrayBase<S, Ix2>) -> Option<&[F]> {
    matrix
        .as_slice()
        .filter(|values| !values.is_empty() && matrix.ncols() >= 16)
}

fn column_mean<F: Scalar>(column: ArrayView1<'_, F>) -> F {
    // A slice keeps the exact-constant scan independent of ndarray's
    // strided iterator and avoids testing the storage layout per entry.
    if let Some(values) = column.as_slice() {
        crate::column_stats::entry_mean(values.iter().copied(), values.len())
    } else {
        crate::column_stats::entry_mean(column.iter().copied(), column.len())
    }
}

fn row_major_sum<F: Scalar, S: Data<Elem = F>>(
    matrix: &ArrayBase<S, Ix2>,
    centers: Option<&[F]>,
    update: impl Fn(F, F) -> F,
) -> Option<Vec<F>> {
    let values = row_major_values(matrix)?;
    let cols = matrix.ncols();
    Some(fit_lanes::<F, _>(cols, || {
        accumulate_columns(values, cols, centers, std::iter::empty::<F>().sum(), update)
    }))
}

#[inline(always)]
fn accumulate_columns<F: Scalar>(
    values: &[F],
    cols: usize,
    centers: Option<&[F]>,
    initial: F,
    update: impl Fn(F, F) -> F,
) -> Vec<F> {
    let mut result = vec![initial; cols];
    for row in values.chunks_exact(cols) {
        if let Some(centers) = centers {
            for ((acc, &value), &center) in result.iter_mut().zip(row).zip(centers) {
                *acc = update(*acc, value - center);
            }
        } else {
            for (acc, &value) in result.iter_mut().zip(row) {
                *acc = update(*acc, value);
            }
        }
    }
    result
}

fn maximum_abs<F: Scalar>(maximum: F, value: F) -> F {
    let abs = value.abs();
    if abs.is_nan() || abs > maximum {
        abs
    } else {
        maximum
    }
}

fn row_major_extrema<F: Scalar, S: Data<Elem = F>>(
    matrix: &ArrayBase<S, Ix2>,
    range: bool,
) -> Option<Vec<F>> {
    let values = row_major_values(matrix)?;
    let (first, rest) = values.split_at(matrix.ncols());
    let mut minima = first.to_vec();
    let mut maxima = range.then(|| first.to_vec());
    for row in rest.chunks_exact(matrix.ncols()) {
        for (min, &value) in minima.iter_mut().zip(row) {
            *min = if min.is_nan() || value.is_nan() {
                F::nan()
            } else {
                min.min(value)
            };
        }
        if let Some(maxima) = &mut maxima {
            for (max, &value) in maxima.iter_mut().zip(row) {
                *max = max.max(value);
            }
        }
    }
    if let Some(maxima) = maxima {
        for (min, max) in minima.iter_mut().zip(maxima) {
            *min = max - *min;
        }
    }
    Some(minima)
}

impl<F, S> ColumnStats<F> for ArrayBase<S, Ix2>
where
    F: Scalar + crate::execution::ParallelData,
    S: Data<Elem = F>,
{
    #[cfg(feature = "parallel")]
    fn normalization_stats_with_execution(
        &self,
        spec: crate::ColumnNormalization,
        execution: &crate::Execution,
    ) -> Result<crate::ColumnNormalizationStats<F>, Self::Error> {
        let matrix = self.view();
        crate::normalization::parallel::fit_dense_columns(&matrix, spec, execution, |columns| {
            matrix
                .slice_axis(ndarray::Axis(1), ndarray::Slice::from(columns))
                .normalization_stats(spec)
        })
    }

    crate::quantiles::buffered_stats_methods!(crate::quantiles::dense_columns);

    fn col_means(&self) -> Result<Vec<F>, Self::Error> {
        #[cfg(feature = "parallel")]
        {
            let data = self.view();
            if let Some(means) = crate::backends::support::try_collect_dense_columns(
                self.nrows(),
                self.ncols(),
                |j| column_mean(data.column(j)),
            ) {
                return Ok(means);
            }
        }
        if let Some(values) = row_major_values(self) {
            let cols = self.ncols();
            return Ok(fit_lanes::<F, _>(cols, || {
                let first = &values[..cols];
                let mut sums = vec![std::iter::empty::<F>().sum::<F>(); cols];
                let mut constant = vec![true; cols];
                // Independent column accumulators allow SIMD while preserving
                // the sequence of additions within each column.
                for row in values.chunks_exact(cols) {
                    crate::column_stats::accumulate_lane_means(
                        &mut sums,
                        &mut constant,
                        first,
                        row,
                    );
                }
                crate::column_stats::finish_lane_means(&mut sums, &constant, first, self.nrows());
                sums
            }));
        }
        Ok(crate::backends::support::collect_columns(
            self.ncols(),
            |j| column_mean(self.column(j)),
        ))
    }

    fn col_sds(&self, df: usize) -> Result<Vec<F>, Self::Error> {
        let centers = self.col_means()?;
        let n = crate::normalization::sd_divisor::<F>(self.nrows(), df);
        if let Some(mut sums) = row_major_sum(self, Some(&centers), |sum, x| sum + x * x) {
            for sum in &mut sums {
                *sum = (*sum / n).sqrt();
            }
            return Ok(sums);
        }
        let data = self.view();
        Ok(collect_dense_columns(self.nrows(), self.ncols(), |j| {
            (data
                .column(j)
                .iter()
                .map(|&value| {
                    let deviation = value - centers[j];
                    deviation * deviation
                })
                .sum::<F>()
                / n)
                .sqrt()
        }))
    }

    fn col_mins(&self) -> Result<Vec<F>, Self::Error> {
        if let Some(result) = row_major_extrema(self, false) {
            return Ok(result);
        }
        let data = self.view();
        Ok(collect_dense_columns(self.nrows(), self.ncols(), |j| {
            min_or_nan(data.column(j).iter().copied())
        }))
    }

    fn col_ranges(&self) -> Result<Vec<F>, Self::Error> {
        if let Some(result) = row_major_extrema(self, true) {
            return Ok(result);
        }
        let data = self.view();
        Ok(collect_dense_columns(self.nrows(), self.ncols(), |j| {
            range_or_nan(data.column(j).iter().copied())
        }))
    }

    fn col_maxabs(&self) -> Result<Vec<F>, Self::Error> {
        if let Some(values) = row_major_values(self) {
            return Ok(accumulate_columns(
                values,
                self.ncols(),
                None,
                F::zero(),
                maximum_abs,
            ));
        }
        let data = self.view();
        Ok(collect_dense_columns(self.nrows(), self.ncols(), |j| {
            max_or_nan(data.column(j).iter().map(|x| x.abs()))
        }))
    }

    fn col_l1(&self) -> Result<Vec<F>, Self::Error> {
        if let Some(result) = row_major_sum(self, None, |sum, value| sum + value.abs()) {
            return Ok(result);
        }
        let data = self.view();
        Ok(collect_dense_columns(self.nrows(), self.ncols(), |j| {
            data.column(j).iter().map(|x| x.abs()).sum()
        }))
    }

    fn col_l2(&self) -> Result<Vec<F>, Self::Error> {
        if let Some(mut result) = row_major_sum(self, None, |sum, value| sum + value * value) {
            for value in &mut result {
                *value = value.sqrt();
            }
            return Ok(result);
        }
        let data = self.view();
        Ok(collect_dense_columns(self.nrows(), self.ncols(), |j| {
            data.column(j).iter().map(|&x| x * x).sum::<F>().sqrt()
        }))
    }

    fn col_l2_centered(&self, centers: &[F]) -> Result<Vec<F>, Self::Error> {
        assert_eq!(
            centers.len(),
            self.ncols(),
            "col_l2_centered: length mismatch"
        );
        if let Some(mut result) =
            row_major_sum(self, Some(centers), |sum, value| sum + value * value)
        {
            for value in &mut result {
                *value = value.sqrt();
            }
            return Ok(result);
        }
        let data = self.view();
        Ok(collect_dense_columns(self.nrows(), self.ncols(), |j| {
            data.column(j)
                .iter()
                .map(|&value| {
                    let value = value - centers[j];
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
        if let Some(result) = row_major_sum(self, Some(centers), |sum, value| sum + value.abs()) {
            return Ok(result);
        }
        let data = self.view();
        Ok(collect_dense_columns(self.nrows(), self.ncols(), |j| {
            data.column(j)
                .iter()
                .map(|&value| (value - centers[j]).abs())
                .sum()
        }))
    }

    fn col_maxabs_centered(&self, centers: &[F]) -> Result<Vec<F>, Self::Error> {
        assert_eq!(
            centers.len(),
            self.ncols(),
            "col_maxabs_centered: length mismatch"
        );
        if let Some(values) = row_major_values(self) {
            return Ok(accumulate_columns(
                values,
                self.ncols(),
                Some(centers),
                F::zero(),
                maximum_abs,
            ));
        }
        let data = self.view();
        Ok(collect_dense_columns(self.nrows(), self.ncols(), |j| {
            max_or_nan(
                data.column(j)
                    .iter()
                    .map(|&value| (value - centers[j]).abs()),
            )
        }))
    }
}

impl<S: Data> crate::MatrixErrorType for ArrayBase<S, Ix2> {
    type Error = std::convert::Infallible;
}

impl<F: Scalar + 'static> crate::MatrixOwned<F> for ndarray::Array2<F> {
    fn zeros(nrows: usize, ncols: usize) -> Self {
        crate::materialize::validate_allocation::<F>(nrows, ncols);
        Self::from_elem((nrows, ncols), F::zero())
    }
}

impl<F, S> crate::MaterializeDense<F> for ArrayBase<S, Ix2>
where
    F: Scalar + crate::execution::ParallelData,
    S: Data<Elem = F>,
{
    fn materialize_normalized_into<O: crate::MatrixWrite<F> + ?Sized>(
        &self,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
    ) -> Result<(), Self::Error> {
        crate::materialize::dense(&self.view(), centers, scales, out);
        Ok(())
    }
}

impl<F, S> crate::DenseNormalize<F> for ArrayBase<S, Ix2>
where
    F: Scalar + crate::execution::ParallelData + 'static,
    S: DataMut<Elem = F>,
{
    fn normalize_in_place(&mut self, centers: Option<&[F]>, scales: Option<&[F]>) {
        crate::gram::validate_normalization(self.ncols(), centers, scales);
        if self.is_empty() || (centers.is_none() && scales.is_none()) {
            return;
        }
        #[cfg(feature = "parallel")]
        if crate::materialize::parallel::map(self, |v, _, j| {
            crate::materialize::normalized(v, j, centers, scales)
        }) {
            return;
        }
        let rows_first = self.strides()[1].unsigned_abs() <= self.strides()[0].unsigned_abs();
        // Contiguous lanes let the serial loop load coefficients once per
        // column or stream them alongside each row.
        if let (Some(centers), Some(scales)) = (centers, scales) {
            if rows_first {
                let columns = self.ncols();
                if let Some(values) = self.as_slice_mut() {
                    for row in values.chunks_exact_mut(columns) {
                        for ((value, &center), &scale) in row.iter_mut().zip(centers).zip(scales) {
                            *value = (*value - center) / scale;
                        }
                    }
                    return;
                }
            } else {
                let rows = self.nrows();
                let mut transposed = self.view_mut().reversed_axes();
                if let Some(values) = transposed.as_slice_mut() {
                    for ((column, &center), &scale) in
                        values.chunks_exact_mut(rows).zip(centers).zip(scales)
                    {
                        for value in column {
                            *value = (*value - center) / scale;
                        }
                    }
                    return;
                }
            }
        }
        crate::materialize::for_each_cell(self.nrows(), self.ncols(), rows_first, |i, j| {
            self[(i, j)] = crate::materialize::normalized(self[(i, j)], j, centers, scales);
        });
    }
}

impl<F: Scalar + crate::execution::ParallelData + 'static, S: Data<Elem = F>>
    crate::SubmatrixKernel<F> for ArrayBase<S, Ix2>
{
    crate::submatrix_weighted::in_memory_gram!(self, self.view());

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
        let data = self.view();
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
        let data = self.view();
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

impl<F: Scalar + 'static, S: Data<Elem = F>> crate::IndexedRowSource<F> for ArrayBase<S, Ix2> {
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
        Some(self.view())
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
        let data = self.view();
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
