//! Stable weighted sums for normalized columns.

use crate::{Scalar, VectorView, VectorViewMut};

pub(crate) fn validate<F, W, O>(
    nrows: usize,
    ncols: usize,
    weights: &W,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &O,
) where
    F: Scalar,
    W: VectorView<F> + ?Sized,
    O: VectorViewMut<F> + ?Sized,
{
    assert_eq!(
        weights.len(),
        nrows,
        "weighted_column_sums_into: weights length mismatch"
    );
    assert_eq!(
        out.len(),
        ncols,
        "weighted_column_sums_into: output length mismatch"
    );
    crate::gram::validate_normalization(ncols, centers, scales);
}

#[cfg(any(feature = "faer_all", feature = "ndarray_all"))]
pub(crate) fn dense_sums<F, M, W, O>(
    matrix: &M,
    weights: &W,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &mut O,
) where
    F: Scalar + crate::execution::ParallelData,
    M: crate::MatrixRead<F> + crate::RawColumns<F> + crate::execution::ParallelData,
    W: VectorView<F> + ?Sized,
    O: VectorViewMut<F> + ?Sized,
{
    let (nrows, ncols) = (matrix.nrows(), matrix.ncols());
    validate(nrows, ncols, weights, centers, scales, out);
    // Select the scaled slice kernel once per matrix to keep the ordinary
    // column loops compact.
    #[cfg(any(
        all(target_arch = "x86_64", not(target_feature = "avx2")),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    if nrows >= 16
        && matches!(std::mem::size_of::<F>(), 4 | 8)
        && scales.is_some()
        && weights.contiguous_values().is_some()
    {
        return dense_sums_impl::<_, _, _, _, true>(matrix, weights, centers, scales, out);
    }
    dense_sums_impl::<_, _, _, _, false>(matrix, weights, centers, scales, out);
}

#[cfg(any(feature = "faer_all", feature = "ndarray_all"))]
#[inline]
fn dense_sums_impl<F, M, W, O, const SPECIALIZED: bool>(
    matrix: &M,
    weights: &W,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &mut O,
) where
    F: Scalar + crate::execution::ParallelData,
    M: crate::MatrixRead<F> + crate::RawColumns<F> + crate::execution::ParallelData,
    W: VectorView<F> + ?Sized,
    O: VectorViewMut<F> + ?Sized,
{
    let ncols = matrix.ncols();
    #[cfg(feature = "parallel")]
    let nrows = matrix.nrows();
    #[cfg(feature = "parallel")]
    if crate::weighted_columns::parallel::eligible(nrows, ncols) {
        if let Some(weights) = weights.contiguous_values() {
            if let Some(workers) =
                crate::weighted_columns::parallel::workers(nrows.saturating_mul(ncols), ncols)
            {
                use rayon::prelude::*;
                let sums: Vec<F> = (0..ncols)
                    .into_par_iter()
                    .with_min_len(ncols.div_ceil(workers))
                    .map(|j| {
                        dense_column_sum::<_, _, _, SPECIALIZED>(
                            matrix, j, weights, centers, scales,
                        )
                    })
                    .collect();
                for (j, sum) in sums.into_iter().enumerate() {
                    out.set(j, sum);
                }
                return;
            }
        }
    }
    for j in 0..ncols {
        out.set(
            j,
            dense_column_sum::<_, _, _, SPECIALIZED>(matrix, j, weights, centers, scales),
        );
    }
}

#[cfg(any(feature = "faer_all", feature = "ndarray_all"))]
#[inline]
fn dense_column_sum<F, M, W, const SPECIALIZED: bool>(
    matrix: &M,
    j: usize,
    weights: &W,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
) -> F
where
    F: Scalar,
    M: crate::MatrixRead<F> + crate::RawColumns<F>,
    W: VectorView<F> + ?Sized,
{
    #[cfg(any(
        all(target_arch = "x86_64", not(target_feature = "avx2")),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    use crate::RawColumn;
    #[cfg(any(
        all(target_arch = "x86_64", not(target_feature = "avx2")),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    if SPECIALIZED {
        let column = matrix.raw_column(j);
        if let (Some(values), Some(weights)) = (column.dense_values(), weights.contiguous_values())
        {
            return crate::dense_kernels::weighted_sum(
                values,
                weights,
                centers.map(|c| c[j]),
                scales.unwrap()[j],
            );
        }
    }
    (0..matrix.nrows())
        .map(|i| crate::gram::normalize(matrix.get(i, j), j, centers, scales) * weights.get(i))
        .sum()
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
pub(crate) fn sparse_sums<F, M, W, O>(
    matrix: &M,
    weights: &W,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &mut O,
) where
    F: Scalar + crate::execution::ParallelData,
    M: crate::SparseColumns<F> + crate::execution::ParallelData + ?Sized,
    W: VectorView<F> + ?Sized,
    O: VectorViewMut<F> + ?Sized,
{
    use crate::{gram::normalize, weight_sums::WeightSums};

    let (n, p) = (matrix.nrows(), matrix.ncols());
    validate(n, p, weights, centers, scales, out);
    if n == 0 || p == 0 {
        for j in 0..p {
            out.set(j, F::zero());
        }
        return;
    }
    let finite_weights = (0..n).all(|i| weights.get(i).is_finite());
    let centered = (0..p).any(|j| normalize(F::zero(), j, centers, scales) != F::zero());
    let ranges = (centered && finite_weights).then(|| WeightSums::new(weights));
    let finite_ranges = ranges.as_ref().is_none_or(WeightSums::is_finite);
    let summarize = |j, weights: &_, scratch: &mut Vec<F>| {
        let (rows, values) = matrix.sparse_column(j);
        let normalize = |value| normalize(value, j, centers, scales);
        sparse_column_sum(
            rows,
            values,
            weights,
            normalize,
            finite_weights && finite_ranges,
            ranges.as_ref(),
            scratch,
        )
    };
    #[cfg(feature = "parallel")]
    if crate::weighted_columns::parallel::eligible(n, p) {
        if let Some(weights) = weights.contiguous_values() {
            let factor = if centered { 4 } else { 1 };
            let mut work = 0usize;
            let cost: Vec<_> = std::iter::once(0)
                .chain((0..p).map(|j| {
                    work = work.saturating_add(
                        matrix
                            .sparse_column(j)
                            .0
                            .len()
                            .saturating_mul(factor)
                            .saturating_add(1),
                    );
                    work
                }))
                .collect();
            if let Some(workers) = crate::weighted_columns::parallel::workers(work, p) {
                crate::weighted_columns::parallel::Tasks::new().reduce(
                    workers,
                    |job| crate::weighted_columns::parallel::boundary(&cost, workers, job),
                    |j, scratch| {
                        let (rows, values) = matrix.sparse_column(j);
                        sparse_column_sum(
                            rows,
                            values,
                            weights,
                            |value| normalize(value, j, centers, scales),
                            finite_weights && finite_ranges,
                            ranges.as_ref(),
                            scratch,
                        )
                    },
                    |j, sum| out.set(j, sum),
                );
                return;
            }
        }
    }
    let mut scratch = Vec::new();
    for j in 0..p {
        out.set(j, summarize(j, weights, &mut scratch));
    }
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
fn sparse_column_sum<F, W>(
    rows: &[usize],
    values: &[F],
    weights: &W,
    normalize: impl Fn(F) -> F,
    finite: bool,
    ranges: Option<&crate::weight_sums::WeightSums<F>>,
    scratch: &mut Vec<F>,
) -> F
where
    F: Scalar,
    W: VectorView<F> + ?Sized,
{
    let n = weights.len();
    let background = normalize(F::zero());
    if finite && background.is_finite() && rows.windows(2).all(|pair| pair[0] < pair[1]) {
        let mut sum = F::zero();
        let mut next = 0;
        for (&row, &value) in rows.iter().zip(values) {
            if next < row && background != F::zero() {
                sum = sum + background * ranges.unwrap().sum(next, row);
            }
            sum = sum + normalize(value) * weights.get(row);
            next = row + 1;
        }
        if next < n && background != F::zero() {
            sum = sum + background * ranges.unwrap().sum(next, n);
        }
        if sum.is_finite() {
            return sum;
        }
    }
    // Combine duplicate raw entries before normalization, and evaluate
    // implicit zeros individually to preserve nonfinite arithmetic.
    scratch.resize(n, F::zero());
    scratch.fill(F::zero());
    for (&row, &value) in rows.iter().zip(values) {
        scratch[row] = scratch[row] + value;
    }
    (0..n).map(|i| normalize(scratch[i]) * weights.get(i)).sum()
}
