//! Row fitting with bounded workspace.

use crate::{Centering, MatrixRead, RowNormalization, RowNormalizationStats, Scalar, Scaling};

mod traversal;
#[cfg(all(
    feature = "parallel",
    any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all")
))]
pub(crate) use traversal::try_vector;
pub(crate) use traversal::{Transposed, rectangle_product};
#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "sprs_all",
    feature = "zarrs_all"
))]
pub(crate) use traversal::{product as traversal_product, stats as traversal_stats};

#[cfg(feature = "parallel")]
pub(crate) fn fit_dense_ranges<M, F>(matrix: &M, spec: RowNormalization) -> RowNormalizationStats<F>
where
    M: MatrixRead<F> + Sync,
    F: Scalar + Send,
{
    use super::parallel::{Work, fit_minimum, fit_parts, uses_quantiles};
    use crate::ColumnNormalization;

    spec.scale.validate_quantile_range();
    struct DenseRows<'a, M> {
        matrix: &'a M,
        rows: std::ops::Range<usize>,
    }

    impl<M: crate::MatrixShape> crate::MatrixShape for DenseRows<'_, M> {
        fn nrows(&self) -> usize {
            self.rows.len()
        }
        fn ncols(&self) -> usize {
            self.matrix.ncols()
        }
    }

    impl<M: MatrixRead<F>, F: Scalar> MatrixRead<F> for DenseRows<'_, M> {
        fn get(&self, row: usize, column: usize) -> F {
            self.matrix.get(self.rows.start + row, column)
        }
    }

    let columns = matrix.ncols();
    let recipe = ColumnNormalization::new(spec.center, spec.scale);
    let work = Work {
        entries: matrix.nrows().saturating_mul(columns),
        minimum: fit_minimum(recipe),
        scratch_per_worker: if uses_quantiles(recipe) {
            columns.saturating_mul(std::mem::size_of::<F>())
        } else {
            0
        },
    };
    if let Some(result) = fit_parts(
        matrix.nrows(),
        recipe,
        work,
        |end| end.saturating_mul(columns),
        |rows| {
            let stats = fit(&DenseRows { matrix, rows }, spec);
            Ok::<_, std::convert::Infallible>(stats)
        },
    ) {
        return result.unwrap();
    }
    fit(matrix, spec)
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
pub(crate) mod csr;

#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all"
))]
const ROW_PANEL: usize = 1024;

/// Fit mean and standard deviation recipes by scanning unit-stride columns.
/// The dense adapters establish contiguity before selecting this kernel.
#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all"
))]
pub(crate) fn try_fit_contiguous_rows<F, C>(
    (rows, cols): (usize, usize),
    spec: RowNormalization,
    column: impl Fn(usize) -> C + crate::execution::ParallelData,
) -> Option<RowNormalizationStats<F>>
where
    C: crate::RawColumn<F>,
    F: Scalar + crate::execution::ParallelData,
{
    let mean_only = spec.center == Centering::Mean && spec.scale == Scaling::None;
    let standard_deviation = matches!(spec.scale, Scaling::Sd { .. })
        && matches!(spec.center, Centering::None | Centering::Mean);
    if rows < 16 || cols == 0 || !(mean_only || standard_deviation) {
        return None;
    }
    #[cfg(feature = "parallel")]
    {
        use super::parallel::{Work, fit_minimum, fit_parts};
        let recipe = crate::ColumnNormalization::new(spec.center, spec.scale);
        let work = Work {
            entries: rows.saturating_mul(cols),
            minimum: fit_minimum(recipe),
            scratch_per_worker: ROW_PANEL
                .saturating_mul(2 * std::mem::size_of::<F>() + std::mem::size_of::<bool>()),
        };
        if let Some(result) = fit_parts(
            rows,
            recipe,
            work,
            |end| end.saturating_mul(cols),
            |rows| {
                Ok::<_, std::convert::Infallible>(fit_contiguous_range(rows, cols, spec, &column))
            },
        ) {
            return Some(result.unwrap());
        }
    }
    Some(fit_contiguous_range(0..rows, cols, spec, &column))
}

#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all"
))]
fn fit_contiguous_range<F, C>(
    rows: std::ops::Range<usize>,
    cols: usize,
    spec: RowNormalization,
    column: &impl Fn(usize) -> C,
) -> RowNormalizationStats<F>
where
    C: crate::RawColumn<F>,
    F: Scalar,
{
    crate::dense_kernels::dispatch::fit_lanes::<F, _>(rows.len().min(ROW_PANEL), move || {
        fit_row_panels(rows, cols, spec, column)
    })
}

#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all"
))]
#[inline(always)]
fn fit_row_panels<F, C>(
    rows: std::ops::Range<usize>,
    cols: usize,
    spec: RowNormalization,
    column: &impl Fn(usize) -> C,
) -> RowNormalizationStats<F>
where
    C: crate::RawColumn<F>,
    F: Scalar,
{
    use crate::column_stats::{accumulate_lane_means, accumulate_lane_squares, finish_lane_means};

    let mut centers = (spec.center == Centering::Mean).then(|| Vec::with_capacity(rows.len()));
    let divisor = match spec.scale {
        Scaling::Sd { df } => Some(super::sd_divisor::<F>(cols, df)),
        _ => None,
    };
    let mut scales = divisor.map(|_| Vec::with_capacity(rows.len()));
    let initial = std::iter::empty::<F>().sum();
    let panel = ROW_PANEL.min(rows.len());
    let mut means = vec![initial; panel];
    let mut constant = vec![true; panel];
    let mut squares = if divisor.is_some() {
        vec![initial; panel]
    } else {
        Vec::new()
    };
    let first = column(0);
    let first = first.dense_values().expect("contiguous column expected");
    for start in rows.clone().step_by(ROW_PANEL) {
        let end = start + ROW_PANEL.min(rows.end - start);
        let range = start..end;
        let means = &mut means[..range.len()];
        let constant = &mut constant[..range.len()];
        let first = &first[range.clone()];
        means.fill(initial);
        constant.fill(true);
        // All lanes reduce columns in their original order. Restrict the
        // working arrays to a row panel to keep them in cache for both scans.
        for j in 0..cols {
            let column = column(j);
            let values = &column.dense_values().expect("contiguous column expected")[range.clone()];
            accumulate_lane_means(means, constant, first, values);
        }
        finish_lane_means(means, constant, first, cols);
        if let Some(centers) = &mut centers {
            centers.extend_from_slice(means);
        }
        if let (Some(divisor), Some(scales)) = (divisor, &mut scales) {
            let squares = &mut squares[..range.len()];
            squares.fill(initial);
            for j in 0..cols {
                let column = column(j);
                let values =
                    &column.dense_values().expect("contiguous column expected")[range.clone()];
                accumulate_lane_squares(squares, means, values);
            }
            scales.extend(squares.iter().map(|&sum| (sum / divisor).sqrt()));
        }
    }
    (centers, scales)
}

fn row_values<M: MatrixRead<F> + ?Sized, F: Scalar>(
    matrix: &M,
    row: usize,
) -> impl Iterator<Item = F> + '_ {
    (0..matrix.ncols()).map(move |j| matrix.get(row, j))
}

#[cold]
#[inline(never)]
fn preserve_constant_row_mean<M: MatrixRead<F> + ?Sized, F: Scalar>(
    matrix: &M,
    row: usize,
    first: F,
    mean: F,
) -> F {
    if row_values(matrix, row).all(|value| value == first) {
        F::zero() + first
    } else {
        mean
    }
}

fn extrema<F: Scalar>(values: impl Iterator<Item = F>) -> (F, F) {
    values
        .fold(None, |extrema: Option<(F, F)>, value| {
            Some(match extrema {
                None => (value, value),
                Some((min, _)) if min.is_nan() || value.is_nan() => (F::nan(), F::nan()),
                Some((min, max)) => (min.min(value), max.max(value)),
            })
        })
        .unwrap_or_else(|| (F::nan(), F::nan()))
}

pub(crate) fn fit<M: MatrixRead<F> + ?Sized, F: Scalar>(
    matrix: &M,
    spec: RowNormalization,
) -> RowNormalizationStats<F> {
    spec.scale.validate_quantile_range();
    let (medians, ranges) = crate::quantiles::row_quantiles(matrix, spec);
    let mean = |i| {
        let cols = matrix.ncols();
        // Keep the ordinary reduction on its hot path. Check for an exact
        // constant only when a different result or signed zero can matter.
        let mean = row_values(matrix, i).sum::<F>() / F::from_usize(cols).unwrap();
        if cols != 0 {
            let first = matrix.get(i, 0);
            if first.is_finite()
                && (first != mean || first == F::zero())
                && (cols == 1 || matrix.get(i, 1) == first)
            {
                return preserve_constant_row_mean(matrix, i, first, mean);
            }
        }
        mean
    };
    let centers = match spec.center {
        Centering::None => None,
        Centering::Mean => Some((0..matrix.nrows()).map(mean).collect::<Vec<_>>()),
        Centering::Min => Some(
            (0..matrix.nrows())
                .map(|i| extrema(row_values(matrix, i)).0)
                .collect(),
        ),
        Centering::Median => medians,
    };
    let scales = match spec.scale {
        Scaling::None => None,
        Scaling::QuantileRange { .. } => ranges,
        scaling => Some(
            (0..matrix.nrows())
                .map(|i| {
                    let centered = || {
                        row_values(matrix, i).map(|value| {
                            centers.as_ref().map_or(value, |centers| value - centers[i])
                        })
                    };
                    match scaling {
                        Scaling::Sd { df } => {
                            let center = if spec.center == Centering::Mean {
                                centers.as_ref().unwrap()[i]
                            } else {
                                mean(i)
                            };
                            let sum = row_values(matrix, i)
                                .map(|value| {
                                    let deviation = value - center;
                                    deviation * deviation
                                })
                                .sum::<F>();
                            (sum / crate::normalization::sd_divisor::<F>(matrix.ncols(), df)).sqrt()
                        }
                        Scaling::Range => {
                            let (min, max) = extrema(row_values(matrix, i));
                            max - min
                        }
                        Scaling::MaxAbs => {
                            centered()
                                .map(|value| value.abs())
                                .fold(F::zero(), |max, value| {
                                    if max.is_nan() || value.is_nan() {
                                        F::nan()
                                    } else {
                                        max.max(value)
                                    }
                                })
                        }
                        Scaling::L1 => centered().map(|value| value.abs()).sum(),
                        Scaling::L2 => centered().map(|value| value * value).sum::<F>().sqrt(),
                        Scaling::None | Scaling::QuantileRange { .. } => unreachable!(),
                    }
                })
                .collect::<Vec<_>>(),
        ),
    };
    (
        centers,
        scales.map(|values| spec.scale.calibrate_quantile_scales(values)),
    )
}
