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

fn row_values<M: MatrixRead<F> + ?Sized, F: Scalar>(
    matrix: &M,
    row: usize,
) -> impl Iterator<Item = F> + '_ {
    (0..matrix.ncols()).map(move |j| matrix.get(row, j))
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
    let mean = |i| row_values(matrix, i).sum::<F>() / F::from_usize(matrix.ncols()).unwrap();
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
