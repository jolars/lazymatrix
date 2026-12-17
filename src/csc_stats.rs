//! Column statistics for faer and nalgebra CSC matrices.

use crate::backends::support::coalesced_column_values;
#[cfg(feature = "parallel")]
use crate::{ColumnStats, MatrixShape};
use crate::{Scalar, SparseColumns};

pub(crate) fn reduce<
    F: Scalar + crate::execution::ParallelData,
    T: crate::execution::ParallelData,
>(
    matrix: &(impl SparseColumns<F> + crate::execution::ParallelData),
    coalesce: bool,
    fold: impl Fn(usize, &[F]) -> T + crate::execution::ParallelData,
) -> Vec<T> {
    let reduce = |j| {
        let (rows, values) = matrix.sparse_column(j);
        if coalesce {
            fold(j, &coalesced_column_values(rows, values))
        } else {
            fold(j, values)
        }
    };
    #[cfg(feature = "parallel")]
    return crate::normalization::parallel::collect_sparse::<F, T>(
        (matrix.nrows(), matrix.ncols()),
        |j| matrix.sparse_column(j).0.len(),
        coalesce,
        reduce,
    );
    #[cfg(not(feature = "parallel"))]
    (0..matrix.ncols()).map(reduce).collect()
}

macro_rules! methods {
    ($coalesce:expr) => {
        crate::quantiles::buffered_stats_methods!(crate::quantiles::borrowed_columns);

        fn col_means(&self) -> Result<Vec<F>, Self::Error> {
            let nrows = self.nrows();
            Ok(crate::csc_stats::reduce(self, $coalesce, |_, vals| {
                crate::column_stats::entry_mean(vals.iter().copied(), nrows)
            }))
        }

        fn col_sds(&self, df: usize) -> Result<Vec<F>, Self::Error> {
            let nrows = self.nrows();
            Ok(crate::csc_stats::reduce(self, $coalesce, |_, vals| {
                crate::backends::support::sparse_column_sd(vals, nrows, df)
            }))
        }

        fn col_mins(&self) -> Result<Vec<F>, Self::Error> {
            let nrows = self.nrows();
            Ok(crate::csc_stats::reduce(self, $coalesce, |_, vals| {
                crate::backends::support::min_or_nan(
                    vals.iter()
                        .copied()
                        .chain((vals.len() < nrows).then_some(F::zero())),
                )
            }))
        }

        fn col_ranges(&self) -> Result<Vec<F>, Self::Error> {
            let nrows = self.nrows();
            Ok(crate::csc_stats::reduce(self, $coalesce, |_, vals| {
                crate::backends::support::range_or_nan(
                    vals.iter()
                        .copied()
                        .chain((vals.len() < nrows).then_some(F::zero())),
                )
            }))
        }

        fn col_maxabs(&self) -> Result<Vec<F>, Self::Error> {
            Ok(crate::csc_stats::reduce(self, $coalesce, |_, vals| {
                crate::backends::support::max_or_nan(vals.iter().map(|v| v.abs()))
            }))
        }

        fn col_l1(&self) -> Result<Vec<F>, Self::Error> {
            Ok(crate::csc_stats::reduce(self, $coalesce, |_, vals| {
                vals.iter().map(|value| value.abs()).sum()
            }))
        }

        fn col_l2(&self) -> Result<Vec<F>, Self::Error> {
            Ok(crate::csc_stats::reduce(self, $coalesce, |_, vals| {
                let sum_sq: F = vals.iter().map(|&v| v * v).sum();
                sum_sq.sqrt()
            }))
        }

        fn col_l2_centered(&self, centers: &[F]) -> Result<Vec<F>, Self::Error> {
            assert_eq!(
                centers.len(),
                self.ncols(),
                "col_l2_centered: length mismatch"
            );
            let nrows = self.nrows();
            Ok(crate::csc_stats::reduce(self, $coalesce, |j, vals| {
                let c = centers[j];
                let nnz = vals.len();
                let stored: F = vals.iter().map(|&v| (v - c) * (v - c)).sum();
                let implicit = if nnz < nrows {
                    F::from_usize(nrows - nnz).unwrap() * c * c
                } else {
                    F::zero()
                };
                (stored + implicit).sqrt()
            }))
        }

        fn col_l1_centered(&self, centers: &[F]) -> Result<Vec<F>, Self::Error> {
            assert_eq!(
                centers.len(),
                self.ncols(),
                "col_l1_centered: length mismatch"
            );
            let nrows = self.nrows();
            Ok(crate::csc_stats::reduce(self, $coalesce, |j, vals| {
                let center = centers[j];
                let stored: F = vals.iter().map(|&value| (value - center).abs()).sum();
                if vals.len() < nrows {
                    stored + F::from_usize(nrows - vals.len()).unwrap() * center.abs()
                } else {
                    stored
                }
            }))
        }

        fn col_maxabs_centered(&self, centers: &[F]) -> Result<Vec<F>, Self::Error> {
            assert_eq!(
                centers.len(),
                self.ncols(),
                "col_maxabs_centered: length mismatch"
            );
            let nrows = self.nrows();
            Ok(crate::csc_stats::reduce(self, $coalesce, |j, vals| {
                let c = centers[j];
                if vals.len() < nrows {
                    crate::backends::support::max_or_nan(
                        vals.iter()
                            .map(|&v| (v - c).abs())
                            .chain(std::iter::once(c.abs())),
                    )
                } else {
                    crate::backends::support::max_or_nan(vals.iter().map(|&v| (v - c).abs()))
                }
            }))
        }
    };
}
pub(crate) use methods;

#[cfg(feature = "parallel")]
pub(crate) fn fit_ranges<M, F, const COALESCE: bool>(
    matrix: &M,
    spec: crate::ColumnNormalization,
    execution: &crate::Execution,
    stored_values: usize,
) -> Result<crate::ColumnNormalizationStats<F>, std::convert::Infallible>
where
    M: crate::ColumnStats<F, Error = std::convert::Infallible> + SparseColumns<F> + Sync,
    F: Scalar + Send + Sync,
{
    use crate::normalization::parallel::{SparseWork, fit_columns, fit_minimum, uses_quantiles};

    spec.scale.validate_quantile_range();
    if execution.is_serial()
        || crate::execution::serial_requested()
        || stored_values < fit_minimum(spec)
        || matrix.ncols() < 2
    {
        return crate::execution::with_serial_scope(&crate::Execution::serial(), || {
            matrix.normalization_stats(spec)
        });
    }
    let sparse = SparseWork::new(matrix.ncols(), |j| matrix.sparse_column(j).0.len());
    fit_columns(
        matrix,
        spec,
        execution,
        sparse.fit_work::<F>(spec, COALESCE || uses_quantiles(spec)),
        |end| sparse.cost(end),
        |columns| ColumnRange::<_, COALESCE> { matrix, columns }.normalization_stats(spec),
    )
}

#[cfg(feature = "parallel")]
struct ColumnRange<'a, M, const COALESCE: bool> {
    matrix: &'a M,
    columns: std::ops::Range<usize>,
}

#[cfg(feature = "parallel")]
impl<M: crate::MatrixShape, const COALESCE: bool> crate::MatrixShape
    for ColumnRange<'_, M, COALESCE>
{
    fn nrows(&self) -> usize {
        self.matrix.nrows()
    }

    fn ncols(&self) -> usize {
        self.columns.len()
    }
}

#[cfg(feature = "parallel")]
impl<M, const COALESCE: bool> crate::MatrixErrorType for ColumnRange<'_, M, COALESCE> {
    type Error = std::convert::Infallible;
}

#[cfg(feature = "parallel")]
impl<M: SparseColumns<F>, F: Scalar, const COALESCE: bool> SparseColumns<F>
    for ColumnRange<'_, M, COALESCE>
{
    fn sparse_column(&self, j: usize) -> (&[usize], &[F]) {
        assert!(j < self.columns.len(), "column index out of bounds");
        self.matrix.sparse_column(self.columns.start + j)
    }
}

#[cfg(feature = "parallel")]
impl<M: SparseColumns<F> + Sync, F: Scalar + Send + Sync, const COALESCE: bool>
    crate::ColumnStats<F> for ColumnRange<'_, M, COALESCE>
{
    methods!(COALESCE);
}
