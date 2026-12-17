use std::ops::Deref;

use sprs::{CsMatBase, CsMatViewI, SpIndex};

use crate::backends::support::{max_or_nan, min_or_nan, range_or_nan};
use crate::execution::ParallelData;
use crate::{ColumnStats, Scalar, Scaling};

fn quantiles<F: Scalar, I: SpIndex, Iptr: SpIndex>(
    matrix: CsMatViewI<'_, F, I, Iptr>,
    request: crate::quantiles::Request,
) -> crate::ColumnNormalizationStats<F> {
    if matrix.is_csc() {
        crate::quantiles::columns(matrix.rows(), matrix.cols(), request, |j, entries| {
            entries.extend(
                matrix
                    .outer_view(j)
                    .unwrap()
                    .iter()
                    .map(|(i, &value)| (i, value)),
            );
        })
    } else {
        crate::quantiles::sparse_rows(matrix.rows(), matrix.cols(), request, |i, visit| {
            for (j, &value) in matrix.outer_view(i).unwrap().iter() {
                visit(j, value);
            }
        })
    }
}

// CSR accumulates all columns in one scan; CSC reduces independent borrowed
// slices without allocating a converted sparse matrix.
#[cfg(feature = "parallel")]
impl<F: Scalar, I: SpIndex, Iptr: SpIndex> crate::csr_stats::Source<F>
    for CsMatViewI<'_, F, I, Iptr>
{
    type Index = I;
    const CANONICAL: bool = true;

    fn row(&self, i: usize) -> (&[I], &[F]) {
        self.outer_view(i).unwrap().into_raw_storage()
    }

    fn index(i: I) -> usize {
        i.index()
    }

    fn stored_entries(&self) -> usize {
        self.nnz()
    }

    fn occupied_offset(&self, i: usize) -> Option<usize> {
        Some(self.indptr().index(i).index())
    }
}

fn reduce_columns<F, I, Iptr, T>(
    matrix: CsMatViewI<'_, F, I, Iptr>,
    init: impl Fn(usize) -> T + ParallelData,
    fold: impl Fn(usize, T, F) -> T + ParallelData,
    _merge: Option<fn(T, T) -> T>,
    finish: impl Fn(usize, T, usize) -> F + ParallelData,
) -> Vec<F>
where
    F: Scalar + ParallelData,
    I: SpIndex,
    Iptr: SpIndex,
    T: Copy + ParallelData,
{
    if matrix.is_csc() {
        let reduce = |j| {
            let range = matrix.indptr().outer_inds_sz(j);
            let values = &matrix.data()[range];
            let state = values.iter().fold(init(j), |state, &v| fold(j, state, v));
            finish(j, state, matrix.rows() - values.len())
        };
        #[cfg(feature = "parallel")]
        return crate::normalization::parallel::collect_sparse::<F, F>(
            (matrix.rows(), matrix.cols()),
            |j| matrix.indptr().outer_inds_sz(j).len(),
            false,
            reduce,
        );
        #[cfg(not(feature = "parallel"))]
        (0..matrix.cols()).map(reduce).collect()
    } else {
        #[cfg(feature = "parallel")]
        if let Some(merge) = _merge {
            if let Some((states, counts)) =
                crate::csr_stats::try_parallel(&matrix, &init, &fold, merge)
            {
                return states
                    .into_iter()
                    .zip(counts)
                    .enumerate()
                    .map(|(j, (state, count))| finish(j, state, matrix.rows() - count))
                    .collect();
            }
        }
        let mut states: Vec<_> = (0..matrix.cols()).map(&init).collect();
        let mut counts = vec![0; matrix.cols()];
        for row in matrix.outer_iterator() {
            for (j, &value) in row.iter() {
                states[j] = fold(j, states[j], value);
                counts[j] += 1;
            }
        }
        states
            .into_iter()
            .enumerate()
            .map(|(j, state)| finish(j, state, matrix.rows() - counts[j]))
            .collect()
    }
}

impl<F, I, IP, IS, DS, Iptr> ColumnStats<F> for CsMatBase<F, I, IP, IS, DS, Iptr>
where
    F: Scalar + crate::execution::ParallelData,
    I: SpIndex,
    Iptr: SpIndex,
    IP: Deref<Target = [Iptr]>,
    IS: Deref<Target = [I]>,
    DS: Deref<Target = [F]>,
{
    #[cfg(feature = "parallel")]
    fn normalization_stats_with_execution(
        &self,
        spec: crate::ColumnNormalization,
        execution: &crate::Execution,
    ) -> Result<crate::ColumnNormalizationStats<F>, Self::Error> {
        use crate::normalization::parallel::{
            SparseWork, fit_columns, fit_minimum, uses_quantiles,
        };

        spec.scale.validate_quantile_range();
        if self.is_csr() {
            return crate::execution::with_serial_scope(execution, || {
                self.normalization_stats(spec)
            });
        }
        if execution.is_serial()
            || crate::execution::serial_requested()
            || self.nnz() < fit_minimum(spec)
            || self.cols() < 2
        {
            return crate::execution::with_serial_scope(&crate::Execution::serial(), || {
                self.normalization_stats(spec)
            });
        }
        let matrix = self.view();
        let pointers = matrix.indptr();
        let sparse = SparseWork::new(matrix.cols(), |j| pointers.outer_inds_sz(j).len());
        fit_columns(
            &matrix,
            spec,
            execution,
            sparse.fit_work::<F>(spec, uses_quantiles(spec)),
            |end| sparse.cost(end),
            |columns| matrix.slice_outer_rbr(columns).normalization_stats(spec),
        )
    }

    fn normalization_stats(
        &self,
        spec: crate::ColumnNormalization,
    ) -> Result<crate::ColumnNormalizationStats<F>, Self::Error> {
        if let (true, crate::Centering::Mean, Scaling::Sd { df }) =
            (self.is_csr(), spec.center, spec.scale)
        {
            let means = self.col_means()?;
            let scales = sds_with_means(self.view(), df, &means);
            return Ok((Some(means), Some(scales)));
        }
        crate::quantiles::fit(self, spec, |request| Ok(quantiles(self.view(), request)))
    }

    fn col_medians(&self) -> Result<Vec<F>, Self::Error> {
        #[cfg(feature = "parallel")]
        if self.is_csc() {
            return self
                .normalization_stats_with_execution(
                    crate::ColumnNormalization::new(crate::Centering::Median, crate::Scaling::None),
                    &crate::Execution::default(),
                )
                .map(|(medians, _)| medians.unwrap());
        }
        Ok(quantiles(self.view(), crate::quantiles::Request::median())
            .0
            .unwrap())
    }

    fn col_quantile_ranges(&self, range: crate::QuantileRange) -> Result<Vec<F>, Self::Error> {
        #[cfg(feature = "parallel")]
        if self.is_csc() {
            return self
                .normalization_stats_with_execution(
                    crate::ColumnNormalization::new(
                        crate::Centering::None,
                        crate::Scaling::QuantileRange {
                            range,
                            unit_variance: false,
                        },
                    ),
                    &crate::Execution::default(),
                )
                .map(|(_, ranges)| ranges.unwrap());
        }
        Ok(
            quantiles(self.view(), crate::quantiles::Request::range(range))
                .1
                .unwrap(),
        )
    }

    fn col_means(&self) -> Result<Vec<F>, Self::Error> {
        let nrows = self.rows();
        if self.is_csc() {
            let matrix = self.view();
            let pointers = matrix.indptr();
            let reduce = |j| {
                let values = &matrix.data()[pointers.outer_inds_sz(j)];
                crate::column_stats::entry_mean(values.iter().copied(), nrows)
            };
            #[cfg(feature = "parallel")]
            return Ok(crate::normalization::parallel::collect_sparse::<F, F>(
                (nrows, matrix.cols()),
                |j| pointers.outer_inds_sz(j).len(),
                false,
                reduce,
            ));
            #[cfg(not(feature = "parallel"))]
            return Ok((0..matrix.cols()).map(reduce).collect());
        }
        #[cfg(feature = "parallel")]
        if let Some(means) = crate::csr_stats::try_means(&self.view()) {
            return Ok(means);
        }
        let nrows = self.rows();
        Ok(reduce_columns(
            self.view(),
            |_| crate::column_stats::ColumnMean::new(),
            |_, mut mean, value| {
                mean.add(value);
                mean
            },
            None,
            |_, mean, missing| mean.finish(nrows, missing),
        ))
    }

    fn col_sds(&self, df: usize) -> Result<Vec<F>, Self::Error> {
        Ok(sds_with_means(self.view(), df, &self.col_means()?))
    }

    fn col_mins(&self) -> Result<Vec<F>, Self::Error> {
        Ok(reduce_columns(
            self.view(),
            |_| None,
            |_, minimum: Option<F>, v| Some(min_or_nan(minimum.into_iter().chain([v]))),
            Some(crate::csr_stats::merge_min),
            |_, minimum, missing| {
                min_or_nan(
                    minimum
                        .into_iter()
                        .chain((missing > 0).then_some(F::zero())),
                )
            },
        ))
    }

    fn col_ranges(&self) -> Result<Vec<F>, Self::Error> {
        Ok(reduce_columns(
            self.view(),
            |_| None,
            |_, extrema: Option<(F, F)>, v| {
                Some(match extrema {
                    None => (v, v),
                    Some((lo, hi)) if lo.is_nan() || hi.is_nan() || v.is_nan() => {
                        (F::nan(), F::nan())
                    }
                    Some((lo, hi)) => (lo.min(v), hi.max(v)),
                })
            },
            Some(crate::csr_stats::merge_extrema),
            |_, extrema, missing| {
                range_or_nan(
                    extrema
                        .into_iter()
                        .flat_map(|(lo, hi)| [lo, hi])
                        .chain((missing > 0).then_some(F::zero())),
                )
            },
        ))
    }

    fn col_maxabs(&self) -> Result<Vec<F>, Self::Error> {
        Ok(reduce_columns(
            self.view(),
            |_| F::zero(),
            |_, maximum, v| max_or_nan([maximum, v.abs()].into_iter()),
            Some(|a, b| max_or_nan([a, b].into_iter())),
            |_, maximum, _| maximum,
        ))
    }

    fn col_l1(&self) -> Result<Vec<F>, Self::Error> {
        Ok(reduce_columns(
            self.view(),
            |_| F::zero(),
            |_, sum, v| sum + v.abs(),
            Some(|a, b| a + b),
            |_, sum, _| sum,
        ))
    }

    fn col_l2(&self) -> Result<Vec<F>, Self::Error> {
        Ok(reduce_columns(
            self.view(),
            |_| F::zero(),
            |_, sum, v| sum + v * v,
            Some(|a, b| a + b),
            |_, sum, _| sum.sqrt(),
        ))
    }

    fn col_l1_centered(&self, centers: &[F]) -> Result<Vec<F>, Self::Error> {
        assert_eq!(
            centers.len(),
            self.cols(),
            "col_l1_centered: length mismatch"
        );
        Ok(reduce_columns(
            self.view(),
            |_| F::zero(),
            |j, sum, v| sum + (v - centers[j]).abs(),
            Some(|a, b| a + b),
            |j, sum, missing| {
                if missing == 0 {
                    sum
                } else {
                    sum + F::from_usize(missing).unwrap() * centers[j].abs()
                }
            },
        ))
    }

    fn col_l2_centered(&self, centers: &[F]) -> Result<Vec<F>, Self::Error> {
        assert_eq!(
            centers.len(),
            self.cols(),
            "col_l2_centered: length mismatch"
        );
        Ok(reduce_columns(
            self.view(),
            |_| F::zero(),
            |j, sum, v| {
                let delta = v - centers[j];
                sum + delta * delta
            },
            Some(|a, b| a + b),
            |j, sum, missing| {
                let implicit = if missing == 0 {
                    F::zero()
                } else {
                    F::from_usize(missing).unwrap() * centers[j] * centers[j]
                };
                (sum + implicit).sqrt()
            },
        ))
    }

    fn col_maxabs_centered(&self, centers: &[F]) -> Result<Vec<F>, Self::Error> {
        assert_eq!(
            centers.len(),
            self.cols(),
            "col_maxabs_centered: length mismatch"
        );
        Ok(reduce_columns(
            self.view(),
            |_| F::zero(),
            |j, maximum, v| max_or_nan([maximum, (v - centers[j]).abs()].into_iter()),
            Some(|a, b| max_or_nan([a, b].into_iter())),
            |j, maximum, missing| {
                max_or_nan(
                    std::iter::once(maximum).chain((missing > 0).then_some(centers[j].abs())),
                )
            },
        ))
    }
}

fn sds_with_means<F: Scalar + ParallelData, I: SpIndex, Iptr: SpIndex>(
    matrix: CsMatViewI<'_, F, I, Iptr>,
    df: usize,
    means: &[F],
) -> Vec<F> {
    let n = crate::normalization::sd_divisor::<F>(matrix.rows(), df);
    reduce_columns(
        matrix,
        |_| F::zero(),
        |j, sum, v| {
            let delta = v - means[j];
            sum + delta * delta
        },
        Some(|a, b| a + b),
        |j, sum, missing| {
            let implicit = if missing == 0 {
                F::zero()
            } else {
                F::from_usize(missing).unwrap() * means[j] * means[j]
            };
            ((sum + implicit) / n).sqrt()
        },
    )
}
