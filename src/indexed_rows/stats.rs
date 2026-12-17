use super::IndexedRows;
use crate::{
    Centering, ColumnNormalization, ColumnNormalizationStats, ColumnStats, IndexedRowSource,
    MatrixShape, QuantileRange, Scalar, Scaling,
};

#[derive(Clone, Copy)]
struct Summary<F> {
    sum: F,
    l1: F,
    squared: F,
    maxabs: F,
    min: F,
    max: F,
    count: usize,
}

impl<F: Scalar> Summary<F> {
    fn new() -> Self {
        Self {
            sum: F::zero(),
            l1: F::zero(),
            squared: F::zero(),
            maxabs: F::zero(),
            min: F::infinity(),
            max: F::neg_infinity(),
            count: 0,
        }
    }
    fn add(&mut self, value: F, count: usize) {
        if count == 0 {
            return;
        }
        let weight = F::from_usize(count).unwrap();
        self.sum = self.sum + weight * value;
        self.l1 = self.l1 + weight * value.abs();
        self.squared = self.squared + (weight * value) * value;
        if value.is_nan() {
            self.min = F::nan();
            self.max = F::nan();
            self.maxabs = F::nan();
        } else {
            self.min = if self.min.is_nan() {
                self.min
            } else {
                self.min.min(value)
            };
            self.max = if self.max.is_nan() {
                self.max
            } else {
                self.max.max(value)
            };
            self.maxabs = if self.maxabs.is_nan() {
                self.maxabs
            } else {
                self.maxabs.max(value.abs())
            };
        }
        self.count += count;
    }
    #[cfg(all(
        feature = "parallel",
        any(
            feature = "faer_all",
            feature = "nalgebra_all",
            feature = "ndarray_all",
            feature = "sprs_all"
        )
    ))]
    fn merge(&mut self, other: Self) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = other;
            return;
        }
        self.sum = self.sum + other.sum;
        self.l1 = self.l1 + other.l1;
        self.squared = self.squared + other.squared;
        self.min = crate::backends::support::min_or_nan([self.min, other.min].into_iter());
        self.max = if self.max.is_nan() || other.max.is_nan() {
            F::nan()
        } else {
            self.max.max(other.max)
        };
        self.maxabs = crate::backends::support::max_or_nan([self.maxabs, other.maxabs].into_iter());
        self.count += other.count;
    }
}

impl<M: IndexedRowSource<F>, F: Scalar + crate::execution::ParallelData> IndexedRows<'_, M, F> {
    fn summaries(&self, centers: Option<&[F]>) -> Result<Vec<Summary<F>>, M::Error> {
        if let Some(c) = centers {
            assert_eq!(c.len(), self.ncols(), "center length mismatch");
        }
        let centered = |value: F, j| centers.map_or(value, |c| value - c[j]);
        #[cfg(all(
            feature = "parallel",
            any(
                feature = "faer_all",
                feature = "nalgebra_all",
                feature = "ndarray_all",
                feature = "sprs_all"
            )
        ))]
        if !crate::execution::serial_requested()
            && self.nrows().saturating_mul(self.ncols())
                >= crate::normalization::parallel::MIN_ENTRIES
        {
            if let Some(source) = self.source.shared_indexed_source() {
                if let Some(states) = parallel_summaries(&source, self.rows, centers) {
                    return Ok(states);
                }
            }
        }

        #[cfg(all(
            feature = "parallel",
            any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all")
        ))]
        if !self.rows.is_empty() && !crate::execution::serial_requested() {
            if let Some(source) = self.source.shared_indexed_columns() {
                if let Some(states) = parallel_csc_summaries(&source, self.rows, centers) {
                    return Ok(states);
                }
            }
        }

        let mut states = summarize(&self.source, self.rows, centered)?;
        add_implicit(&mut states, self.nrows(), centered);
        Ok(states)
    }

    fn quantiles(
        &self,
        request: crate::quantiles::Request,
    ) -> Result<ColumnNormalizationStats<F>, M::Error> {
        let mut counts = vec![0; self.ncols()];
        crate::quantiles::stream(self.nrows(), self.ncols(), request, |visit| {
            counts.fill(0);
            self.source
                .for_each_indexed_entry(self.rows, |_, j, value| {
                    counts[j] += 1;
                    visit(j, value, 1);
                })?;
            for (j, &count) in counts.iter().enumerate() {
                visit(j, F::zero(), self.nrows() - count);
            }
            Ok(())
        })
    }

    fn sds_with_means(&self, df: usize, means: &[F]) -> Result<Vec<F>, M::Error> {
        let divisor = crate::normalization::sd_divisor::<F>(self.nrows(), df);
        Ok(self
            .summaries(Some(means))?
            .into_iter()
            .map(|s| (s.squared / divisor).sqrt())
            .collect())
    }
}

#[inline]
fn summarize<M: IndexedRowSource<F>, F: Scalar>(
    source: &M,
    rows: &[usize],
    centered: impl Fn(F, usize) -> F,
) -> Result<Vec<Summary<F>>, M::Error> {
    let mut states = vec![Summary::new(); source.ncols()];
    if !rows.is_empty() && !states.is_empty() {
        source.for_each_indexed_entry(rows, |_, j, value| {
            states[j].add(centered(value, j), 1);
        })?;
    }
    Ok(states)
}

fn add_implicit<F: Scalar>(
    states: &mut [Summary<F>],
    nrows: usize,
    centered: impl Fn(F, usize) -> F,
) {
    for (j, state) in states.iter_mut().enumerate() {
        state.add(centered(F::zero(), j), nrows - state.count);
    }
}

#[cfg(all(
    feature = "parallel",
    any(
        feature = "faer_all",
        feature = "nalgebra_all",
        feature = "ndarray_all",
        feature = "sprs_all"
    )
))]
fn parallel_summaries<M, F>(
    source: &M,
    rows: &[usize],
    centers: Option<&[F]>,
) -> Option<Vec<Summary<F>>>
where
    M: IndexedRowSource<F, Error = std::convert::Infallible> + Sync,
    F: Scalar + Send + Sync,
{
    use crate::normalization::parallel::{MIN_ENTRIES, Work, map_ranges, map_row_ranges};

    let centered = |value: F, j| centers.map_or(value, |c| value - c[j]);
    let ncols = source.ncols();
    let scratch_per_column = std::mem::size_of::<Summary<F>>()
        + if M::IS_DENSE {
            0
        } else {
            std::mem::size_of::<F>() + 2 * std::mem::size_of::<usize>() + 1
        };
    let entries = if M::IS_DENSE {
        rows.len().saturating_mul(ncols)
    } else {
        rows.iter()
            .map(|&i| source.indexed_row_work(i))
            .fold(0, usize::saturating_add)
    };
    let work = Work {
        entries,
        minimum: MIN_ENTRIES,
        scratch_per_worker: ncols.saturating_mul(scratch_per_column),
    };
    let run = |range: std::ops::Range<usize>| summarize(source, &rows[range], centered).unwrap();
    let parts = if M::IS_DENSE {
        map_ranges(rows.len(), work, |end| end.saturating_mul(ncols), run)
    } else {
        map_row_ranges(rows.len(), work, |i| source.indexed_row_work(rows[i]), run)
    }?;
    let mut parts = parts.into_iter();
    let mut states = parts.next().unwrap();
    for other in parts {
        for (state, other) in states.iter_mut().zip(other) {
            state.merge(other);
        }
    }

    if centers.is_none() {
        let nrows = F::from_usize(rows.len()).unwrap();
        let limit = F::max_value() / nrows;
        let error = F::epsilon() * nrows;
        if states.iter().any(|s| {
            s.count != 0
                && (!s.sum.is_finite()
                    || s.min.abs() > limit
                    || s.max.abs() > limit
                    || (s.min < F::zero() && s.max > F::zero() && s.sum.abs() <= error * s.l1))
        }) {
            return None;
        }
    }
    add_implicit(&mut states, rows.len(), centered);
    Some(states)
}

#[cfg(all(
    feature = "parallel",
    any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all")
))]
fn parallel_csc_summaries<M, F>(
    source: &M,
    rows: &[usize],
    centers: Option<&[F]>,
) -> Option<Vec<Summary<F>>>
where
    M: crate::RawColumns<F> + Sync,
    F: Scalar + Send + Sync,
{
    use crate::RawColumn;
    use crate::indexed_rows_kernels::Accumulator;
    use crate::normalization::parallel::{SparseWork, Work, map_ranges};

    if source.ncols() < 2 {
        return None;
    }
    let sparse = SparseWork::new(source.ncols(), |j| source.raw_column(j).stored_len());
    let base = sparse.fit_work::<F>(ColumnNormalization::default(), false);
    let work = Work {
        // Each task coalesces one selected column at a time.
        scratch_per_worker: rows
            .len()
            .saturating_mul(std::mem::size_of::<F>() + 2 * std::mem::size_of::<usize>() + 1),
        ..base
    };
    let parts = map_ranges(
        source.ncols(),
        work,
        |end| sparse.cost(end),
        |cols| {
            let mut scratch = Accumulator::new(rows.len());
            cols.map(|j| {
                let column = source.raw_column(j);
                column.for_each_stored(|i, value| {
                    if let Ok(local) = rows.binary_search(&i) {
                        scratch.add(local, value);
                    }
                });
                let center = |value: F| centers.map_or(value, |c| value - c[j]);
                let mut state = Summary::new();
                scratch.drain(|_, value| state.add(center(value), 1));
                state.add(center(F::zero()), rows.len() - state.count);
                state
            })
            .collect::<Vec<_>>()
        },
    )?;
    Some(parts.into_iter().flatten().collect())
}

impl<M: IndexedRowSource<F>, F: Scalar + crate::execution::ParallelData> ColumnStats<F>
    for IndexedRows<'_, M, F>
{
    #[cfg(feature = "parallel")]
    fn normalization_stats_with_execution(
        &self,
        spec: ColumnNormalization,
        execution: &crate::Execution,
    ) -> Result<ColumnNormalizationStats<F>, Self::Error> {
        crate::execution::with_serial_scope(execution, || self.normalization_stats(spec))
    }

    fn normalization_stats(
        &self,
        spec: ColumnNormalization,
    ) -> Result<ColumnNormalizationStats<F>, Self::Error> {
        if spec.center == Centering::Mean && matches!(spec.scale, Scaling::Sd { .. }) {
            let centers = self.col_means()?;
            let Scaling::Sd { df } = spec.scale else {
                unreachable!()
            };
            let scales = self.sds_with_means(df, &centers)?;
            return Ok((Some(centers), Some(scales)));
        }
        crate::quantiles::fit(self, spec, |request| self.quantiles(request))
    }
    fn col_medians(&self) -> Result<Vec<F>, Self::Error> {
        Ok(self
            .quantiles(crate::quantiles::Request::median())?
            .0
            .unwrap())
    }
    fn col_quantile_ranges(&self, range: QuantileRange) -> Result<Vec<F>, Self::Error> {
        Ok(self
            .quantiles(crate::quantiles::Request::range(range))?
            .1
            .unwrap())
    }
    fn col_means(&self) -> Result<Vec<F>, Self::Error> {
        Ok(self
            .summaries(None)?
            .into_iter()
            .map(|s| crate::column_stats::mean_from_extrema(s.min, s.max, s.sum, self.nrows()))
            .collect())
    }
    fn col_sds(&self, df: usize) -> Result<Vec<F>, Self::Error> {
        self.sds_with_means(df, &self.col_means()?)
    }
    fn col_mins(&self) -> Result<Vec<F>, Self::Error> {
        Ok(self
            .summaries(None)?
            .into_iter()
            .map(|s| if s.count == 0 { F::nan() } else { s.min })
            .collect())
    }
    fn col_ranges(&self) -> Result<Vec<F>, Self::Error> {
        Ok(self
            .summaries(None)?
            .into_iter()
            .map(|s| {
                if s.count == 0 {
                    F::nan()
                } else {
                    s.max - s.min
                }
            })
            .collect())
    }
    fn col_maxabs(&self) -> Result<Vec<F>, Self::Error> {
        Ok(self
            .summaries(None)?
            .into_iter()
            .map(|s| s.maxabs)
            .collect())
    }
    fn col_l1(&self) -> Result<Vec<F>, Self::Error> {
        Ok(self.summaries(None)?.into_iter().map(|s| s.l1).collect())
    }
    fn col_l2(&self) -> Result<Vec<F>, Self::Error> {
        Ok(self
            .summaries(None)?
            .into_iter()
            .map(|s| s.squared.sqrt())
            .collect())
    }
    fn col_l1_centered(&self, centers: &[F]) -> Result<Vec<F>, Self::Error> {
        Ok(self
            .summaries(Some(centers))?
            .into_iter()
            .map(|s| s.l1)
            .collect())
    }
    fn col_l2_centered(&self, centers: &[F]) -> Result<Vec<F>, Self::Error> {
        Ok(self
            .summaries(Some(centers))?
            .into_iter()
            .map(|s| s.squared.sqrt())
            .collect())
    }
    fn col_maxabs_centered(&self, centers: &[F]) -> Result<Vec<F>, Self::Error> {
        Ok(self
            .summaries(Some(centers))?
            .into_iter()
            .map(|s| s.maxabs)
            .collect())
    }
}
