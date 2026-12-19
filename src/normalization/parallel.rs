use std::ops::Range;

use rayon::prelude::*;

use crate::{Centering, ColumnNormalization, ColumnNormalizationStats, Execution};
#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all",
    feature = "sprs_all"
))]
use crate::{ColumnStats, MatrixShape};
use crate::{Scalar, Scaling, execution::serial_requested};

const SCRATCH_BYTES: usize = 8 * 1024 * 1024;
pub(crate) const MIN_ENTRIES: usize = 256 * 1024;
const MIN_QUANTILE_ENTRIES: usize = 64 * 1024;

pub(crate) fn uses_quantiles(spec: ColumnNormalization) -> bool {
    spec.center == Centering::Median || matches!(spec.scale, Scaling::QuantileRange { .. })
}

pub(crate) fn fit_minimum(spec: ColumnNormalization) -> usize {
    if uses_quantiles(spec) {
        MIN_QUANTILE_ENTRIES
    } else {
        MIN_ENTRIES
    }
}

pub(crate) struct Work {
    pub entries: usize,
    pub minimum: usize,
    pub scratch_per_worker: usize,
}

pub(crate) fn map_ranges<T: Send>(
    lanes: usize,
    work: Work,
    cost: impl Fn(usize) -> usize,
    run: impl Fn(Range<usize>) -> T + Sync,
) -> Option<Vec<T>> {
    let workers = worker_count(lanes, &work)?;

    let total = cost(lanes);
    let mut ranges = Vec::with_capacity(workers);
    let mut start = 0;
    for job in 1..workers {
        let target = total / workers * job;
        let mut lo = start + 1;
        let mut hi = lanes - (workers - job);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if cost(mid) < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        ranges.push(start..lo);
        start = lo;
    }
    ranges.push(start..lanes);
    Some(run_ranges(ranges, run))
}

fn worker_count(lanes: usize, work: &Work) -> Option<usize> {
    if lanes < 2 || work.entries < work.minimum || serial_requested() {
        return None;
    }
    let workers = rayon::current_num_threads()
        .min(8)
        .min(lanes)
        .min(work.entries.div_ceil(work.minimum / 2))
        .min(SCRATCH_BYTES / work.scratch_per_worker.max(1));
    (workers > 1).then_some(workers)
}

fn run_ranges<T: Send>(
    ranges: Vec<Range<usize>>,
    run: impl Fn(Range<usize>) -> T + Sync,
) -> Vec<T> {
    let policy = Execution::serial().with_simd(crate::Simd::current());
    ranges
        .into_par_iter()
        .map(|range| crate::execution::with_serial_scope(&policy, || run(range)))
        .collect()
}

#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "sprs_all",
    feature = "ndarray_all"
))]
pub(crate) fn map_row_ranges<T: Send>(
    rows: usize,
    work: Work,
    stored_in_row: impl Fn(usize) -> usize,
    run: impl Fn(Range<usize>) -> T + Sync,
) -> Option<Vec<T>> {
    let workers = worker_count(rows, &work)?;
    // Walk selected rows once to find the cuts without a prefix buffer.
    let target = work.entries.saturating_add(rows) / workers;
    let mut ranges = Vec::with_capacity(workers);
    let mut start = 0;
    let mut end = 0;
    let mut cumulative = 0usize;
    for job in 1..workers {
        let last = rows - (workers - job);
        while end < last && (end == start || cumulative < target * job) {
            cumulative = cumulative
                .saturating_add(stored_in_row(end))
                .saturating_add(1);
            end += 1;
        }
        ranges.push(start..end);
        start = end;
    }
    ranges.push(start..rows);
    Some(run_ranges(ranges, run))
}

pub(crate) struct SparseWork {
    offsets: Vec<usize>,
    longest: usize,
}

impl SparseWork {
    pub(crate) fn new(lanes: usize, stored: impl Fn(usize) -> usize) -> Self {
        let mut offsets = Vec::with_capacity(lanes + 1);
        offsets.push(0usize);
        let mut longest = 0;
        for lane in 0..lanes {
            let len = stored(lane);
            longest = longest.max(len);
            offsets.push(offsets.last().unwrap().saturating_add(len));
        }
        Self { offsets, longest }
    }

    pub(crate) fn fit_work<F>(&self, spec: ColumnNormalization, needs_buffer: bool) -> Work {
        Work {
            entries: *self.offsets.last().unwrap(),
            minimum: fit_minimum(spec),
            scratch_per_worker: if needs_buffer { self.scratch::<F>() } else { 0 },
        }
    }

    pub(crate) fn scratch<F>(&self) -> usize {
        sparse_scratch::<F>(self.longest)
    }

    pub(crate) fn cost(&self, end: usize) -> usize {
        // Empty lanes still require an output entry.
        self.offsets[end].saturating_add(end)
    }
}

pub(crate) fn sparse_scratch<F>(lane_width: usize) -> usize {
    // Allow for a grown entry buffer, stable-sort scratch, and a value buffer.
    lane_width
        .max(4)
        .saturating_mul(std::mem::size_of::<(usize, F)>())
        .saturating_mul(4)
}

pub(crate) fn fit_parts<F: Scalar + Send, E: Send>(
    lanes: usize,
    spec: ColumnNormalization,
    work: Work,
    cost: impl Fn(usize) -> usize,
    fit_range: impl Fn(Range<usize>) -> Result<ColumnNormalizationStats<F>, E> + Sync,
) -> Option<Result<ColumnNormalizationStats<F>, E>> {
    let center = spec.center != Centering::None;
    let scale = spec.scale != Scaling::None;
    if !center && !scale {
        return None;
    }
    let parts = map_ranges(lanes, work, cost, fit_range)?;
    Some((|| {
        let mut centers = center.then(|| Vec::with_capacity(lanes));
        let mut scales = scale.then(|| Vec::with_capacity(lanes));
        for part in parts {
            let (part_centers, part_scales) = part?;
            if let Some(centers) = &mut centers {
                centers.extend(part_centers.unwrap());
            }
            if let Some(scales) = &mut scales {
                scales.extend(part_scales.unwrap());
            }
        }
        Ok((centers, scales))
    })())
}

#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all",
    feature = "sprs_all"
))]
pub(crate) fn fit_columns<M, F>(
    matrix: &M,
    spec: ColumnNormalization,
    execution: &Execution,
    work: Work,
    cost: impl Fn(usize) -> usize,
    fit_range: impl Fn(Range<usize>) -> Result<ColumnNormalizationStats<F>, M::Error> + Sync,
) -> Result<ColumnNormalizationStats<F>, M::Error>
where
    M: ColumnStats<F> + MatrixShape + ?Sized,
    M::Error: Send,
    F: Scalar + Send,
{
    let _simd = execution.simd().enter();
    spec.scale.validate_quantile_range();
    if !execution.is_serial() {
        if let Some(result) = fit_parts(matrix.ncols(), spec, work, cost, fit_range) {
            return result;
        }
    }
    crate::execution::with_serial_scope(&Execution::serial(), || matrix.normalization_stats(spec))
}

#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all"
))]
pub(crate) fn fit_dense_columns<M, F>(
    matrix: &M,
    spec: ColumnNormalization,
    execution: &Execution,
    fit_range: impl Fn(Range<usize>) -> Result<ColumnNormalizationStats<F>, M::Error> + Sync,
) -> Result<ColumnNormalizationStats<F>, M::Error>
where
    M: ColumnStats<F> + MatrixShape + ?Sized,
    M::Error: Send,
    F: Scalar + Send,
{
    let rows = matrix.nrows();
    let work = Work {
        entries: rows.saturating_mul(matrix.ncols()),
        minimum: fit_minimum(spec),
        scratch_per_worker: if uses_quantiles(spec) {
            rows.saturating_mul(std::mem::size_of::<F>())
        } else {
            0
        },
    };
    fit_columns(
        matrix,
        spec,
        execution,
        work,
        |end| rows.saturating_mul(end),
        fit_range,
    )
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
pub(crate) fn collect_sparse<F, T: Send>(
    (rows, cols): (usize, usize),
    lane_len: impl Fn(usize) -> usize,
    coalesce: bool,
    map: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    if rows.saturating_mul(cols) >= MIN_ENTRIES && !serial_requested() {
        let sparse = SparseWork::new(cols, lane_len);
        let work = sparse.fit_work::<F>(ColumnNormalization::default(), coalesce);
        if let Some(parts) = map_ranges(
            cols,
            work,
            |end| sparse.cost(end),
            |range| range.map(&map).collect::<Vec<_>>(),
        ) {
            return parts.into_iter().flatten().collect();
        }
    }
    (0..cols).map(map).collect()
}

#[cfg(test)]
mod tests {
    use super::{MIN_ENTRIES, SCRATCH_BYTES, Work, map_ranges};

    #[test]
    fn scratch_budget_and_stored_entry_counts_limit_ranges() {
        rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap()
            .install(|| {
                let work = |scratch_per_worker| Work {
                    entries: 8 * MIN_ENTRIES,
                    minimum: MIN_ENTRIES,
                    scratch_per_worker,
                };
                let cost = |end: usize| end.min(4) * 8 + end.saturating_sub(4);
                let ranges = map_ranges(16, work(SCRATCH_BYTES / 3 + 1), cost, |range| {
                    assert!(crate::execution::serial_requested());
                    range
                });
                assert_eq!(ranges.unwrap(), vec![0..3, 3..16]);
                assert!(map_ranges(16, work(SCRATCH_BYTES / 2 + 1), cost, |r| r).is_none());
            });
    }
}
