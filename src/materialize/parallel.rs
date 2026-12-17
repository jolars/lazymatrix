//! Eager conversion over disjoint mutable lanes.

use crate::{MatrixShape, MatrixTraversal, MatrixWrite, Scalar, TraversalLayout};

use super::map_lane;
#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all",
    feature = "sprs_all"
))]
use super::normalized;

const MIN_CELLS: usize = 1 << 20;
#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all"
))]
const MIN_COPY_CELLS: usize = 4 << 20;
const SCRATCH_BYTES: usize = 8 << 20;

fn ready(shape: &(impl MatrixShape + ?Sized)) -> bool {
    shape.nrows().saturating_mul(shape.ncols()) >= MIN_CELLS
        && !crate::execution::serial_requested()
        && !shape.execution_policy().is_serial()
}

pub(crate) fn lane_workers(shape: &(impl MatrixShape + ?Sized), rows_first: bool) -> Option<usize> {
    if !ready(shape) {
        return None;
    }
    let lanes = if rows_first {
        shape.nrows()
    } else {
        shape.ncols()
    };
    let workers = rayon::current_num_threads().min(8).min(lanes);
    (workers > 1).then_some(workers)
}

fn coordinates(rows_first: bool, outer: usize, inner: usize) -> (usize, usize) {
    if rows_first {
        (outer, inner)
    } else {
        (inner, outer)
    }
}

pub(crate) fn map<F: Scalar + Send + Sync>(
    out: &mut (impl MatrixWrite<F> + ?Sized),
    entry: impl Fn(F, usize, usize) -> F + Sync,
) -> bool {
    if !ready(out) {
        return false;
    }
    let rows_first = out.write_rows_first().unwrap_or(false);
    out.try_parallel_lanes(rows_first, &|outer, lane| {
        map_lane(lane, |v, inner| {
            let (i, j) = coordinates(rows_first, outer, inner);
            entry(v, i, j)
        });
    })
}

#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all"
))]
pub(super) fn copy_dense<F: Scalar + Send + Sync>(
    data: &(impl crate::MatrixRead<F> + Sync + ?Sized),
    rows_first: bool,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &mut (impl MatrixWrite<F> + ?Sized),
) -> bool {
    if !ready(out) || out.nrows().saturating_mul(out.ncols()) < MIN_COPY_CELLS {
        return false;
    }
    out.try_parallel_lanes(rows_first, &|outer, lane| {
        map_lane(lane, |_, inner| {
            let (i, j) = coordinates(rows_first, outer, inner);
            normalized(data.get(i, j), j, centers, scales)
        });
    })
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
pub(super) fn copy_sparse<F: Scalar + Send + Sync>(
    csc: bool,
    canonical: bool,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &mut (impl MatrixWrite<F> + ?Sized),
    visit: &(impl Fn(usize, &mut dyn FnMut(usize, F)) + Sync),
) -> bool {
    if !ready(out) || out.write_rows_first().is_none() {
        return false;
    }
    let rows_first = !csc;
    let inner = if csc { out.nrows() } else { out.ncols() };
    let each_seen = if canonical { 0 } else { inner };
    let background_bytes = if csc || !canonical {
        0
    } else {
        inner.saturating_mul(std::mem::size_of::<F>())
    };
    let Some(workers) = lane_workers(out, rows_first) else {
        return false;
    };
    if background_bytes.saturating_add(each_seen.saturating_mul(workers)) > SCRATCH_BYTES {
        return false;
    }
    let background = (!csc && canonical).then(|| {
        (0..inner)
            .map(|j| normalized(F::zero(), j, centers, scales))
            .collect::<Vec<_>>()
    });
    out.try_parallel_lanes(rows_first, &|outer, lane| {
        let transform =
            |value, inner| normalized(value, if csc { outer } else { inner }, centers, scales);
        if canonical {
            if let Some(background) = &background {
                if let Some(values) = lane.contiguous_values_mut() {
                    values.copy_from_slice(background);
                } else {
                    map_lane(lane, |_, i| background[i]);
                }
            } else {
                let missing = transform(F::zero(), 0);
                map_lane(lane, |_, _| missing);
            }
            visit(outer, &mut |i, value| lane.set(i, transform(value, i)));
        } else {
            map_lane(lane, |_, _| F::zero());
            let mut seen = vec![false; inner];
            visit(outer, &mut |i, raw| {
                // The first assignment retains explicitly stored negative zero.
                let value = if seen[i] { lane.get(i) + raw } else { raw };
                seen[i] = true;
                lane.set(i, value);
            });
            map_lane(lane, transform);
        }
    })
}

pub(crate) fn copy_traversal<F: Scalar + Send + Sync>(
    data: &impl MatrixTraversal<F>,
    entry: impl Fn(F, usize, usize) -> F + Sync,
    out: &mut (impl MatrixWrite<F> + ?Sized),
) -> bool {
    if !ready(out) || out.write_rows_first().is_none() {
        return false;
    }
    let Some(source) = data.shared_traversal() else {
        return false;
    };
    let layout = source.traversal_layout();
    let rows_first = match layout {
        TraversalLayout::Full => out.write_rows_first().unwrap(),
        TraversalLayout::SparseRows => true,
        TraversalLayout::SparseColumns => false,
    };
    let inner = if rows_first {
        data.ncols()
    } else {
        data.nrows()
    };
    if layout != TraversalLayout::Full {
        // Traversal coalesces one inner lane per worker.
        let Some(workers) = lane_workers(out, rows_first) else {
            return false;
        };
        let scratch =
            inner.saturating_mul(std::mem::size_of::<F>() + 2 * std::mem::size_of::<usize>() + 1);
        if scratch.saturating_mul(workers) > SCRATCH_BYTES {
            return false;
        }
    }
    out.try_parallel_lanes(rows_first, &|outer, lane| {
        let (rows, columns) = if rows_first {
            (outer..outer + 1, 0..source.ncols())
        } else {
            (0..source.nrows(), outer..outer + 1)
        };
        if layout != TraversalLayout::Full {
            map_lane(lane, |_, inner| {
                let (i, j) = coordinates(rows_first, outer, inner);
                entry(F::zero(), i, j)
            });
        }
        source
            .for_each_entry(rows, columns, |i, j, raw| {
                lane.set(if rows_first { j } else { i }, entry(raw, i, j));
            })
            .unwrap();
    })
}
