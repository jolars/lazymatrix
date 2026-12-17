//! Independent in-memory scans over fitted logical entries.

use std::ops::Range;

use crate::normalization::parallel::{MIN_ENTRIES, SparseWork, Work, map_ranges};
use crate::{MatrixRead, MatrixShape, Scalar, TraversalLayout, VectorView, VectorViewMut};

use super::Source;

pub(crate) fn ready(work: usize, minimum: usize) -> bool {
    work >= minimum && !crate::execution::serial_requested()
}

/// Split on an axis that the storage can scan independently. Coordinates in
/// `run` are relative to the selected outer range, even when it starts mid-matrix.
pub(super) fn map_outer<F: Scalar, T: Send>(
    data: &impl Source<F>,
    outer: Range<usize>,
    inner: usize,
    minimum: usize,
    scratch: usize,
    run: impl Fn(Range<usize>) -> T + Sync,
) -> Option<Vec<T>> {
    if !ready(outer.len().saturating_mul(inner), minimum) {
        return None;
    }
    if data.traversal_layout() == TraversalLayout::Full {
        let work = Work {
            entries: outer.len().saturating_mul(inner),
            minimum,
            scratch_per_worker: scratch,
        };
        map_ranges(outer.len(), work, |end| end.saturating_mul(inner), run)
    } else {
        let sparse = SparseWork::new(outer.len(), |i| data.traversal_lane_work(outer.start + i));
        let work = Work {
            minimum,
            scratch_per_worker: scratch,
            ..sparse.fit_work::<F>(crate::ColumnNormalization::default(), false)
        };
        map_ranges(outer.len(), work, |end| sparse.cost(end), run)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dense_vector<F: Scalar + Send + Sync>(
    data: &(impl MatrixRead<F> + ?Sized),
    rows: Range<usize>,
    columns: Range<usize>,
    transpose: bool,
    alpha: F,
    x: &(impl VectorView<F> + ?Sized),
    beta: F,
    out: &mut (impl VectorViewMut<F> + ?Sized),
    entry: impl Fn(F, usize, usize) -> F + Sync,
) -> bool {
    let (outputs, inputs) = if transpose {
        (&columns, &rows)
    } else {
        (&rows, &columns)
    };
    let entries = inputs.len().saturating_mul(outputs.len());
    if !ready(entries, MIN_ENTRIES) {
        return false;
    }
    let Some(x) = x.contiguous_values() else {
        return false;
    };
    let mut parts = None;
    data.with_shared_read(&mut |data| {
        parts = map_ranges(
            outputs.len(),
            Work {
                entries,
                minimum: MIN_ENTRIES,
                scratch_per_worker: outputs.len().saturating_mul(std::mem::size_of::<F>()),
            },
            |end| end.saturating_mul(inputs.len()),
            |range| {
                range
                    .map(|o| {
                        inputs
                            .clone()
                            .zip(x)
                            .map(|(i, &weight)| {
                                let (row, column) = if transpose {
                                    (i, outputs.start + o)
                                } else {
                                    (outputs.start + o, i)
                                };
                                entry(data.get(row, column), row, column) * weight
                            })
                            .sum::<F>()
                    })
                    .collect::<Vec<_>>()
            },
        );
    });
    write_vector(parts, alpha, beta, out)
}

pub(super) fn write_vector<F: Scalar>(
    parts: Option<Vec<Vec<F>>>,
    alpha: F,
    beta: F,
    out: &mut (impl VectorViewMut<F> + ?Sized),
) -> bool {
    let Some(parts) = parts else {
        return false;
    };
    for (i, value) in parts.into_iter().flatten().enumerate() {
        let value = alpha * value;
        out.set(
            i,
            if beta == F::zero() {
                value
            } else {
                value + beta * out.get(i)
            },
        );
    }
    true
}

/// Adapt a local worker range to an existing serial kernel. The source still
/// reads its original coordinates, including when a panel starts mid-column.
pub(super) struct Window<'a, M> {
    pub data: &'a M,
    pub rows: Range<usize>,
    pub columns: Range<usize>,
}
impl<M: MatrixShape> MatrixShape for Window<'_, M> {
    fn nrows(&self) -> usize {
        self.rows.len()
    }
    fn ncols(&self) -> usize {
        self.columns.len()
    }
}
impl<M: crate::MatrixErrorType> crate::MatrixErrorType for Window<'_, M> {
    type Error = M::Error;
}
impl<M: Source<F>, F: Scalar> Source<F> for Window<'_, M> {
    fn traversal_layout(&self) -> TraversalLayout {
        self.data.traversal_layout()
    }
    fn for_each_entry(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
        mut visit: impl FnMut(usize, usize, F),
    ) -> Result<(), Self::Error> {
        crate::traits::validate_traversal(self, &rows, &columns);
        self.data.for_each_entry(
            self.rows.start + rows.start..self.rows.start + rows.end,
            self.columns.start + columns.start..self.columns.start + columns.end,
            |i, j, v| visit(i - self.rows.start, j - self.columns.start, v),
        )
    }
}

pub(super) struct LogicalRead<'a, M: ?Sized, C> {
    pub data: &'a M,
    pub entry: C,
}
impl<M: MatrixShape + ?Sized, C> MatrixShape for LogicalRead<'_, M, C> {
    fn nrows(&self) -> usize {
        self.data.nrows()
    }
    fn ncols(&self) -> usize {
        self.data.ncols()
    }
}
impl<M: MatrixRead<F> + ?Sized, C: Fn(F, usize, usize) -> F, F: Scalar> MatrixRead<F>
    for LogicalRead<'_, M, C>
{
    fn get(&self, i: usize, j: usize) -> F {
        (self.entry)(self.data.get(i, j), i, j)
    }
}
