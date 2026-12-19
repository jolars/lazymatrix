//! Per-matrix execution settings.

use crate::traits::*;
use std::ops::Range;

/// Controls how LazyMatrix schedules work on the CPU.
///
/// [`Execution::default()`](Default::default) lets eligible kernels use the
/// active Rayon pool when the `parallel` feature is enabled. [`Self::serial`]
/// keeps that work on the calling thread. Automatic execution uses Rayon's
/// global pool outside a caller-provided pool. Eligible Zarr scans can use a
/// scoped reader thread. BLAS providers and custom backends control their own
/// threading.
///
/// Attach the setting before fitting to use it for both fitting and products.
///
/// ```
/// # #[cfg(feature = "ndarray_v0_17")]
/// # {
/// use lazymatrix::{ColumnNormalization, Execution, MatVec, MatrixShape};
/// use ndarray::array;
///
/// let data = array![[1.0, 2.0], [3.0, 6.0]];
/// let training = (&data).with_execution(Execution::serial());
/// let design = ColumnNormalization::standardize().fit_apply(training).unwrap();
/// assert_eq!(design.matvec(&array![1.0, 1.0]).unwrap(), array![-2.0, 2.0]);
/// # }
/// ```
#[derive(Clone, Debug, Default)]
pub struct Execution {
    parallelism: Parallelism,
}

#[derive(Clone, Copy, Debug, Default)]
enum Parallelism {
    #[default]
    Auto,
    Serial,
}

impl Execution {
    /// Disable parallel work scheduled by LazyMatrix, including faer kernels.
    pub const fn serial() -> Self {
        Self {
            parallelism: Parallelism::Serial,
        }
    }

    /// Whether this policy explicitly disables parallel execution.
    pub const fn is_serial(&self) -> bool {
        matches!(self.parallelism, Parallelism::Serial)
    }

    // A serial restriction on either side of a composed operator must hold.
    pub(crate) fn restrict<'a>(&'a self, outer: &'a Self) -> &'a Self {
        if self.is_serial() { self } else { outer }
    }
}

/// A matrix or operator with an [`Execution`] policy.
///
/// Created by [`MatrixShape::with_execution`]. The adapter owns its handle,
/// which may itself be a reference. A serial restriction on any layer of
/// a composed operator takes precedence over automatic execution.
///
/// The adapter preserves the underlying matrix's column statistics capabilities.
/// The matrix handle itself need not be thread-safe.
#[derive(Clone, Debug)]
pub struct WithExecution<M: ?Sized> {
    execution: Execution,
    pub(crate) inner: M,
}

impl<M> WithExecution<M> {
    /// Wrap an owned or borrowed matrix without copying its entries.
    pub const fn new(inner: M, execution: Execution) -> Self {
        Self { inner, execution }
    }

    /// Replace the policy on this adapter.
    pub fn with_execution(self, execution: Execution) -> Self {
        Self::new(self.inner, execution)
    }

    /// Recover the original handle without copying data.
    pub fn into_inner(self) -> M {
        self.inner
    }
}

impl<M: ?Sized> WithExecution<M> {
    /// Borrow the original handle without the adapter's policy.
    pub fn as_inner(&self) -> &M {
        &self.inner
    }

    /// Borrow the configured policy.
    pub fn execution(&self) -> &Execution {
        &self.execution
    }
}

impl<M, F> SparseRows<F> for WithExecution<M>
where
    M: SparseRows<F> + ?Sized,
    F: Scalar,
{
    fn sparse_row(&self, i: usize) -> (&[usize], &[F]) {
        self.inner.sparse_row(i)
    }
}

impl<F: Scalar, M: IndexedRowSource<F> + ?Sized> IndexedRowSource<F> for WithExecution<M> {
    const IS_DENSE: bool = M::IS_DENSE;

    fn for_each_indexed_entry(
        &self,
        rows: &[usize],
        visit: impl FnMut(usize, usize, F),
    ) -> Result<(), Self::Error> {
        self.inner.for_each_indexed_entry(rows, visit)
    }

    #[cfg(feature = "parallel")]
    fn shared_indexed_source<'a>(
        &'a self,
    ) -> Option<impl IndexedRowSource<F, Error = std::convert::Infallible> + Sync + 'a>
    where
        F: Send + Sync + 'a,
    {
        if self.execution.is_serial() {
            None
        } else {
            self.inner.shared_indexed_source()
        }
    }

    #[cfg(feature = "parallel")]
    fn shared_indexed_columns<'a>(&'a self) -> Option<impl crate::RawColumns<F> + Sync + 'a>
    where
        F: Send + Sync + 'a,
    {
        if self.execution.is_serial() {
            None
        } else {
            self.inner.shared_indexed_columns()
        }
    }

    #[cfg(feature = "parallel")]
    fn indexed_row_work(&self, row: usize) -> usize {
        self.inner.indexed_row_work(row)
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
        !self.execution.is_serial()
            && self
                .inner
                .try_parallel_indexed_product(rows, transpose, x, out, centers, scales)
    }
}

impl<M: MaterializeDense<F> + ?Sized, F: Scalar> MaterializeDense<F> for WithExecution<M> {
    fn materialize_normalized_into<O: MatrixWrite<F> + ?Sized>(
        &self,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
    ) -> Result<(), Self::Error> {
        with_serial_scope(&self.execution, || {
            self.inner.materialize_normalized_into(centers, scales, out)
        })
    }
}

impl<M: MatrixWrite<F> + ?Sized, F: Scalar> MatrixWrite<F> for WithExecution<M> {
    fn set(&mut self, row: usize, column: usize, value: F) {
        self.inner.set(row, column, value);
    }

    fn write_rows_first(&self) -> Option<bool> {
        self.inner.write_rows_first()
    }

    fn contiguous_entries_mut(&mut self, rows_first: bool, outer: usize) -> Option<&mut [F]> {
        self.inner.contiguous_entries_mut(rows_first, outer)
    }

    #[cfg(feature = "parallel")]
    fn try_parallel_lanes(
        &mut self,
        rows_first: bool,
        visit: &(dyn Fn(usize, &mut dyn VectorViewMut<F>) + Sync),
    ) -> bool
    where
        F: Send + Sync,
    {
        !self.execution.is_serial() && self.inner.try_parallel_lanes(rows_first, visit)
    }
}

impl<M: DenseNormalize<F> + ?Sized, F: Scalar> DenseNormalize<F> for WithExecution<M> {
    fn normalize_in_place(&mut self, centers: Option<&[F]>, scales: Option<&[F]>) {
        let execution = self.execution.clone();
        with_serial_scope(&execution, || {
            self.inner.normalize_in_place(centers, scales)
        });
    }
}

impl<M: ReadBlock<F> + ?Sized, F: Scalar> ReadBlock<F> for WithExecution<M> {
    fn read_block<'buf>(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
        buffer: &'buf mut [F],
    ) -> Result<DenseBlock<'buf, F>, Self::Error> {
        with_serial_scope(&self.execution, || {
            self.inner.read_block(rows, columns, buffer)
        })
    }
}

impl<M: MatrixRead<F> + ?Sized, F: Scalar> MatrixRead<F> for WithExecution<M> {
    fn get(&self, row: usize, column: usize) -> F {
        self.inner.get(row, column)
    }

    fn try_fit_rows(
        &self,
        spec: crate::RowNormalization,
    ) -> Option<crate::RowNormalizationParams<F>>
    where
        F: crate::execution::ParallelData,
    {
        self.inner.try_fit_rows(spec)
    }

    #[cfg(feature = "parallel")]
    fn with_shared_read(&self, visit: &mut dyn FnMut(&(dyn MatrixRead<F> + Sync)))
    where
        F: Send + Sync,
    {
        if !self.execution.is_serial() {
            self.inner.with_shared_read(visit);
        }
    }
}

// Product and reduction traits delegate through several operator layers, including normalization
// and reference adapters. Keep their policy for the duration of synchronous
// dispatch so every backend call observes an enclosing serial restriction.
pub(crate) fn with_serial_scope<T>(execution: &Execution, product: impl FnOnce() -> T) -> T {
    #[cfg(feature = "parallel")]
    if execution.is_serial() {
        struct Restore(bool);
        impl Drop for Restore {
            fn drop(&mut self) {
                FORCE_SERIAL.set(self.0);
            }
        }
        let _restore = Restore(FORCE_SERIAL.replace(true));
        return product();
    }
    let _ = execution;
    product()
}

#[cfg(feature = "parallel")]
std::thread_local! {
    static FORCE_SERIAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(feature = "parallel")]
pub(crate) fn serial_requested() -> bool {
    FORCE_SERIAL.get()
}

#[cfg(feature = "parallel")]
pub(crate) fn vector_work_is_large(work: usize, outputs: usize) -> bool {
    outputs > 1 && work >= 256 * 1024 && !serial_requested()
}

#[cfg(feature = "parallel")]
pub(crate) fn vector_workers(work: usize, outputs: usize) -> Option<usize> {
    if !vector_work_is_large(work, outputs) {
        return None;
    }
    let workers = rayon::current_num_threads()
        .min(outputs)
        .min(work.div_ceil(32 * 1024));
    (workers > 1).then_some(workers)
}

#[cfg(feature = "parallel")]
pub(crate) fn for_each_weighted_output<F: Send>(
    output: &mut [F],
    start: usize,
    workers: usize,
    cost: &(impl Fn(usize) -> usize + Sync),
    write: &(impl Fn(usize, &mut F) + Sync),
) {
    if workers == 1 || output.len() <= 1 {
        for (offset, out) in output.iter_mut().enumerate() {
            write(start + offset, out);
        }
        return;
    }
    let left_workers = workers / 2;
    let first = cost(start);
    let work = cost(start + output.len()) - first;
    let target = first + work / workers * left_workers;
    // Split between outputs so each dot product keeps its reduction order.
    let mut lo = 1;
    let mut hi = output.len() - 1;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if cost(start + mid) < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let (left, right) = output.split_at_mut(lo);
    rayon::join(
        || for_each_weighted_output(left, start, left_workers, cost, write),
        || for_each_weighted_output(right, start + lo, workers - left_workers, cost, write),
    );
}

// Only the data shared with Rayon workers needs thread-safe bounds.
#[cfg(feature = "parallel")]
pub trait ParallelData: Send + Sync {}
#[cfg(feature = "parallel")]
impl<T: Send + Sync + ?Sized> ParallelData for T {}
#[cfg(not(feature = "parallel"))]
pub trait ParallelData {}
#[cfg(not(feature = "parallel"))]
impl<T: ?Sized> ParallelData for T {}
