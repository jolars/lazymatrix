//! Per-matrix execution settings.

use crate::traits::*;
use std::ops::Range;

/// Controls selection of LazyMatrix's runtime-specialized CPU kernels.
///
/// This policy is independent of threading. It does not change compiler
/// vectorization, target features enabled at build time, or external libraries
/// such as BLAS. It does not guarantee bitwise reproducibility.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Simd {
    /// Let each operation choose an implementation for the input and CPU.
    #[default]
    Auto,
    /// Use portable implementations instead of runtime-selected SIMD kernels.
    Portable,
}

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
    simd: Simd,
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
            simd: Simd::Auto,
        }
    }

    /// Whether this policy explicitly disables parallel execution.
    pub const fn is_serial(&self) -> bool {
        matches!(self.parallelism, Parallelism::Serial)
    }

    /// Select a SIMD policy without changing thread scheduling.
    ///
    /// ```
    /// use lazymatrix::{Execution, Simd};
    /// let policy = Execution::serial().with_simd(Simd::Portable);
    /// assert!(policy.is_serial());
    /// assert_eq!(policy.simd(), Simd::Portable);
    /// ```
    pub const fn with_simd(mut self, simd: Simd) -> Self {
        self.simd = simd;
        self
    }

    /// Return the configured SIMD policy.
    pub const fn simd(&self) -> Simd {
        self.simd
    }

    pub(crate) fn restrict(&self, outer: &Self) -> Self {
        let mut policy = self.clone();
        if outer.is_serial() {
            policy.parallelism = Parallelism::Serial;
        }
        if outer.simd == Simd::Portable {
            policy.simd = Simd::Portable;
        }
        policy
    }
}

/// A matrix or operator with an [`Execution`] policy.
///
/// Created by [`MatrixShape::with_execution`]. The adapter owns its handle,
/// which may itself be a reference. A serial restriction on any layer of
/// a composed operator takes precedence over automatic execution. Likewise,
/// a portable SIMD restriction on any layer takes precedence over automatic
/// kernel selection. Raw storage extracted from an adapter has no policy.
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
    fn borrow_column(&self, j: usize) -> Option<crate::BlockColumn<'_, F>> {
        self.inner.borrow_column(j)
    }

    fn block_access(&self) -> Option<crate::BlockAccess> {
        self.inner.block_access()
    }

    fn native_column_stats(&self) -> Option<&dyn crate::ColumnStats<F, Error = Self::Error>> {
        self.inner.native_column_stats()
    }

    fn visit_product_block(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
        buffer: &mut [F],
        visit: &mut crate::ProductBlockVisitor<'_, F>,
    ) -> Result<(), Self::Error> {
        with_serial_scope(&self.execution, || {
            self.inner.visit_product_block(rows, columns, buffer, visit)
        })
    }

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
        with_serial_scope(&self.execution, || self.inner.try_fit_rows(spec))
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

std::thread_local! {
    static PORTABLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl Simd {
    #[cfg(any(target_arch = "x86_64", feature = "parallel", test))]
    #[inline]
    pub(crate) fn current() -> Self {
        if PORTABLE.get() {
            Self::Portable
        } else {
            Self::Auto
        }
    }

    // Keep guard setup and cleanup off the common path for short reductions.
    #[inline(always)]
    pub(crate) fn run<T>(self, operation: impl FnOnce() -> T) -> T {
        #[cold]
        fn portable<T>(operation: impl FnOnce() -> T) -> T {
            let _guard = Simd::Portable.enter();
            operation()
        }
        match self {
            Self::Auto => operation(),
            Self::Portable => portable(operation),
        }
    }

    // Only restrictions need a guard. Nested automatic calls cannot relax
    // an enclosing policy, and unwinding restores the caller's setting.
    #[inline]
    pub(crate) fn enter(self) -> impl Drop {
        struct Restore(bool, std::marker::PhantomData<*mut ()>);
        impl Drop for Restore {
            fn drop(&mut self) {
                if self.0 {
                    PORTABLE.set(false);
                }
            }
        }
        Restore(
            self == Self::Portable && !PORTABLE.replace(true),
            std::marker::PhantomData,
        )
    }
}

// Product and reduction traits delegate through several operator layers, including normalization
// and reference adapters. Keep their policy for the duration of synchronous
// dispatch so backend calls observe enclosing restrictions. Rayon workers
// that dispatch kernels must capture the caller's SIMD policy explicitly.
pub(crate) fn with_serial_scope<T>(execution: &Execution, product: impl FnOnce() -> T) -> T {
    let _simd = execution.simd.enter();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LazyMatrix;

    #[test]
    fn simd_and_scheduling_restrict_independently() {
        let serial = Execution::serial();
        let portable = Execution::default().with_simd(Simd::Portable);
        assert_eq!(Execution::default().simd(), Simd::Auto);
        assert_eq!(serial.simd(), Simd::Auto);
        assert!(!portable.is_serial());
        for policy in [serial.restrict(&portable), portable.restrict(&serial)] {
            assert!(policy.is_serial());
            assert_eq!(policy.simd(), Simd::Portable);
            assert!(policy.with_simd(Simd::Auto).is_serial());
        }
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn weighted_workers_inherit_simd_without_restricting_parallelism() {
        // Submit from outside the worker pool so the caller's thread-local
        // restriction alone cannot satisfy the assertion.
        let mut tasks = crate::weighted_columns::parallel::Tasks::<f64, Simd>::new();
        for simd in [Simd::Portable, Simd::Auto] {
            let _guard = simd.enter();
            tasks.reduce(
                2,
                |i| i,
                |_, _| {
                    assert!(!serial_requested());
                    Simd::current()
                },
                |_, observed| assert_eq!(observed, simd),
            );
        }
    }

    #[test]
    fn portable_scope_is_nested_thread_local_and_unwind_safe() {
        let portable = Execution::default().with_simd(Simd::Portable);
        let result = std::panic::catch_unwind(|| {
            with_serial_scope(&portable, || {
                with_serial_scope(&Execution::default(), || {
                    assert_eq!(Simd::current(), Simd::Portable);
                    #[cfg(feature = "parallel")]
                    assert!(!serial_requested());
                    #[cfg(not(target_arch = "wasm32"))]
                    assert_eq!(
                        std::thread::spawn(Simd::current).join().unwrap(),
                        Simd::Auto
                    );
                });
                assert_eq!(Simd::current(), Simd::Portable);
                panic!("test unwind");
            })
        });
        assert_eq!(
            result.unwrap_err().downcast_ref::<&str>(),
            Some(&"test unwind")
        );
        assert_eq!(Simd::current(), Simd::Auto);
    }

    struct Probe;
    impl MatrixShape for Probe {
        fn nrows(&self) -> usize {
            64
        }
        fn ncols(&self) -> usize {
            1
        }
    }
    impl RawColumns<f64> for Probe {
        type Column<'a> = Probe;
        fn raw_column(&self, _: usize) -> Probe {
            Probe
        }
    }
    impl RawColumn<f64> for Probe {
        fn len(&self) -> usize {
            64
        }
        fn stored_len(&self) -> usize {
            64
        }
        fn for_each_stored(&self, mut visit: impl FnMut(usize, f64)) {
            for i in 0..64 {
                visit(i, 1.0);
            }
        }
        fn dense_values(&self) -> Option<&[f64]> {
            Some(&[1.; 64])
        }

        fn is_dense(&self) -> bool {
            // Backend hooks for sums and updates still use the scoped policy.
            assert_eq!(Simd::current(), Simd::Portable);
            #[cfg(target_arch = "x86_64")]
            {
                use crate::dense_kernels::dispatch::{Dispatch, InstructionSet};
                assert!(!Dispatch::Auto.supports(InstructionSet::Avx2Fma));
                assert!(!Dispatch::Auto.supports(InstructionSet::Avx2));
            }
            true
        }
    }

    #[test]
    fn borrowed_dots_respect_explicit_and_enclosing_simd_restrictions() {
        // With eight accumulators the unit is lost before cancellation.
        // The sixteen-lane FMA kernel cancels the large terms first.
        let mut x = [0.0_f64; 64];
        x[0] = 1e16;
        x[4] = -1e16;
        x[8] = 1.0;
        let matrix = LazyMatrix::from_column_parts(Probe, None::<Vec<f64>>, None);
        let portable = (&matrix).with_execution(Execution::default().with_simd(Simd::Portable));
        let column = portable.column(0);
        assert_eq!(column.dot(&x), 0.);
        assert_eq!(column.dot_with_sum(&x, 1.), 0.);
        let auto = matrix.column(0);
        {
            let _guard = Simd::Portable.enter();
            assert_eq!(auto.dot_with_sum(&x, 1.), 0.);
        }
        #[cfg(target_arch = "x86_64")]
        if Simd::Auto.supports(crate::dense_kernels::dispatch::InstructionSet::Avx2Fma) {
            assert_eq!(auto.dot_with_sum(&x, 1.), 1.);
        }
    }

    #[test]
    fn logical_columns_keep_inner_and_outer_restrictions() {
        let policy = Execution::default().with_simd(Simd::Portable);
        let inner = LazyMatrix::from_column_parts(
            Probe.with_execution(policy.clone()),
            Some(vec![0.5]),
            None,
        );
        let outer =
            LazyMatrix::from_column_parts(Probe, Some(vec![0.5]), None).with_execution(policy);
        let nested = WithExecution::new(&inner, Execution::serial());
        assert_eq!(nested.execution_policy().simd(), Simd::Portable);
        assert!(nested.execution_policy().is_serial());
        for column in [inner.column(0), outer.column(0), nested.column(0)] {
            assert_eq!(Simd::current(), Simd::Auto);
            let x = vec![1.; 64];
            assert_eq!(column.dot(&x), 32.);
            assert_eq!(column.weighted_dot(&x, &x), 32.);
            assert_eq!(column.sum(), 32.);
            assert_eq!(column.norm_squared(), 16.);
            assert_eq!(column.weighted_norm_squared(&x), 16.);
            let mut out = vec![0.; 64];
            column.scaled_add_to(1., &mut out);
            assert_eq!(out, vec![0.5; 64]);
            assert_eq!(Simd::current(), Simd::Auto);
        }
    }
}
