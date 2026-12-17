//! Native traversal helpers shared across backend releases.

#[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
use crate::Scalar;

/// Keep scratch proportional to the selected inner dimension, including duplicates.
#[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
pub(crate) struct Accumulator<F> {
    values: Vec<F>,
    seen: Vec<bool>,
    touched: Vec<usize>,
}
#[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
impl<F: Scalar> Accumulator<F> {
    pub(crate) fn new(len: usize) -> Self {
        Self {
            values: vec![F::zero(); len],
            seen: vec![false; len],
            touched: Vec::new(),
        }
    }
    pub(crate) fn add(&mut self, i: usize, value: F) {
        if self.seen[i] {
            self.values[i] = self.values[i] + value;
        } else {
            self.values[i] = value;
            self.seen[i] = true;
            self.touched.push(i);
        }
    }
    pub(crate) fn drain(&mut self, mut visit: impl FnMut(usize, F)) {
        for i in self.touched.drain(..) {
            visit(i, self.values[i]);
            self.seen[i] = false;
        }
    }
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
pub(crate) fn sparse<F: Scalar>(
    rows: &[usize],
    ncols: usize,
    csc: bool,
    mut outer: impl FnMut(usize, &mut dyn FnMut(usize, F)),
    mut visit: impl FnMut(usize, usize, F),
) {
    if rows.is_empty() || ncols == 0 {
        return;
    }
    let mut sums = Accumulator::new(if csc { rows.len() } else { ncols });
    if csc {
        for j in 0..ncols {
            outer(j, &mut |i, value| {
                if let Ok(local) = rows.binary_search(&i) {
                    sums.add(local, value);
                }
            });
            sums.drain(|i, value| visit(i, j, value));
        }
    } else {
        for (i, &source) in rows.iter().enumerate() {
            outer(source, &mut |j, value| sums.add(j, value));
            sums.drain(|j, value| visit(i, j, value));
        }
    }
}

#[cfg(feature = "faer_all")]
macro_rules! dense_source {
    ($matrix:ty) => {
        impl<F: crate::Scalar> crate::IndexedRowSource<F> for $matrix {
            const IS_DENSE: bool = true;
            fn for_each_indexed_entry(
                &self,
                rows: &[usize],
                mut visit: impl FnMut(usize, usize, F),
            ) -> Result<(), Self::Error> {
                for j in 0..crate::MatrixShape::ncols(self) {
                    for (i, &row) in rows.iter().enumerate() {
                        visit(i, j, crate::MatrixRead::get(self, row, j));
                    }
                }
                Ok(())
            }

            #[cfg(feature = "parallel")]
            fn shared_indexed_source<'a>(
                &'a self,
            ) -> Option<impl crate::IndexedRowSource<F, Error = std::convert::Infallible> + Sync + 'a>
            where
                F: Send + Sync + 'a,
            {
                Some(self.as_ref().as_dyn_stride())
            }

            #[cfg(feature = "parallel")]
            fn try_parallel_indexed_product<N: crate::Scalar>(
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
                let data = self.as_ref().as_dyn_stride();
                crate::indexed_rows_kernels::parallel_dense(
                    rows,
                    transpose,
                    x,
                    out,
                    centers,
                    scales,
                    |i, j| data[(i, j)],
                )
            }
        }
    };
}
#[cfg(feature = "faer_all")]
pub(crate) use dense_source;

#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
macro_rules! indexed_columns {
    (true) => {
        #[cfg(feature = "parallel")]
        fn shared_indexed_columns<'a>(&'a self) -> Option<impl crate::RawColumns<F> + Sync + 'a>
        where
            F: Send + Sync + 'a,
        {
            crate::RawColumns::shared_columns(self)
        }
    };
    (false) => {};
}
#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
pub(crate) use indexed_columns;

#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
macro_rules! sparse_source {
    ($matrix:ty, $csc:tt, $borrow:path) => {
        impl<F: crate::Scalar> crate::IndexedRowSource<F> for $matrix {
            fn for_each_indexed_entry(
                &self,
                rows: &[usize],
                visit: impl FnMut(usize, usize, F),
            ) -> Result<(), Self::Error> {
                crate::indexed_rows_kernels::sparse(
                    rows,
                    crate::MatrixShape::ncols(self),
                    $csc,
                    |outer, f| {
                        let (indices, values) = $borrow(self, outer);
                        for (&i, &value) in indices.iter().zip(values) {
                            f(i, value);
                        }
                    },
                    visit,
                );
                Ok(())
            }

            crate::indexed_rows_kernels::indexed_columns!($csc);

            #[cfg(feature = "parallel")]
            fn shared_indexed_source<'a>(
                &'a self,
            ) -> Option<impl crate::IndexedRowSource<F, Error = std::convert::Infallible> + Sync + 'a>
            where
                F: Send + Sync + 'a,
            {
                (!$csc).then_some(self)
            }

            #[cfg(feature = "parallel")]
            fn indexed_row_work(&self, row: usize) -> usize {
                if $csc { crate::MatrixShape::ncols(self) } else { $borrow(self, row).0.len() }
            }

            #[cfg(feature = "parallel")]
            fn try_parallel_indexed_product<N: crate::Scalar>(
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
                debug_assert!(centers.is_none() && scales.is_none());
                crate::indexed_rows_kernels::parallel_sparse(
                    rows,
                    transpose,
                    $csc,
                    x,
                    out,
                    |outer| {
                        let (indices, values) = $borrow(self, outer);
                        indices.iter().copied().zip(values.iter().copied())
                    },
                )
            }
        }
    };
}
#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
pub(crate) use sparse_source;

#[cfg(all(
    feature = "parallel",
    any(
        feature = "faer_all",
        feature = "nalgebra_all",
        feature = "ndarray_all"
    )
))]
pub(crate) fn parallel_dense<F: crate::Scalar + Send + Sync, N: crate::Scalar>(
    rows: &[usize],
    transpose: bool,
    x: &[F],
    out: &mut [F],
    centers: Option<&[N]>,
    scales: Option<&[N]>,
    at: impl Fn(usize, usize) -> F + Sync,
) -> bool {
    let Some(workers) =
        crate::execution::vector_workers(x.len().saturating_mul(out.len()), out.len())
    else {
        return false;
    };
    let convert = |parameters: &[N]| {
        parameters
            .iter()
            .map(|&v| F::from(v).unwrap())
            .collect::<Vec<_>>()
    };
    let centers = centers.map(convert);
    let scales = scales.map(convert);
    let entry = |outer: usize, inner: usize| {
        let (i, j) = if transpose {
            (inner, outer)
        } else {
            (outer, inner)
        };
        crate::materialize::normalized(at(rows[i], j), j, centers.as_deref(), scales.as_deref())
    };
    crate::selected_products::output_ranges(out, workers, |start, out| {
        for (i, out) in out.iter_mut().enumerate() {
            *out = x
                .iter()
                .enumerate()
                .fold(F::zero(), |sum, (j, &x)| sum + entry(start + i, j) * x);
        }
    });
    true
}

#[cfg(all(
    feature = "parallel",
    any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all")
))]
pub(crate) fn parallel_sparse<F: Scalar + Send + Sync, E: ExactSizeIterator<Item = (usize, F)>>(
    rows: &[usize],
    transpose: bool,
    csc: bool,
    x: &[F],
    out: &mut [F],
    entries: impl Fn(usize) -> E + Sync,
) -> bool {
    if transpose != csc {
        return false;
    }
    // CSC visits stored entries in every column even when few rows are selected.
    // For CSR all scans start from the selected rows.
    if !csc && !crate::execution::vector_work_is_large(x.len().saturating_mul(out.len()), out.len())
    {
        return false;
    }
    let entries = |j| entries(if csc { j } else { rows[j] });
    let Some(workers) = crate::selected_products::sparse_workers(out.len(), |j| entries(j).len())
    else {
        return false;
    };
    crate::selected_products::sparse_dots(
        out,
        x.len(),
        workers,
        entries,
        |index| {
            if csc {
                rows.binary_search(&index).ok()
            } else {
                Some(index)
            }
        },
        |i| x[i],
        |_, value, out| *out = value,
    );
    true
}
