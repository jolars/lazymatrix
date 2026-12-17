//! Batched execution preserves fitted stage order and sparse missing ranges.

use super::{Columns, Combine, NormalizationChainParams, Rows, Source, Stage};
use crate::execution::ParallelData;
use crate::{
    ColumnNormalizationParams, LazyMatrix, MatMatInto, MatTransposeMatInto, MatrixErrorType,
    MatrixRead, MatrixShape, MatrixWrite, RowNormalizationParams, Scalar, TraversalLayout,
};
use std::marker::PhantomData;

pub trait ExecuteBatched<M: MatrixErrorType, P: Stage> {
    fn batched<R, O>(
        data: &M,
        params: &P,
        transpose: bool,
        rhs: &R,
        out: &mut O,
    ) -> Result<(), M::Error>
    where
        R: MatrixRead<P::Scalar> + ?Sized,
        O: MatrixRead<P::Scalar> + MatrixWrite<P::Scalar> + ?Sized;
}

impl<M, P> ExecuteBatched<M, P> for Columns
where
    P: Stage<Kind = Columns>,
    P::Scalar: ParallelData,
    M: Source<P::Scalar>,
{
    fn batched<R, O>(
        data: &M,
        params: &P,
        transpose: bool,
        rhs: &R,
        out: &mut O,
    ) -> Result<(), M::Error>
    where
        R: MatrixRead<P::Scalar> + ?Sized,
        O: MatrixRead<P::Scalar> + MatrixWrite<P::Scalar> + ?Sized,
    {
        crate::matmat::validate(data, rhs, out, transpose);
        #[cfg(feature = "parallel")]
        if !crate::execution::serial_requested() {
            if let Some(view) = data.shared_traversal() {
                if try_batched(&view, params.shared_entry(), transpose, rhs, out) {
                    return Ok(());
                }
            }
        }
        product(data, |v, i, j| params.entry(v, i, j), transpose, rhs, out)
    }
}

impl<M, P> ExecuteBatched<M, P> for Rows
where
    P: Stage,
    P::Scalar: ParallelData,
    M: MatrixRead<P::Scalar> + MatrixErrorType,
{
    fn batched<R, O>(
        data: &M,
        params: &P,
        transpose: bool,
        rhs: &R,
        out: &mut O,
    ) -> Result<(), M::Error>
    where
        R: MatrixRead<P::Scalar> + ?Sized,
        O: MatrixRead<P::Scalar> + MatrixWrite<P::Scalar> + ?Sized,
    {
        crate::matmat::validate(data, rhs, out, transpose);
        #[cfg(feature = "parallel")]
        if super::parallel::ready(
            data.nrows()
                .saturating_mul(data.ncols())
                .saturating_mul(rhs.ncols()),
            MIN_BATCH_WORK,
        ) {
            let mut used = false;
            let entry = params.shared_entry();
            data.with_shared_read(&mut |view| {
                used = try_batched(
                    &super::source::DenseTraversal(view),
                    &entry,
                    transpose,
                    rhs,
                    out,
                );
            });
            if used {
                return Ok(());
            }
        }
        product(
            &super::dense::Logical {
                data,
                prefix: params,
            },
            |v, _, _| v,
            transpose,
            rhs,
            out,
        )
    }
}

fn product<M, F, R, O>(
    data: &M,
    entry: impl Fn(F, usize, usize) -> F,
    transpose: bool,
    rhs: &R,
    out: &mut O,
) -> Result<(), M::Error>
where
    F: Scalar,
    M: Source<F>,
    R: MatrixRead<F> + ?Sized,
    O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
{
    crate::matmat::validate(data, rhs, out, transpose);
    crate::matmat::zero(out);
    if rhs.ncols() == 0 || rhs.nrows() == 0 || out.nrows() == 0 {
        return Ok(());
    }
    if data.traversal_layout() == TraversalLayout::Full {
        // Decode each chunk only once, independent of the response count.
        return data.for_each_entry(0..data.nrows(), 0..data.ncols(), |i, j, value| {
            let value = entry(value, i, j);
            let (to, from) = if transpose { (j, i) } else { (i, j) };
            for k in 0..rhs.ncols() {
                out.set(to, k, out.get(to, k) + value * rhs.get(from, k));
            }
        });
    }
    // Bound range-sum workspace independently of the total response count.
    const RESPONSES: usize = 16;
    let background: Vec<_> = (0..data.ncols()).map(|j| entry(F::zero(), 0, j)).collect();
    for start in (0..rhs.ncols()).step_by(RESPONSES) {
        let end = rhs.ncols().min(start + RESPONSES);
        let sums: Vec<_> = (start..end)
            .map(|k| {
                super::products::RangeSums::new(
                    (0..rhs.nrows())
                        .map(|i| {
                            if transpose {
                                rhs.get(i, k)
                            } else {
                                background[i] * rhs.get(i, k)
                            }
                        })
                        .collect(),
                )
            })
            .collect();
        let gap = |to: usize, from, end, response: usize| {
            sums[response].sum(from, end, if transpose { background[to] } else { F::one() })
        };
        let outer_is_output = match data.traversal_layout() {
            TraversalLayout::SparseRows => !transpose,
            TraversalLayout::SparseColumns => transpose,
            TraversalLayout::Full => unreachable!(),
        };
        // Native outer-output scans need only one cursor. The other orientation
        // tracks missing ranges independently for every output coordinate.
        let mut last = vec![0; if outer_is_output { 1 } else { out.nrows() }];
        let mut current = 0;
        data.for_each_entry(0..data.nrows(), 0..data.ncols(), |i, j, value| {
            let (to, from) = if transpose { (j, i) } else { (i, j) };
            if outer_is_output {
                while current < to {
                    for k in start..end {
                        out.set(
                            current,
                            k,
                            out.get(current, k) + gap(current, last[0], rhs.nrows(), k - start),
                        );
                    }
                    current += 1;
                    last[0] = 0;
                }
            }
            let cursor = if outer_is_output { 0 } else { to };
            let value = entry(value, i, j);
            for k in start..end {
                out.set(
                    to,
                    k,
                    out.get(to, k)
                        + gap(to, last[cursor], from, k - start)
                        + value * rhs.get(from, k),
                );
            }
            last[cursor] = from + 1;
        })?;
        // Complete implicit backgrounds only after the backend succeeds.
        for to in if outer_is_output {
            current..out.nrows()
        } else {
            0..out.nrows()
        } {
            let cursor = if outer_is_output { 0 } else { to };
            for k in start..end {
                out.set(
                    to,
                    k,
                    out.get(to, k) + gap(to, last[cursor], rhs.nrows(), k - start),
                );
            }
            last[cursor] = 0;
        }
    }
    Ok(())
}

macro_rules! products {
    ($trait:ident, $method:ident, $transpose:expr) => {
        impl<M, A, B> $trait<A::Scalar> for LazyMatrix<M, NormalizationChainParams<A, B>>
        where
            M: MatrixShape + MatrixErrorType,
            A: Stage,
            B: Stage<Scalar = A::Scalar>,
            A::Kind: Combine<B::Kind>,
            <NormalizationChainParams<A, B> as Stage>::Kind:
                ExecuteBatched<M, NormalizationChainParams<A, B>>,
        {
            fn $method<R, O>(&self, rhs: &R, out: &mut O) -> Result<(), Self::Error>
            where
                R: MatrixRead<A::Scalar> + ?Sized,
                O: MatrixRead<A::Scalar> + MatrixWrite<A::Scalar> + ?Sized,
            {
                <NormalizationChainParams<A, B> as Stage>::Kind::batched(
                    self.data(),
                    self.normalization(),
                    $transpose,
                    rhs,
                    out,
                )
            }
        }

        impl<M, F, S> $trait<F> for LazyMatrix<M, RowNormalizationParams<F, S>>
        where
            M: Source<F>,
            F: Scalar + ParallelData,
            S: AsRef<[F]>,
        {
            fn $method<R, O>(&self, rhs: &R, out: &mut O) -> Result<(), Self::Error>
            where
                R: MatrixRead<F> + ?Sized,
                O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
            {
                let params = ColumnNormalizationParams {
                    ncols: self.nrows(),
                    centers: self.normalization().centers(),
                    scales: self.normalization().scales(),
                    scalar: PhantomData,
                };
                Columns::batched(
                    &crate::normalization::row::Transposed(self.data()),
                    &params,
                    !$transpose,
                    rhs,
                    out,
                )
            }
        }
    };
}
products!(MatMatInto, matmat_into, false);
products!(MatTransposeMatInto, mat_transpose_mat_into, true);

#[cfg(feature = "parallel")]
const MIN_BATCH_WORK: usize = 2_000_000;

#[cfg(feature = "parallel")]
fn try_batched<F: Scalar + Send + Sync>(
    data: &(impl Source<F, Error = std::convert::Infallible> + Sync),
    entry: impl Fn(F, usize, usize) -> F + Sync,
    transpose: bool,
    rhs: &(impl MatrixRead<F> + ?Sized),
    out: &mut (impl MatrixWrite<F> + ?Sized),
) -> bool {
    use super::parallel::{Window, map_outer};

    const RESPONSES: usize = 16;
    if matches!(
        (data.traversal_layout(), transpose),
        (TraversalLayout::SparseRows, true) | (TraversalLayout::SparseColumns, false)
    ) || !super::parallel::ready(
        data.nrows()
            .saturating_mul(data.ncols())
            .saturating_mul(rhs.ncols()),
        MIN_BATCH_WORK,
    ) {
        return false;
    }
    let (outputs, inputs) = (out.nrows(), rhs.nrows());
    let panel_width = rhs.ncols().min(RESPONSES);
    // Each worker owns the output panel and keeps sparse gaps in range trees.
    let scratch = outputs
        .saturating_mul(panel_width)
        .saturating_add(if data.traversal_layout() == TraversalLayout::Full {
            0
        } else {
            inputs
                .saturating_mul(6 * panel_width + 4)
                .saturating_add(outputs)
        })
        .saturating_mul(std::mem::size_of::<F>());
    let mut used = false;
    rhs.with_shared_read(&mut |rhs| {
        let write_panel = |parts: Vec<BatchStorage<F>>, start, out: &mut _| {
            let mut row = 0;
            for block in parts {
                for values in block.values.chunks_exact(block.columns) {
                    for (k, &value) in values.iter().enumerate() {
                        MatrixWrite::set(out, row, start + k, value);
                    }
                    row += 1;
                }
            }
        };
        for start in (0..rhs.ncols()).step_by(RESPONSES) {
            let width = (rhs.ncols() - start).min(RESPONSES);
            let input = BatchInput {
                data: rhs,
                start,
                width,
            };
            let parts = map_outer(
                data,
                0..outputs,
                inputs,
                MIN_BATCH_WORK / panel_width,
                scratch,
                |range| {
                    let mut block = BatchStorage {
                        columns: width,
                        values: vec![F::zero(); range.len() * width],
                    };
                    let origin = range.start;
                    let (rows, columns) = if transpose {
                        (0..inputs, range)
                    } else {
                        (range, 0..inputs)
                    };
                    let window = Window {
                        data,
                        rows,
                        columns,
                    };
                    let transform = |v, i, j| {
                        if transpose {
                            entry(v, i, origin + j)
                        } else {
                            entry(v, origin + i, j)
                        }
                    };
                    product(&window, transform, transpose, &input, &mut block).unwrap();
                    block
                },
            );
            let Some(parts) = parts else {
                return;
            };
            write_panel(parts, start, out);
        }
        used = true;
    });
    used
}

#[cfg(feature = "parallel")]
struct BatchInput<'a, M: ?Sized> {
    data: &'a M,
    start: usize,
    width: usize,
}
#[cfg(feature = "parallel")]
impl<M: MatrixShape + ?Sized> MatrixShape for BatchInput<'_, M> {
    fn nrows(&self) -> usize {
        self.data.nrows()
    }
    fn ncols(&self) -> usize {
        self.width
    }
}
#[cfg(feature = "parallel")]
impl<M: MatrixRead<F> + ?Sized, F: Scalar> MatrixRead<F> for BatchInput<'_, M> {
    fn get(&self, i: usize, k: usize) -> F {
        self.data.get(i, self.start + k)
    }
}
#[cfg(feature = "parallel")]
struct BatchStorage<F> {
    columns: usize,
    values: Vec<F>,
}
#[cfg(feature = "parallel")]
impl<F> MatrixShape for BatchStorage<F> {
    fn nrows(&self) -> usize {
        self.values.len() / self.columns
    }
    fn ncols(&self) -> usize {
        self.columns
    }
}
#[cfg(feature = "parallel")]
impl<F: Scalar> MatrixRead<F> for BatchStorage<F> {
    fn get(&self, i: usize, k: usize) -> F {
        self.values[i * self.columns + k]
    }
}
#[cfg(feature = "parallel")]
impl<F: Scalar> MatrixWrite<F> for BatchStorage<F> {
    fn set(&mut self, i: usize, k: usize, value: F) {
        self.values[i * self.columns + k] = value;
    }
}
