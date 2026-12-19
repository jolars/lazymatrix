//! Weighted operations normalize entries before accumulating logical products.

use std::ops::Range;

use crate::execution::ParallelData;

use super::{Columns, NormalizationChainParams, Rows, Source, Stage};
use crate::normalization::private::Params;
use crate::{
    LazyMatrix, MatrixErrorType, MatrixRead, MatrixShape, MatrixWrite, RowNormalizationParams,
    Scalar, TraversalLayout, VectorView, VectorViewMut, WeightedColumnSumsInto, WeightedGramInto,
};

fn read_panel<M, F>(
    data: &M,
    entry: &impl Fn(F, usize, usize) -> F,
    rows: Range<usize>,
    columns: Range<usize>,
    panel: &mut crate::weighted_panels::Panel<F>,
) -> Result<(), M::Error>
where
    M: Source<F>,
    F: Scalar,
{
    // Missing cells must undergo every stage too. Raw traversal has already
    // coalesced duplicates, so each callback replaces a complete raw cell.
    for i in 0..rows.len() {
        for j in 0..columns.len() {
            panel.set(i, j, F::zero());
        }
    }
    data.for_each_entry(rows.clone(), columns.clone(), |i, j, value| {
        panel.set(i - rows.start, j - columns.start, value);
    })?;
    for i in 0..rows.len() {
        for j in 0..columns.len() {
            panel.set(
                i,
                j,
                entry(panel.get(i, j), rows.start + i, columns.start + j),
            );
        }
    }
    Ok(())
}

fn sums<M, F, W, O>(
    data: &M,
    entry: impl Fn(F, usize, usize) -> F,
    weights: &W,
    out: &mut O,
) -> Result<(), M::Error>
where
    M: Source<F>,
    F: Scalar,
    W: VectorView<F> + ?Sized,
    O: VectorViewMut<F> + ?Sized,
{
    crate::weighted_sums::validate(data.nrows(), data.ncols(), weights, None, None, out);
    if data.traversal_layout() == TraversalLayout::Full {
        for j in 0..out.len() {
            out.set(j, F::zero());
        }
        if data.nrows() == 0 || data.ncols() == 0 {
            return Ok(());
        }
        // Full storage, including Zarr chunks, needs only one scan for sums.
        return data.for_each_entry(0..data.nrows(), 0..data.ncols(), |i, j, value| {
            out.set(j, out.get(j) + entry(value, i, j) * weights.get(i));
        });
    }
    crate::weighted_panels::sums(
        (data.nrows(), data.ncols()),
        weights,
        out,
        |rows, columns, panel| read_panel(data, &entry, rows, columns, panel),
    )
}

fn gram<M, F, W, O>(
    data: &M,
    entry: impl Fn(F, usize, usize) -> F,
    weights: &W,
    out: &mut O,
) -> Result<(), M::Error>
where
    M: Source<F>,
    F: Scalar,
    W: VectorView<F> + ?Sized,
    O: MatrixWrite<F> + ?Sized,
{
    crate::weighted_panels::gram(
        (data.nrows(), data.ncols()),
        weights,
        out,
        |rows, columns, panel| read_panel(data, &entry, rows, columns, panel),
    )
}

pub trait ExecuteWeighted<M: MatrixErrorType, P: Stage> {
    fn sums<W: VectorView<P::Scalar> + ?Sized, O: VectorViewMut<P::Scalar> + ?Sized>(
        data: &M,
        params: &P,
        weights: &W,
        out: &mut O,
    ) -> Result<(), M::Error>;

    fn gram<W: VectorView<P::Scalar> + ?Sized, O: MatrixWrite<P::Scalar> + ?Sized>(
        data: &M,
        params: &P,
        weights: &W,
        out: &mut O,
    ) -> Result<(), M::Error>;
}

impl<M, P> ExecuteWeighted<M, P> for Columns
where
    P: Stage<Kind = Columns>,
    P::Scalar: ParallelData,
    M: Source<P::Scalar>,
{
    fn sums<W: VectorView<P::Scalar> + ?Sized, O: VectorViewMut<P::Scalar> + ?Sized>(
        data: &M,
        params: &P,
        weights: &W,
        out: &mut O,
    ) -> Result<(), M::Error> {
        #[cfg(feature = "parallel")]
        if !crate::execution::serial_requested() {
            if let Some(view) = data.shared_traversal() {
                if try_sums(&view, params.shared_entry(), weights, out) {
                    return Ok(());
                }
            }
        }
        sums(data, |v, i, j| params.entry(v, i, j), weights, out)
    }

    fn gram<W: VectorView<P::Scalar> + ?Sized, O: MatrixWrite<P::Scalar> + ?Sized>(
        data: &M,
        params: &P,
        weights: &W,
        out: &mut O,
    ) -> Result<(), M::Error> {
        #[cfg(feature = "parallel")]
        if !crate::execution::serial_requested() {
            if let Some(view) = data.shared_traversal() {
                if try_gram(&view, params.shared_entry(), weights, out) {
                    return Ok(());
                }
            }
        }
        gram(data, |v, i, j| params.entry(v, i, j), weights, out)
    }
}

impl<M, P> ExecuteWeighted<M, P> for Rows
where
    P: Stage,
    P::Scalar: ParallelData,
    M: MatrixRead<P::Scalar> + MatrixErrorType,
{
    fn sums<W: VectorView<P::Scalar> + ?Sized, O: VectorViewMut<P::Scalar> + ?Sized>(
        data: &M,
        params: &P,
        weights: &W,
        out: &mut O,
    ) -> Result<(), M::Error> {
        #[cfg(feature = "parallel")]
        if super::parallel::ready(
            data.nrows().saturating_mul(data.ncols()),
            crate::normalization::parallel::MIN_ENTRIES,
        ) {
            let entry = params.shared_entry();
            let mut used = false;
            data.with_shared_read(&mut |view| {
                used = try_sums(&super::source::DenseTraversal(view), &entry, weights, out);
            });
            if used {
                return Ok(());
            }
        }
        sums(
            &super::dense::Logical {
                data,
                prefix: params,
            },
            |v, _, _| v,
            weights,
            out,
        )
    }

    fn gram<W: VectorView<P::Scalar> + ?Sized, O: MatrixWrite<P::Scalar> + ?Sized>(
        data: &M,
        params: &P,
        weights: &W,
        out: &mut O,
    ) -> Result<(), M::Error> {
        #[cfg(feature = "parallel")]
        if !crate::execution::serial_requested()
            && crate::gram::should_parallelize_dense(data.nrows(), data.ncols())
        {
            let entry = params.shared_entry();
            let mut used = false;
            data.with_shared_read(&mut |view| {
                used = try_gram(&super::source::DenseTraversal(view), &entry, weights, out);
            });
            if used {
                return Ok(());
            }
        }
        gram(
            &super::dense::Logical {
                data,
                prefix: params,
            },
            |v, _, _| v,
            weights,
            out,
        )
    }
}

macro_rules! weighted {
    ($trait:ident, $method:ident, $output:ident, $kernel:ident, $parallel:ident) => {
        impl<M, A, B> $trait<<NormalizationChainParams<A, B> as crate::NormalizationParams>::Scalar>
            for LazyMatrix<M, NormalizationChainParams<A, B>>
        where
            M: MatrixShape + MatrixErrorType,
            NormalizationChainParams<A, B>: Stage,
            <NormalizationChainParams<A, B> as Stage>::Kind:
                ExecuteWeighted<M, NormalizationChainParams<A, B>>,
        {
            fn $method<W, O>(&self, weights: &W, out: &mut O) -> Result<(), Self::Error>
            where
                W: VectorView<
                        <NormalizationChainParams<A, B> as crate::NormalizationParams>::Scalar,
                    > + ?Sized,
                O: $output<<NormalizationChainParams<A, B> as crate::NormalizationParams>::Scalar>
                    + ?Sized,
            {
                let _simd = self.execution_policy().simd().enter();
                <NormalizationChainParams<A, B> as Stage>::Kind::$kernel(
                    self.data(),
                    self.normalization(),
                    weights,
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
            fn $method<W, O>(&self, weights: &W, out: &mut O) -> Result<(), Self::Error>
            where
                W: VectorView<F> + ?Sized,
                O: $output<F> + ?Sized,
            {
                let _simd = self.execution_policy().simd().enter();
                #[cfg(feature = "parallel")]
                if !crate::execution::serial_requested() {
                    if let Some(view) = self.data().shared_traversal() {
                        let (centers, scales) = (
                            self.normalization().centers(),
                            self.normalization().scales(),
                        );
                        if $parallel(
                            &view,
                            |v, i, _| crate::materialize::normalized(v, i, centers, scales),
                            weights,
                            out,
                        ) {
                            return Ok(());
                        }
                    }
                }
                $kernel(
                    self.data(),
                    |v, i, j| self.normalization().logical_entry(v, i, j),
                    weights,
                    out,
                )
            }
        }
    };
}
weighted!(
    WeightedColumnSumsInto,
    weighted_column_sums_into,
    VectorViewMut,
    sums,
    try_sums
);
weighted!(
    WeightedGramInto,
    weighted_gram_into,
    MatrixWrite,
    gram,
    try_gram
);

#[cfg(feature = "parallel")]
fn try_sums<F: Scalar + Send + Sync>(
    data: &(impl Source<F, Error = std::convert::Infallible> + Sync),
    entry: impl Fn(F, usize, usize) -> F + Sync,
    weights: &(impl VectorView<F> + ?Sized),
    out: &mut (impl VectorViewMut<F> + ?Sized),
) -> bool {
    use super::parallel::{Window, map_outer, write_vector};
    use crate::normalization::parallel::MIN_ENTRIES;

    if data.traversal_layout() == TraversalLayout::SparseRows {
        return false;
    }
    let (n, p) = (data.nrows(), data.ncols());
    crate::weighted_sums::validate(n, p, weights, None, None, out);
    let Some(weights) = weights.contiguous_values() else {
        return false;
    };
    let scratch = p
        .saturating_add(if data.traversal_layout() == TraversalLayout::Full {
            0
        } else {
            2 * crate::weighted_panels::TILE.pow(2)
        })
        .saturating_mul(std::mem::size_of::<F>());
    let parts = map_outer(data, 0..p, n, MIN_ENTRIES, scratch, |columns| {
        let origin = columns.start;
        let mut values = vec![F::zero(); columns.len()];
        let window = Window {
            data,
            rows: 0..n,
            columns,
        };
        sums(
            &window,
            |v, i, j| entry(v, i, origin + j),
            weights,
            &mut values,
        )
        .unwrap();
        values
    });
    write_vector(parts, F::one(), F::zero(), out)
}

#[cfg(feature = "parallel")]
fn try_gram<F: Scalar + Send + Sync>(
    data: &(impl Source<F, Error = std::convert::Infallible> + Sync),
    entry: impl Fn(F, usize, usize) -> F + Sync,
    weights: &(impl VectorView<F> + ?Sized),
    out: &mut (impl MatrixWrite<F> + ?Sized),
) -> bool {
    let (n, p) = (data.nrows(), data.ncols());
    crate::gram::validate(n, p, weights, None, None, out);
    crate::gram::should_parallelize_dense(n, p)
        && crate::weighted_panels::try_parallel_gram(
            (n, p),
            weights,
            out,
            &crate::Execution::default(),
            |rows, columns, panel| read_panel(data, &entry, rows, columns, panel).unwrap(),
        )
}
