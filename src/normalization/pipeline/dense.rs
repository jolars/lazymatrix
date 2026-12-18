//! Dense logical views and stage-by-stage fitting.

use super::{
    ColumnNormalization, Execute, FittedRowNormalization, NormalizationChain,
    NormalizationChainParams, Prefix, RecipeType, RowNormalization, Rows, Stage, source,
};
use crate::execution::ParallelData;
use crate::{
    Centering, ColumnNormalizationStats, ColumnStats, MatrixErrorType, MatrixRead, MatrixShape,
    Scalar, Scaling, VectorView, VectorViewMut,
};
#[cfg(feature = "parallel")]
use num_traits::{One, Zero};

pub(super) struct Logical<'a, M, P> {
    pub data: &'a M,
    pub prefix: &'a P,
}
impl<M: MatrixShape, P> MatrixShape for Logical<'_, M, P> {
    fn nrows(&self) -> usize {
        self.data.nrows()
    }
    fn ncols(&self) -> usize {
        self.data.ncols()
    }
}
impl<M: MatrixErrorType, P> MatrixErrorType for Logical<'_, M, P> {
    type Error = M::Error;
}
impl<M, P> crate::RowStats<P::Scalar> for Logical<'_, M, P>
where
    P: Stage,
    P::Scalar: ParallelData,
    M: MatrixRead<P::Scalar> + MatrixErrorType,
{
    fn row_normalization_stats(
        &self,
        spec: RowNormalization,
    ) -> Result<crate::RowNormalizationStats<P::Scalar>, Self::Error> {
        #[cfg(feature = "parallel")]
        if super::parallel::ready(
            self.nrows().saturating_mul(self.ncols()),
            crate::normalization::parallel::fit_minimum(ColumnNormalization::new(
                spec.center,
                spec.scale,
            )),
        ) {
            let entry = self.prefix.shared_entry();
            let mut stats = None;
            self.data.with_shared_read(&mut |data| {
                let logical = super::parallel::LogicalRead {
                    data,
                    entry: &entry,
                };
                stats = Some(crate::normalization::row::fit_dense_ranges(&logical, spec));
            });
            if let Some(stats) = stats {
                return Ok(stats);
            }
        }
        Ok(self.dense_row_normalization_stats(spec))
    }
}
impl<M, P> MatrixRead<P::Scalar> for Logical<'_, M, P>
where
    P: Stage,
    M: MatrixRead<P::Scalar>,
{
    fn get(&self, row: usize, column: usize) -> P::Scalar {
        self.prefix.entry(self.data.get(row, column), row, column)
    }
}

// The source adapter lets dense and streaming fitting share the numerical
// policies without requiring a public storage capability on logical views.
impl<M, P> source::Source<P::Scalar> for Logical<'_, M, P>
where
    P: Stage,
    M: MatrixRead<P::Scalar> + MatrixErrorType,
{
    fn traversal_layout(&self) -> crate::TraversalLayout {
        crate::TraversalLayout::Full
    }
    fn for_each_entry(
        &self,
        rows: std::ops::Range<usize>,
        columns: std::ops::Range<usize>,
        visit: impl FnMut(usize, usize, P::Scalar),
    ) -> Result<(), Self::Error> {
        self.dense_for_each_entry(rows, columns, visit)
    }
}

macro_rules! stats {
    ($($method:ident $(($arg:ident: $argtype:ty))?),* $(,)?) => {
        impl<M, P> ColumnStats<P::Scalar> for Logical<'_, M, P>
        where P: Stage, M: MatrixRead<P::Scalar> + MatrixErrorType {
            $(
                fn $method(&self, $($arg: $argtype)?) -> Result<Vec<P::Scalar>, Self::Error> {
                    super::stats::Logical::new(self, |v, _, _| v)
                        .$method($($arg)?)
                }
            )*
        }
    };
}
stats!(
    col_medians,
    col_quantile_ranges(range: crate::QuantileRange),
    col_means,
    col_sds(df: usize),
    col_mins,
    col_ranges,
    col_maxabs,
    col_l1,
    col_l2,
    col_l2_centered(centers: &[P::Scalar]),
    col_l1_centered(centers: &[P::Scalar]),
    col_maxabs_centered(centers: &[P::Scalar]),
);

// Keep the logical row and the independent column accumulators in cache even
// for wide or strided matrices. Each column still reduces rows in index order.
const COLUMN_PANEL: usize = 64;

fn fit_moments<F: Scalar>(
    nrows: usize,
    columns: std::ops::Range<usize>,
    spec: ColumnNormalization,
    get: impl Fn(usize, usize) -> F,
) -> ColumnNormalizationStats<F> {
    use crate::column_stats::{accumulate_lane_means, accumulate_lane_squares, finish_lane_means};

    let divisor = match spec.scale {
        Scaling::Sd { df } => Some(super::super::sd_divisor::<F>(nrows, df)),
        _ => None,
    };
    let mut centers = (spec.center == Centering::Mean).then(|| Vec::with_capacity(columns.len()));
    let mut scales = divisor.map(|_| Vec::with_capacity(columns.len()));
    let width = COLUMN_PANEL.min(columns.len());
    let mut values = vec![F::zero(); width];
    let mut first = values.clone();
    let mut means = values.clone();
    let mut constant = vec![true; width];
    let mut squares = values.clone();
    for start in columns.clone().step_by(COLUMN_PANEL) {
        let len = COLUMN_PANEL.min(columns.end - start);
        let (values, first) = (&mut values[..len], &mut first[..len]);
        let (means, constant) = (&mut means[..len], &mut constant[..len]);
        means.fill(F::zero());
        constant.fill(true);
        let read = |row, buffer: &mut [F]| {
            for (j, value) in buffer.iter_mut().enumerate() {
                *value = get(row, start + j);
            }
        };
        read(0, first);
        accumulate_lane_means(means, constant, first, first);
        for i in 1..nrows {
            read(i, values);
            accumulate_lane_means(means, constant, first, values);
        }
        finish_lane_means(means, constant, first, nrows);
        if let Some(centers) = &mut centers {
            centers.extend_from_slice(means);
        }
        if let (Some(divisor), Some(scales)) = (divisor, &mut scales) {
            let squares = &mut squares[..len];
            squares.fill(F::zero());
            for i in 0..nrows {
                read(i, values);
                accumulate_lane_squares(squares, means, values);
            }
            scales.extend(squares.iter().map(|&sum| (sum / divisor).sqrt()));
        }
    }
    (centers, scales)
}

pub trait FitDense<M: MatrixErrorType, F: Scalar>: RecipeType<F> {
    fn fit_dense<P: Stage<Scalar = F>>(
        self,
        data: &M,
        prefix: &P,
    ) -> Result<Self::Params, M::Error>;
}
impl<M: MatrixRead<F> + MatrixErrorType, F: Scalar + ParallelData> FitDense<M, F>
    for ColumnNormalization
{
    fn fit_dense<P: Stage<Scalar = F>>(
        self,
        data: &M,
        prefix: &P,
    ) -> Result<Self::Params, M::Error> {
        let (nrows, ncols) = (data.nrows(), data.ncols());
        let moments = (self.center == Centering::Mean && self.scale == Scaling::None)
            || (matches!(self.center, Centering::None | Centering::Mean)
                && matches!(self.scale, Scaling::Sd { .. }));
        if moments && nrows != 0 && ncols != 0 {
            #[cfg(feature = "parallel")]
            if super::parallel::ready(
                nrows.saturating_mul(ncols),
                crate::normalization::parallel::fit_minimum(self),
            ) {
                use crate::normalization::parallel::{Work, fit_minimum, fit_parts};
                let mut stats = None;
                let entry = prefix.shared_entry();
                data.with_shared_read(&mut |data| {
                    stats = fit_parts(
                        ncols,
                        self,
                        Work {
                            entries: nrows.saturating_mul(ncols),
                            minimum: fit_minimum(self),
                            scratch_per_worker: COLUMN_PANEL
                                * (4 * std::mem::size_of::<F>() + std::mem::size_of::<bool>()),
                        },
                        |end| end.saturating_mul(nrows),
                        |columns| {
                            Ok::<_, std::convert::Infallible>(fit_moments(
                                nrows,
                                columns,
                                self,
                                |i, j| entry(data.get(i, j), i, j),
                            ))
                        },
                    );
                });
                if let Some(stats) = stats {
                    return Ok(Self::params_from_stats(ncols, stats.unwrap()));
                }
            }
            let stats = fit_moments(nrows, 0..ncols, self, |i, j| {
                prefix.entry(data.get(i, j), i, j)
            });
            return Ok(Self::params_from_stats(ncols, stats));
        }
        #[cfg(feature = "parallel")]
        if super::parallel::ready(
            data.nrows().saturating_mul(data.ncols()),
            crate::normalization::parallel::fit_minimum(self),
        ) {
            let mut stats = None;
            let entry = prefix.shared_entry();
            data.with_shared_read(&mut |data| {
                stats = super::stats::try_fit(&source::DenseTraversal(data), self, &entry);
            });
            if let Some(stats) = stats {
                return Ok(Self::params_from_stats(data.ncols(), stats));
            }
        }
        self.fit(&Logical { data, prefix })
    }
}
impl<M: MatrixRead<F> + MatrixErrorType, F: Scalar + ParallelData> FitDense<M, F>
    for RowNormalization
{
    fn fit_dense<P: Stage<Scalar = F>>(
        self,
        data: &M,
        prefix: &P,
    ) -> Result<Self::Params, M::Error> {
        Ok(FittedRowNormalization::from_parts(
            self,
            self.fit(&Logical { data, prefix })?,
        ))
    }
}
impl<M, F, A, B> FitDense<M, F> for NormalizationChain<A, B>
where
    M: MatrixRead<F> + MatrixErrorType,
    F: Scalar,
    A: FitDense<M, F>,
    B: FitDense<M, F>,
    <A::Params as Stage>::Kind: super::Combine<<B::Params as Stage>::Kind>,
{
    fn fit_dense<P: Stage<Scalar = F>>(
        self,
        data: &M,
        prefix: &P,
    ) -> Result<Self::Params, M::Error> {
        let first = self.first.fit_dense(data, prefix)?;
        let next = self.next.fit_dense(data, &Prefix(prefix, &first))?;
        Ok(NormalizationChainParams { first, next })
    }
}

impl<M, P> Execute<M, P> for Rows
where
    P: Stage,
    P::Scalar: ParallelData,
    M: MatrixRead<P::Scalar> + MatrixErrorType,
{
    fn product<X: VectorView<P::Scalar> + ?Sized, Y: VectorViewMut<P::Scalar> + ?Sized>(
        data: &M,
        params: &P,
        transpose: bool,
        x: &X,
        out: &mut Y,
    ) -> Result<(), M::Error> {
        let (input, output) = if transpose {
            (data.nrows(), data.ncols())
        } else {
            (data.ncols(), data.nrows())
        };
        assert_eq!(x.len(), input, "pipeline input dimension mismatch");
        assert_eq!(out.len(), output, "pipeline output dimension mismatch");
        #[cfg(feature = "parallel")]
        if super::parallel::dense_vector(
            data,
            0..data.nrows(),
            0..data.ncols(),
            transpose,
            P::Scalar::one(),
            x,
            P::Scalar::zero(),
            out,
            params.shared_entry(),
        ) {
            return Ok(());
        }
        for o in 0..output {
            let value = (0..input)
                .map(|k| {
                    let (i, j) = if transpose { (k, o) } else { (o, k) };
                    params.entry(data.get(i, j), i, j) * x.get(k)
                })
                .sum();
            out.set(o, value);
        }
        Ok(())
    }
}
