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

const COLUMN_PANEL: usize = 32;
const ROW_PANEL: usize = 32;

fn fit_mean_sd<F: Scalar>(
    data: &(impl MatrixRead<F> + ?Sized),
    spec: ColumnNormalization,
    entry: impl Fn(F, usize, usize) -> F,
    columns: std::ops::Range<usize>,
) -> ColumnNormalizationStats<F> {
    use crate::column_stats::{accumulate_lane_means, accumulate_lane_squares, finish_lane_means};

    let rows = data.nrows();
    let mut centers = (spec.center == Centering::Mean).then(|| Vec::with_capacity(columns.len()));
    let divisor = match spec.scale {
        Scaling::Sd { df } => Some(super::super::sd_divisor::<F>(rows, df)),
        _ => None,
    };
    let mut scales = divisor.map(|_| Vec::with_capacity(columns.len()));
    let mut values = [F::zero(); COLUMN_PANEL * ROW_PANEL];
    let mut first = [F::zero(); COLUMN_PANEL];
    let mut means = [F::zero(); COLUMN_PANEL];
    let mut constant = [true; COLUMN_PANEL];
    let mut squares = [F::zero(); COLUMN_PANEL];
    // Keep neighboring columns together even when the indexed input is
    // strided. Accumulate each column in increasing row order.
    for start in columns.clone().step_by(COLUMN_PANEL) {
        let width = COLUMN_PANEL.min(columns.end - start);
        let first = &mut first[..width];
        let (means, constant) = (&mut means[..width], &mut constant[..width]);
        let read = |i, out: &mut [F]| {
            for (offset, j) in (start..start + width).enumerate() {
                for (r, row) in out.chunks_exact_mut(width).enumerate() {
                    row[offset] = entry(data.get(i + r, j), i + r, j);
                }
            }
        };
        means.fill(F::zero());
        constant.fill(true);
        for i in (0..rows).step_by(ROW_PANEL) {
            let values = &mut values[..ROW_PANEL.min(rows - i) * width];
            read(i, values);
            if i == 0 {
                first.copy_from_slice(&values[..width]);
            }
            for row in values.chunks_exact(width) {
                accumulate_lane_means(means, constant, first, row);
            }
        }
        finish_lane_means(means, constant, first, rows);
        if let Some(centers) = &mut centers {
            centers.extend_from_slice(means);
        }
        if let (Some(divisor), Some(scales)) = (divisor, &mut scales) {
            let squares = &mut squares[..width];
            squares.fill(F::zero());
            for i in (0..rows).step_by(ROW_PANEL) {
                let values = &mut values[..ROW_PANEL.min(rows - i) * width];
                read(i, values);
                for row in values.chunks_exact(width) {
                    accumulate_lane_squares(squares, means, row);
                }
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
        let mean_sd = data.nrows() != 0
            && ((self.center == Centering::Mean && self.scale == Scaling::None)
                || (matches!(self.scale, Scaling::Sd { .. })
                    && matches!(self.center, Centering::Mean | Centering::None)));
        #[cfg(feature = "parallel")]
        if super::parallel::ready(
            data.nrows().saturating_mul(data.ncols()),
            crate::normalization::parallel::fit_minimum(self),
        ) {
            let mut stats = None;
            let entry = prefix.shared_entry();
            data.with_shared_read(&mut |data| {
                if mean_sd {
                    use crate::normalization::parallel::{Work, fit_minimum, fit_parts};
                    let (rows, cols) = (data.nrows(), data.ncols());
                    stats = fit_parts(
                        cols,
                        self,
                        Work {
                            entries: rows.saturating_mul(cols),
                            minimum: fit_minimum(self),
                            scratch_per_worker: COLUMN_PANEL
                                * ((ROW_PANEL + 3) * std::mem::size_of::<F>()
                                    + std::mem::size_of::<bool>()),
                        },
                        |end| end.saturating_mul(rows),
                        |columns| {
                            Ok::<_, std::convert::Infallible>(fit_mean_sd(
                                data, self, &entry, columns,
                            ))
                        },
                    )
                    .map(Result::unwrap);
                } else {
                    stats = super::stats::try_fit(&source::DenseTraversal(data), self, &entry);
                }
            });
            if let Some(stats) = stats {
                return Ok(Self::params_from_stats(data.ncols(), stats));
            }
        }
        if mean_sd {
            let stats = fit_mean_sd(data, self, |v, i, j| prefix.entry(v, i, j), 0..data.ncols());
            return Ok(Self::params_from_stats(data.ncols(), stats));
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
        if prefix.is_identity() {
            if let Some(params) = data.try_fit_rows(self) {
                return Ok(FittedRowNormalization::from_parts(self, params));
            }
        }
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
