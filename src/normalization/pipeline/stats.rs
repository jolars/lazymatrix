//! Statistics of logical columns, including transformed sparse backgrounds.

use super::{
    ColumnNormalization, Combine, NormalizationChain, NormalizationChainParams, Prefix, RecipeType,
    Source, Stage,
};
use crate::{Centering, ColumnStats, MatrixErrorType, MatrixShape, QuantileRange, Scalar, Scaling};

pub(super) struct Logical<'a, M, P, F> {
    data: &'a M,
    entry: P,
    scalar: std::marker::PhantomData<F>,
}
impl<'a, M, P, F> Logical<'a, M, P, F> {
    pub fn new(data: &'a M, entry: P) -> Self {
        Self {
            data,
            entry,
            scalar: std::marker::PhantomData,
        }
    }
}
impl<M: MatrixShape, P, F> MatrixShape for Logical<'_, M, P, F> {
    fn nrows(&self) -> usize {
        self.data.nrows()
    }
    fn ncols(&self) -> usize {
        self.data.ncols()
    }
}
impl<M: MatrixErrorType, P, F> MatrixErrorType for Logical<'_, M, P, F> {
    type Error = M::Error;
}

#[derive(Clone, Copy)]
struct Summary<F> {
    sum: F,
    squares: F,
    l1: F,
    maxabs: F,
    min: F,
    max: F,
    count: usize,
}
impl<F: Scalar> Summary<F> {
    fn new() -> Self {
        Self {
            sum: F::zero(),
            squares: F::zero(),
            l1: F::zero(),
            maxabs: F::zero(),
            min: F::infinity(),
            max: F::neg_infinity(),
            count: 0,
        }
    }
    fn add(&mut self, value: F, count: usize) {
        if count == 0 {
            return;
        }
        let weight = F::from_usize(count).unwrap();
        self.sum = self.sum + weight * value;
        self.squares = self.squares + weight * (value * value);
        self.l1 = self.l1 + weight * value.abs();
        if value.is_nan() {
            self.min = F::nan();
            self.max = F::nan();
            self.maxabs = F::nan();
        } else {
            if !self.min.is_nan() {
                self.min = self.min.min(value);
            }
            if !self.max.is_nan() {
                self.max = self.max.max(value);
            }
            if !self.maxabs.is_nan() {
                self.maxabs = self.maxabs.max(value.abs());
            }
        }
        self.count += count;
    }
}

impl<M, F, P> Logical<'_, M, P, F>
where
    F: Scalar,
    P: Fn(F, usize, usize) -> F,
    M: Source<F>,
{
    fn summaries(&self, centers: Option<&[F]>) -> Result<Vec<Summary<F>>, M::Error> {
        if let Some(c) = centers {
            assert_eq!(c.len(), self.ncols(), "pipeline centers length mismatch");
        }
        let mut states = vec![Summary::new(); self.ncols()];
        let centered = |value, j| centers.map_or(value, |c| value - c[j]);
        if self.nrows() != 0 && self.ncols() != 0 {
            self.data
                .for_each_entry(0..self.nrows(), 0..self.ncols(), |i, j, value| {
                    states[j].add(centered((self.entry)(value, i, j), j), 1);
                })?;
        }
        for (j, state) in states.iter_mut().enumerate() {
            let missing = self.nrows() - state.count;
            if missing != 0 {
                state.add(centered((self.entry)(F::zero(), 0, j), j), missing);
            }
        }
        Ok(states)
    }

    fn quantiles(
        &self,
        request: crate::quantiles::Request,
    ) -> Result<super::super::ColumnNormalizationStats<F>, M::Error> {
        let mut counts = vec![0; self.ncols()];
        crate::quantiles::stream(self.nrows(), self.ncols(), request, |visit| {
            counts.fill(0);
            if self.nrows() != 0 && self.ncols() != 0 {
                self.data
                    .for_each_entry(0..self.nrows(), 0..self.ncols(), |i, j, value| {
                        counts[j] += 1;
                        visit(j, (self.entry)(value, i, j), 1);
                    })?;
            }
            for (j, &count) in counts.iter().enumerate() {
                let missing = self.nrows() - count;
                if missing != 0 {
                    visit(j, (self.entry)(F::zero(), 0, j), missing);
                }
            }
            Ok(())
        })
    }

    fn sds(&self, df: usize, means: &[F]) -> Result<Vec<F>, M::Error> {
        let divisor = super::super::sd_divisor::<F>(self.nrows(), df);
        Ok(self
            .summaries(Some(means))?
            .into_iter()
            .map(|s| (s.squares / divisor).sqrt())
            .collect())
    }
}

impl<M, F, P> ColumnStats<F> for Logical<'_, M, P, F>
where
    F: Scalar,
    P: Fn(F, usize, usize) -> F,
    M: Source<F>,
{
    fn normalization_stats(
        &self,
        spec: ColumnNormalization,
    ) -> Result<super::super::ColumnNormalizationStats<F>, M::Error> {
        if spec.center == Centering::Mean && matches!(spec.scale, Scaling::Sd { .. }) {
            let means = self.col_means()?;
            let Scaling::Sd { df } = spec.scale else {
                unreachable!()
            };
            let scales = self.sds(df, &means)?;
            return Ok((Some(means), Some(scales)));
        }
        crate::quantiles::fit(self, spec, |request| self.quantiles(request))
    }
    fn col_medians(&self) -> Result<Vec<F>, M::Error> {
        Ok(self
            .quantiles(crate::quantiles::Request::median())?
            .0
            .unwrap())
    }
    fn col_quantile_ranges(&self, range: QuantileRange) -> Result<Vec<F>, M::Error> {
        Ok(self
            .quantiles(crate::quantiles::Request::range(range))?
            .1
            .unwrap())
    }
    fn col_means(&self) -> Result<Vec<F>, M::Error> {
        Ok(self
            .summaries(None)?
            .into_iter()
            .map(|s| crate::column_stats::mean_from_extrema(s.min, s.max, s.sum, self.nrows()))
            .collect())
    }
    fn col_sds(&self, df: usize) -> Result<Vec<F>, M::Error> {
        self.sds(df, &self.col_means()?)
    }
    fn col_mins(&self) -> Result<Vec<F>, M::Error> {
        Ok(self
            .summaries(None)?
            .into_iter()
            .map(|s| if s.count == 0 { F::nan() } else { s.min })
            .collect())
    }
    fn col_ranges(&self) -> Result<Vec<F>, M::Error> {
        Ok(self
            .summaries(None)?
            .into_iter()
            .map(|s| {
                if s.count == 0 {
                    F::nan()
                } else {
                    s.max - s.min
                }
            })
            .collect())
    }
    fn col_maxabs(&self) -> Result<Vec<F>, M::Error> {
        Ok(self
            .summaries(None)?
            .into_iter()
            .map(|s| s.maxabs)
            .collect())
    }
    fn col_l1(&self) -> Result<Vec<F>, M::Error> {
        Ok(self.summaries(None)?.into_iter().map(|s| s.l1).collect())
    }
    fn col_l2(&self) -> Result<Vec<F>, M::Error> {
        Ok(self
            .summaries(None)?
            .into_iter()
            .map(|s| s.squares.sqrt())
            .collect())
    }
    fn col_l2_centered(&self, centers: &[F]) -> Result<Vec<F>, M::Error> {
        Ok(self
            .summaries(Some(centers))?
            .into_iter()
            .map(|s| s.squares.sqrt())
            .collect())
    }
    fn col_l1_centered(&self, centers: &[F]) -> Result<Vec<F>, M::Error> {
        Ok(self
            .summaries(Some(centers))?
            .into_iter()
            .map(|s| s.l1)
            .collect())
    }
    fn col_maxabs_centered(&self, centers: &[F]) -> Result<Vec<F>, M::Error> {
        Ok(self
            .summaries(Some(centers))?
            .into_iter()
            .map(|s| s.maxabs)
            .collect())
    }
}

#[cfg(feature = "parallel")]
pub(super) fn try_fit<M, F>(
    data: &M,
    spec: ColumnNormalization,
    entry: impl Fn(F, usize, usize) -> F + Sync,
) -> Option<super::super::ColumnNormalizationStats<F>>
where
    F: Scalar + Send + Sync,
    M: Source<F, Error = std::convert::Infallible> + Sync,
{
    use super::parallel::Window;
    use crate::TraversalLayout;
    use crate::normalization::parallel::fit_minimum;

    spec.scale.validate_quantile_range();
    let (n, p) = (data.nrows(), data.ncols());
    // Independent column ranges would revisit each CSR row. Keep the existing
    // scan order for exact streaming quantiles, which refine ranks across scans.
    if (spec.center == Centering::None && spec.scale == Scaling::None)
        || data.traversal_layout() == TraversalLayout::SparseRows
        || crate::normalization::parallel::uses_quantiles(spec)
    {
        return None;
    }
    let slots = std::mem::size_of::<Summary<F>>() + 2 * std::mem::size_of::<F>();
    let scratch = p.saturating_mul(slots).saturating_add(
        if data.traversal_layout() == TraversalLayout::SparseColumns {
            n.saturating_mul(std::mem::size_of::<F>() + 2 * std::mem::size_of::<usize>() + 1)
        } else {
            0
        },
    );
    let parts = super::parallel::map_outer(data, 0..p, n, fit_minimum(spec), scratch, |columns| {
        let origin = columns.start;
        let window = Window {
            data,
            rows: 0..n,
            columns,
        };
        Logical::new(&window, |v, i, j| entry(v, i, origin + j))
            .normalization_stats(spec)
            .unwrap()
    })?;
    let mut centers = (spec.center != Centering::None).then(|| Vec::with_capacity(p));
    let mut scales = (spec.scale != Scaling::None).then(|| Vec::with_capacity(p));
    for (c, s) in parts {
        if let Some(values) = &mut centers {
            values.extend(c.unwrap());
        }
        if let Some(values) = &mut scales {
            values.extend(s.unwrap());
        }
    }
    Some((centers, scales))
}

pub trait FitColumns<M: MatrixErrorType, F: Scalar>: RecipeType<F> {
    fn fit_columns<P: Stage<Scalar = F>>(
        self,
        data: &M,
        prefix: &P,
    ) -> Result<Self::Params, M::Error>;
}
impl<M: Source<F> + ColumnStats<F>, F: Scalar + crate::execution::ParallelData> FitColumns<M, F>
    for ColumnNormalization
{
    fn fit_columns<P: Stage<Scalar = F>>(
        self,
        data: &M,
        prefix: &P,
    ) -> Result<Self::Params, M::Error> {
        if prefix.is_identity() {
            self.fit(data)
        } else {
            #[cfg(feature = "parallel")]
            if !crate::execution::serial_requested() {
                if let Some(shared) = data.shared_traversal() {
                    if let Some(stats) = try_fit(&shared, self, prefix.shared_entry()) {
                        return Ok(Self::params_from_stats(data.ncols(), stats));
                    }
                }
            }
            self.fit(&Logical::new(data, |v, i, j| prefix.entry(v, i, j)))
        }
    }
}
impl<M, F, A, B> FitColumns<M, F> for NormalizationChain<A, B>
where
    M: Source<F>,
    F: Scalar,
    A: FitColumns<M, F>,
    B: FitColumns<M, F>,
    <A::Params as Stage>::Kind: Combine<<B::Params as Stage>::Kind>,
{
    fn fit_columns<P: Stage<Scalar = F>>(
        self,
        data: &M,
        prefix: &P,
    ) -> Result<Self::Params, M::Error> {
        let first = self.first.fit_columns(data, prefix)?;
        let next = self.next.fit_columns(data, &Prefix(prefix, &first))?;
        Ok(NormalizationChainParams { first, next })
    }
}
