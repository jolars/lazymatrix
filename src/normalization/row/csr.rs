//! Fit CSR rows directly from their native lanes.

use std::ops::Range;

use crate::{
    Centering, RowNormalization, RowNormalizationStats, Scalar, Scaling, execution::ParallelData,
};

pub(crate) fn fit<'a, F, I>(
    (nrows, ncols): (usize, usize),
    spec: RowNormalization,
    _entries: usize,
    lane: impl Fn(usize) -> (&'a [I], &'a [F]) + ParallelData,
) -> RowNormalizationStats<F>
where
    F: Scalar + ParallelData + 'a,
    I: Ord + Copy + ParallelData + 'a,
{
    spec.scale.validate_quantile_range();
    if spec.center == Centering::None && spec.scale == Scaling::None {
        return (None, None);
    }
    #[cfg(feature = "parallel")]
    {
        use crate::normalization::parallel::{SparseWork, fit_minimum, fit_parts};

        let recipe = crate::ColumnNormalization::new(spec.center, spec.scale);
        if !crate::execution::serial_requested() && nrows > 1 && _entries >= fit_minimum(recipe) {
            let sparse = SparseWork::new(nrows, |i| lane(i).0.len());
            if let Some(result) = fit_parts(
                nrows,
                recipe,
                sparse.fit_work::<F>(recipe, true),
                |end| sparse.cost(end),
                |rows| Ok::<_, std::convert::Infallible>(fit_range(rows, ncols, spec, &lane)),
            ) {
                return result.unwrap();
            }
        }
    }
    fit_range(0..nrows, ncols, spec, &lane)
}

fn fit_range<'a, F: Scalar + 'a, I: Ord + Copy + 'a>(
    rows: Range<usize>,
    ncols: usize,
    spec: RowNormalization,
    lane: &impl Fn(usize) -> (&'a [I], &'a [F]),
) -> RowNormalizationStats<F> {
    let mut centers = (spec.center != Centering::None).then(|| Vec::with_capacity(rows.len()));
    let mut scales = (spec.scale != Scaling::None).then(|| Vec::with_capacity(rows.len()));
    let mut values = Vec::new();
    let mut entries = Vec::new();
    for i in rows {
        values.clear();
        if ncols > 0 {
            let (columns, stored) = lane(i);
            if columns.windows(2).all(|pair| pair[0] < pair[1]) {
                values.extend_from_slice(stored);
            } else {
                entries.clear();
                entries.extend(columns.iter().copied().zip(stored.iter().copied()));
                // Sort stably so duplicate cells are summed in storage order.
                entries.sort_by_key(|&(col, _)| col);
                let mut previous = None;
                for &(col, value) in &entries {
                    if previous == Some(col) {
                        let last = values.last_mut().unwrap();
                        *last = *last + value;
                    } else {
                        values.push(value);
                        previous = Some(col);
                    }
                }
            }
        }
        let (center, scale) = fit_row(&mut values, ncols, spec);
        if let Some(centers) = &mut centers {
            centers.push(center.unwrap());
        }
        if let Some(scales) = &mut scales {
            scales.push(scale.unwrap());
        }
    }
    (
        centers,
        scales.map(|values| spec.scale.calibrate_quantile_scales(values)),
    )
}

fn fit_row<F: Scalar>(
    values: &mut [F],
    ncols: usize,
    spec: RowNormalization,
) -> (Option<F>, Option<F>) {
    let missing = ncols - values.len();
    let mean = if spec.center == Centering::Mean || matches!(spec.scale, Scaling::Sd { .. }) {
        values.iter().copied().sum::<F>() / F::from_usize(ncols).unwrap()
    } else {
        F::zero()
    };
    let (min, max) = if spec.center == Centering::Min || spec.scale == Scaling::Range {
        super::extrema(values.iter().copied().chain((missing > 0).then(F::zero)))
    } else {
        (F::zero(), F::zero())
    };
    let (median, range) = crate::quantiles::sparse_row_quantiles(values, ncols, spec);
    let center = match spec.center {
        Centering::None => None,
        Centering::Mean => Some(mean),
        Centering::Min => Some(min),
        Centering::Median => median,
    };
    let centered = |v| center.map_or(v, |c| v - c);
    let scale = match spec.scale {
        Scaling::None => None,
        Scaling::QuantileRange { .. } => range,
        Scaling::Range => Some(max - min),
        Scaling::Sd { df } => {
            let squares = sum_with_zeros(values, missing, |v| (v - mean) * (v - mean));
            Some((squares / super::super::sd_divisor::<F>(ncols, df)).sqrt())
        }
        Scaling::L1 => Some(sum_with_zeros(values, missing, |v| centered(v).abs())),
        Scaling::L2 => Some(sum_with_zeros(values, missing, |v| centered(v) * centered(v)).sqrt()),
        Scaling::MaxAbs => Some(
            values
                .iter()
                .copied()
                .chain((missing > 0).then(F::zero))
                .map(|v| centered(v).abs())
                .fold(F::zero(), |max, v| {
                    if max.is_nan() || v.is_nan() {
                        F::nan()
                    } else {
                        max.max(v)
                    }
                }),
        ),
    };
    (center, scale)
}

fn sum_with_zeros<F: Scalar>(values: &[F], missing: usize, transform: impl Fn(F) -> F) -> F {
    let sum = values.iter().copied().map(&transform).sum::<F>();
    if missing == 0 {
        sum
    } else {
        sum + F::from_usize(missing).unwrap() * transform(F::zero())
    }
}
