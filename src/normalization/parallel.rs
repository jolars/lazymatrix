use std::ops::Range;

use rayon::prelude::*;

use crate::{Centering, ColumnNormalization, ColumnNormalizationStats, ColumnStats, MatrixShape};
use crate::{Scalar, Scaling};

/// Fit independent column ranges with the backend's ordinary reductions.
pub(crate) fn fit_ranges<M, F>(
    matrix: &M,
    spec: ColumnNormalization,
    execution: &crate::Execution,
    stored_values: usize,
    fit_range: impl Fn(Range<usize>) -> Result<ColumnNormalizationStats<F>, M::Error> + Sync,
) -> Result<ColumnNormalizationStats<F>, M::Error>
where
    M: ColumnStats<F> + MatrixShape + ?Sized,
    M::Error: Send,
    F: Scalar + Send,
{
    let ncols = matrix.ncols();
    let center = spec.center != Centering::None;
    let scale = spec.scale != Scaling::None;
    // Keep quantile scratch bounded by a single working column.
    // Count stored entries so implicit zeros cannot trigger parallel work.
    if execution.is_serial()
        || stored_values < 256 * 1024
        || ncols <= 1
        || (!center && !scale)
        || spec.center == Centering::Median
        || matches!(spec.scale, Scaling::QuantileRange { .. })
    {
        return matrix.normalization_stats(spec);
    }

    let workers = rayon::current_num_threads();
    if workers == 1 {
        return matrix.normalization_stats(spec);
    }

    let width = ncols.div_ceil(workers);
    let parts: Vec<_> = (0..ncols.div_ceil(width))
        .into_par_iter()
        .map(|part| {
            let start = part * width;
            fit_range(start..start + width.min(ncols - start))
        })
        .collect();
    let mut centers = center.then(|| Vec::with_capacity(ncols));
    let mut scales = scale.then(|| Vec::with_capacity(ncols));
    for part in parts {
        let (part_centers, part_scales) = part?;
        if let Some(centers) = &mut centers {
            centers.extend(part_centers.unwrap());
        }
        if let Some(scales) = &mut scales {
            scales.extend(part_scales.unwrap());
        }
    }
    Ok((centers, scales))
}
