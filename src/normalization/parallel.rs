use std::ops::Range;

use rayon::prelude::*;

use crate::{Centering, ColumnNormalization, ColumnNormalizationStats, ColumnStats, MatrixShape};
use crate::{Scalar, Scaling};

/// Fit independent column ranges with the backend's ordinary reductions.
pub(crate) fn fit_ranges<M, F>(
    matrix: &M,
    spec: ColumnNormalization,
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
    if ncols <= 1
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

// Avoid splitting short scans. Estimate work from stored entries for sparse
// matrices so a large number of implicit zeros cannot trigger dispatch.
macro_rules! auto_stats {
    ($this:ident, $values:expr) => {
        fn normalization_stats_with_execution(
            &$this,
            spec: crate::ColumnNormalization,
            execution: &crate::Execution,
        ) -> Result<crate::ColumnNormalizationStats<F>, Self::Error>
        where
            F: Send + Sync,
        {
            if execution.is_serial() || $values < 256 * 1024 {
                $this.normalization_stats(spec)
            } else {
                crate::ParallelColumnStats::normalization_stats_parallel($this, spec)
            }
        }
    };
}
pub(crate) use auto_stats;
