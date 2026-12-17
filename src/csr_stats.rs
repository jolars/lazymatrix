//! Shared column reductions over borrowed CSR rows.

#[cfg(any(feature = "parallel", feature = "faer_all", feature = "nalgebra_all"))]
use crate::MatrixShape;
use crate::{Scalar, backends::support::min_or_nan};
#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
use crate::{
    backends::support::{max_or_nan, range_or_nan},
    execution::ParallelData,
};

#[cfg(any(feature = "parallel", feature = "faer_all", feature = "nalgebra_all"))]
pub(crate) trait Source<F: Scalar>: MatrixShape {
    type Index: Copy + Ord;
    const CANONICAL: bool = false;

    fn row(&self, i: usize) -> (&[Self::Index], &[F]);
    fn index(i: Self::Index) -> usize;

    #[cfg(feature = "parallel")]
    fn stored_entries(&self) -> usize;
    #[cfg(feature = "parallel")]
    fn occupied_offset(&self, i: usize) -> Option<usize>;
}

#[cfg(any(feature = "parallel", feature = "faer_all", feature = "nalgebra_all"))]
fn scan<F, M, T>(
    matrix: &M,
    rows: std::ops::Range<usize>,
    init: impl Fn(usize) -> T,
    fold: impl Fn(usize, T, F) -> T,
) -> (Vec<T>, Vec<usize>)
where
    F: Scalar,
    M: Source<F> + ?Sized,
    T: Copy,
{
    let mut states: Vec<_> = (0..matrix.ncols()).map(init).collect();
    let mut counts = vec![0; matrix.ncols()];
    let mut scratch = None;
    for i in rows {
        let (columns, values) = matrix.row(i);
        if M::CANONICAL || columns.windows(2).all(|pair| pair[0] < pair[1]) {
            for (&index, &value) in columns.iter().zip(values) {
                let j = M::index(index);
                states[j] = fold(j, states[j], value);
                counts[j] += 1;
            }
        } else {
            // Nonlinear statistics must see the sum of duplicates at each cell.
            let (sums, seen, touched) = scratch.get_or_insert_with(|| {
                (
                    vec![F::zero(); matrix.ncols()],
                    vec![false; matrix.ncols()],
                    Vec::new(),
                )
            });
            for (&index, &value) in columns.iter().zip(values) {
                let j = M::index(index);
                if seen[j] {
                    sums[j] = sums[j] + value;
                } else {
                    sums[j] = value;
                    seen[j] = true;
                    touched.push(j);
                }
            }
            for j in touched.drain(..) {
                states[j] = fold(j, states[j], sums[j]);
                counts[j] += 1;
                seen[j] = false;
            }
        }
    }
    (states, counts)
}

#[cfg(any(feature = "parallel", feature = "faer_all", feature = "nalgebra_all"))]
fn finish<F: Scalar, T>(
    rows: usize,
    (states, counts): (Vec<T>, Vec<usize>),
    finish: impl Fn(usize, T, usize) -> F,
) -> Vec<F> {
    states
        .into_iter()
        .zip(counts)
        .enumerate()
        .map(|(j, (state, count))| finish(j, state, rows - count))
        .collect()
}

#[cfg(feature = "parallel")]
pub(crate) fn try_parallel<F, M, T>(
    matrix: &M,
    init: &(impl Fn(usize) -> T + Sync),
    fold: &(impl Fn(usize, T, F) -> T + Sync),
    merge: impl Fn(T, T) -> T,
) -> Option<(Vec<T>, Vec<usize>)>
where
    F: Scalar,
    M: Source<F> + Sync + ?Sized,
    T: Copy + Send,
{
    use crate::normalization::parallel::{MIN_ENTRIES, Work, map_ranges, map_row_ranges};

    if crate::execution::serial_requested() || matrix.nrows() < 2 || matrix.ncols() == 0 {
        return None;
    }
    let entries = matrix.stored_entries();
    let scratch_per_column = std::mem::size_of::<T>()
        + std::mem::size_of::<usize>()
        + if M::CANONICAL {
            0
        } else {
            std::mem::size_of::<F>() + 2 * std::mem::size_of::<usize>() + 1
        };
    let work = Work {
        entries,
        minimum: MIN_ENTRIES,
        scratch_per_worker: matrix.ncols().saturating_mul(scratch_per_column),
    };
    let run = |rows| scan(matrix, rows, init, fold);
    let parts = if let Some(first) = matrix.occupied_offset(0) {
        map_ranges(
            matrix.nrows(),
            work,
            |end| (matrix.occupied_offset(end).unwrap() - first).saturating_add(end),
            run,
        )
    } else {
        // Uncompressed rows can have unused capacity between their live slices.
        map_row_ranges(matrix.nrows(), work, |i| matrix.row(i).0.len(), run)
    }?;
    let mut parts = parts.into_iter();
    let (mut states, mut counts) = parts.next().unwrap();
    for (other_states, other_counts) in parts {
        for (state, other) in states.iter_mut().zip(other_states) {
            *state = merge(*state, other);
        }
        for (count, other) in counts.iter_mut().zip(other_counts) {
            *count += other;
        }
    }
    Some((states, counts))
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
fn reduce<F, M, T>(
    matrix: &M,
    init: impl Fn(usize) -> T + ParallelData,
    fold: impl Fn(usize, T, F) -> T + ParallelData,
    _merge: impl Fn(T, T) -> T,
    output: impl Fn(usize, T, usize) -> F,
) -> Vec<F>
where
    F: Scalar,
    M: Source<F> + ParallelData + ?Sized,
    T: Copy + ParallelData,
{
    #[cfg(feature = "parallel")]
    if let Some(partials) = try_parallel(matrix, &init, &fold, _merge) {
        return finish(matrix.nrows(), partials, output);
    }

    let partial = scan(matrix, 0..matrix.nrows(), init, fold);
    finish(matrix.nrows(), partial, output)
}

#[cfg(feature = "parallel")]
pub(crate) fn try_means<F: Scalar + Send + Sync, M: Source<F> + Sync + ?Sized>(
    matrix: &M,
) -> Option<Vec<F>> {
    use crate::column_stats::ColumnMean;

    if crate::execution::serial_requested() {
        return None;
    }
    let nrows = F::from_usize(matrix.nrows()).unwrap();
    let limit = F::max_value() / nrows;
    let error = F::epsilon() * nrows;
    let init = |_| (ColumnMean::new(), F::zero(), true);
    let add = |_, (mut mean, magnitude, safe): (ColumnMean<F>, F, bool), value: F| {
        mean.add(value);
        let abs = value.abs();
        (mean, magnitude + abs, safe && abs <= limit)
    };
    let merge = |(a, a_abs, a_safe): (ColumnMean<F>, F, bool), (b, b_abs, b_safe)| {
        (a.merge(b), a_abs + b_abs, a_safe && b_safe)
    };
    if let Some((states, counts)) = try_parallel(matrix, &init, &add, merge) {
        // Keep the serial order when regrouping could change overflow or lose
        // a residual at the scale of rounding error.
        if states.iter().all(|&(mean, magnitude, safe)| {
            safe && (magnitude == F::zero() || mean.total().abs() > error * magnitude)
        }) {
            return Some(finish(
                matrix.nrows(),
                (states, counts),
                |_, (mean, _, _), missing| mean.finish(matrix.nrows(), missing),
            ));
        }
    }
    None
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
pub(crate) fn means<F: Scalar + ParallelData, M: Source<F> + ParallelData + ?Sized>(
    matrix: &M,
) -> Vec<F> {
    use crate::column_stats::ColumnMean;

    #[cfg(feature = "parallel")]
    if let Some(means) = try_means(matrix) {
        return means;
    }
    let states = scan(
        matrix,
        0..matrix.nrows(),
        |_| ColumnMean::new(),
        |_, mut mean, value| {
            mean.add(value);
            mean
        },
    );
    finish(matrix.nrows(), states, |_, mean, missing| {
        mean.finish(matrix.nrows(), missing)
    })
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
pub(crate) fn quantiles<F: Scalar, M: Source<F> + ?Sized>(
    matrix: &M,
    request: crate::quantiles::Request,
) -> crate::ColumnNormalizationStats<F> {
    crate::quantiles::sparse_rows(matrix.nrows(), matrix.ncols(), request, |i, visit| {
        let (columns, values) = matrix.row(i);
        for (&j, &value) in columns.iter().zip(values) {
            visit(M::index(j), value);
        }
    })
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
pub(crate) fn sds<F: Scalar + ParallelData, M: Source<F> + ParallelData + ?Sized>(
    matrix: &M,
    df: usize,
) -> Vec<F> {
    sds_with_means(matrix, df, &means(matrix))
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
pub(crate) fn standardize<F: Scalar + ParallelData, M: Source<F> + ParallelData + ?Sized>(
    matrix: &M,
    df: usize,
) -> crate::ColumnNormalizationStats<F> {
    let centers = means(matrix);
    let scales = sds_with_means(matrix, df, &centers);
    (Some(centers), Some(scales))
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
fn sds_with_means<F: Scalar + ParallelData, M: Source<F> + ParallelData + ?Sized>(
    matrix: &M,
    df: usize,
    centers: &[F],
) -> Vec<F> {
    let n = crate::normalization::sd_divisor::<F>(matrix.nrows(), df);
    reduce(
        matrix,
        |_| F::zero(),
        |j, sum, value| {
            let delta = value - centers[j];
            sum + delta * delta
        },
        |a, b| a + b,
        |j, sum, missing| {
            let implicit = if missing == 0 {
                F::zero()
            } else {
                F::from_usize(missing).unwrap() * centers[j] * centers[j]
            };
            ((sum + implicit) / n).sqrt()
        },
    )
}

pub(crate) fn merge_min<F: Scalar>(a: Option<F>, b: Option<F>) -> Option<F> {
    match (a, b) {
        (Some(a), Some(b)) => Some(min_or_nan([a, b].into_iter())),
        _ => a.or(b),
    }
}

pub(crate) fn merge_extrema<F: Scalar>(a: Option<(F, F)>, b: Option<(F, F)>) -> Option<(F, F)> {
    match (a, b) {
        (Some((a_min, a_max)), Some((b_min, b_max))) => Some(if a_min.is_nan() || b_min.is_nan() {
            (F::nan(), F::nan())
        } else {
            (a_min.min(b_min), a_max.max(b_max))
        }),
        _ => a.or(b),
    }
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
pub(crate) fn mins<F: Scalar + ParallelData, M: Source<F> + ParallelData + ?Sized>(
    matrix: &M,
) -> Vec<F> {
    reduce(
        matrix,
        |_| None,
        |_, minimum: Option<F>, value| Some(min_or_nan(minimum.into_iter().chain([value]))),
        merge_min,
        |_, minimum, missing| {
            min_or_nan(
                minimum
                    .into_iter()
                    .chain((missing > 0).then_some(F::zero())),
            )
        },
    )
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
pub(crate) fn ranges<F: Scalar + ParallelData, M: Source<F> + ParallelData + ?Sized>(
    matrix: &M,
) -> Vec<F> {
    reduce(
        matrix,
        |_| None,
        |_, extrema: Option<(F, F)>, value| {
            Some(match extrema {
                None => (value, value),
                Some((lo, hi)) if lo.is_nan() || hi.is_nan() || value.is_nan() => {
                    (F::nan(), F::nan())
                }
                Some((lo, hi)) => (lo.min(value), hi.max(value)),
            })
        },
        merge_extrema,
        |_, extrema, missing| {
            range_or_nan(
                extrema
                    .into_iter()
                    .flat_map(|(lo, hi)| [lo, hi])
                    .chain((missing > 0).then_some(F::zero())),
            )
        },
    )
}

#[derive(Clone, Copy)]
#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
pub(crate) enum Norm {
    L1,
    L2,
    MaxAbs,
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
pub(crate) fn norms<F: Scalar + ParallelData, M: Source<F> + ParallelData + ?Sized>(
    matrix: &M,
    norm: Norm,
    centers: Option<&[F]>,
) -> Vec<F> {
    if let Some(centers) = centers {
        assert_eq!(centers.len(), matrix.ncols(), "center length mismatch");
    }
    let center = |j: usize| centers.map_or_else(F::zero, |centers| centers[j]);
    let accumulate = |sum: F, value: F| match norm {
        Norm::L1 => sum + value.abs(),
        Norm::L2 => sum + value * value,
        Norm::MaxAbs => max_or_nan([sum, value.abs()].into_iter()),
    };
    reduce(
        matrix,
        |_| F::zero(),
        |j, sum, value| {
            let value = if centers.is_some() {
                value - center(j)
            } else {
                value
            };
            accumulate(sum, value)
        },
        |a, b| match norm {
            Norm::L1 | Norm::L2 => a + b,
            Norm::MaxAbs => accumulate(a, b),
        },
        |j, sum, missing| {
            let sum = if centers.is_some() && missing > 0 {
                let c = center(j);
                let count = F::from_usize(missing).unwrap();
                match norm {
                    Norm::L1 => sum + count * c.abs(),
                    Norm::L2 => sum + count * c * c,
                    Norm::MaxAbs => accumulate(sum, c),
                }
            } else {
                sum
            };
            match norm {
                Norm::L2 => sum.sqrt(),
                _ => sum,
            }
        },
    )
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
macro_rules! impl_column_stats {
    ($matrix:ty, $this:ident, $stored:expr, $row:ident, $offset:expr) => {
        impl<F: crate::Scalar> crate::csr_stats::Source<F> for $matrix {
            type Index = usize;

            fn row(&self, i: usize) -> (&[usize], &[F]) {
                crate::SparseRows::sparse_row(self, i)
            }

            fn index(i: usize) -> usize {
                i
            }

            #[cfg(feature = "parallel")]
            fn stored_entries(&$this) -> usize {
                $stored
            }

            #[cfg(feature = "parallel")]
            fn occupied_offset(&$this, $row: usize) -> Option<usize> {
                $offset
            }
        }

        impl<F: crate::Scalar + crate::execution::ParallelData> crate::ColumnStats<F> for $matrix {
            #[cfg(feature = "parallel")]
            fn normalization_stats_with_execution(
                &self,
                spec: crate::ColumnNormalization,
                execution: &crate::Execution,
            ) -> Result<crate::ColumnNormalizationStats<F>, Self::Error> {
                crate::execution::with_serial_scope(execution, || self.normalization_stats(spec))
            }

            fn normalization_stats(
                &self,
                spec: crate::ColumnNormalization,
            ) -> Result<crate::ColumnNormalizationStats<F>, Self::Error> {
                if let (crate::Centering::Mean, crate::Scaling::Sd { df }) = (spec.center, spec.scale) {
                    return Ok(crate::csr_stats::standardize(self, df));
                }
                crate::quantiles::fit(self, spec, |request| {
                    Ok(crate::csr_stats::quantiles(self, request))
                })
            }
            fn col_medians(&self) -> Result<Vec<F>, Self::Error> {
                Ok(
                    crate::csr_stats::quantiles(self, crate::quantiles::Request::median())
                        .0
                        .unwrap(),
                )
            }
            fn col_quantile_ranges(
                &self,
                range: crate::QuantileRange,
            ) -> Result<Vec<F>, Self::Error> {
                Ok(
                    crate::csr_stats::quantiles(self, crate::quantiles::Request::range(range))
                        .1
                        .unwrap(),
                )
            }
            fn col_means(&self) -> Result<Vec<F>, Self::Error> {
                Ok(crate::csr_stats::means(self))
            }
            fn col_sds(&self, df: usize) -> Result<Vec<F>, Self::Error> {
                Ok(crate::csr_stats::sds(self, df))
            }
            fn col_mins(&self) -> Result<Vec<F>, Self::Error> {
                Ok(crate::csr_stats::mins(self))
            }
            fn col_ranges(&self) -> Result<Vec<F>, Self::Error> {
                Ok(crate::csr_stats::ranges(self))
            }
            fn col_l1(&self) -> Result<Vec<F>, Self::Error> {
                Ok(crate::csr_stats::norms(
                    self,
                    crate::csr_stats::Norm::L1,
                    None,
                ))
            }
            fn col_l2(&self) -> Result<Vec<F>, Self::Error> {
                Ok(crate::csr_stats::norms(
                    self,
                    crate::csr_stats::Norm::L2,
                    None,
                ))
            }
            fn col_maxabs(&self) -> Result<Vec<F>, Self::Error> {
                Ok(crate::csr_stats::norms(
                    self,
                    crate::csr_stats::Norm::MaxAbs,
                    None,
                ))
            }
            fn col_l1_centered(&self, centers: &[F]) -> Result<Vec<F>, Self::Error> {
                Ok(crate::csr_stats::norms(
                    self,
                    crate::csr_stats::Norm::L1,
                    Some(centers),
                ))
            }
            fn col_l2_centered(&self, centers: &[F]) -> Result<Vec<F>, Self::Error> {
                Ok(crate::csr_stats::norms(
                    self,
                    crate::csr_stats::Norm::L2,
                    Some(centers),
                ))
            }
            fn col_maxabs_centered(&self, centers: &[F]) -> Result<Vec<F>, Self::Error> {
                Ok(crate::csr_stats::norms(
                    self,
                    crate::csr_stats::Norm::MaxAbs,
                    Some(centers),
                ))
            }
        }
    };
}
#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
pub(crate) use impl_column_stats;
