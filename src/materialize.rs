#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all",
    feature = "sprs_all"
))]
use crate::execution::ParallelData;
use crate::{MatrixRead, MatrixShape, MatrixWrite, Scalar};

#[cfg(feature = "parallel")]
pub(crate) mod parallel;

pub(crate) fn validate_allocation<F>(nrows: usize, ncols: usize) {
    assert!(
        nrows
            .checked_mul(ncols)
            .and_then(|len| len.checked_mul(std::mem::size_of::<F>()))
            .is_some_and(|bytes| bytes <= isize::MAX as usize),
        "dense allocation size overflow"
    );
}

pub(crate) fn validate_output<F: Scalar>(
    source: &(impl MatrixShape + ?Sized),
    out: &(impl MatrixWrite<F> + ?Sized),
    centers: Option<&[F]>,
    scales: Option<&[F]>,
) {
    assert_eq!(
        (out.nrows(), out.ncols()),
        (source.nrows(), source.ncols()),
        "materialization output shape must match input"
    );
    crate::gram::validate_normalization(source.ncols(), centers, scales);
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline]
fn use_avx2_lane<F: Scalar>(len: usize) -> bool {
    use crate::dense_kernels::dispatch::{Dispatch, InstructionSet, meets_minimum};
    // Short f32 lanes need more elements to amortize the call than f64.
    meets_minimum::<F>(len, 64, 32) && Dispatch::Auto.supports(InstructionSet::Avx2)
}

// Row and chain conversions visit complete lanes in the output layout.
// Standalone column conversion uses the portable loop directly.
#[inline(always)]
pub(crate) fn normalize_lane<F: Scalar>(
    lane: &mut [F],
    source: Option<&[F]>,
    fixed: Option<usize>,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
) {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if use_avx2_lane::<F>(lane.len()) {
        // SAFETY: Runtime detection checked AVX2 and the active SIMD policy.
        return unsafe { normalize_lane_avx2(lane, source, fixed, centers, scales) };
    }
    normalize_lane_portable(lane, source, fixed, centers, scales)
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
unsafe fn normalize_lane_avx2<F: Scalar>(
    lane: &mut [F],
    source: Option<&[F]>,
    fixed: Option<usize>,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
) {
    normalize_lane_portable(lane, source, fixed, centers, scales)
}

#[inline(always)]
fn normalize_lane_portable<F: Scalar>(
    lane: &mut [F],
    source: Option<&[F]>,
    fixed: Option<usize>,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
) {
    if let Some(input) = source {
        // Fuse the copy with the first standardization stage.
        if let (Some(c), Some(s)) = (centers, scales) {
            if let Some(index) = fixed {
                let (center, scale) = (c[index], s[index]);
                for (value, &raw) in lane.iter_mut().zip(input) {
                    *value = (raw - center) / scale;
                }
            } else {
                for (((value, &raw), &center), &scale) in lane.iter_mut().zip(input).zip(c).zip(s) {
                    *value = (raw - center) / scale;
                }
            }
            return;
        }
        lane.copy_from_slice(input);
    }
    if let Some(index) = fixed {
        let center = centers.map(|c| c[index]);
        let scale = scales.map(|s| s[index]);
        for value in lane {
            if let Some(center) = center {
                *value = *value - center;
            }
            if let Some(scale) = scale {
                *value = *value / scale;
            }
        }
    } else {
        match (centers, scales) {
            (Some(c), Some(s)) => {
                for ((value, &center), &scale) in lane.iter_mut().zip(c).zip(s) {
                    *value = (*value - center) / scale;
                }
            }
            (Some(c), None) => {
                for (value, &center) in lane.iter_mut().zip(c) {
                    *value = *value - center;
                }
            }
            (None, Some(s)) => {
                for (value, &scale) in lane.iter_mut().zip(s) {
                    *value = *value / scale;
                }
            }
            (None, None) => {}
        }
    }
}

pub(crate) fn normalized<F: Scalar>(
    mut value: F,
    column: usize,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
) -> F {
    if let Some(centers) = centers {
        value = value - centers[column];
    }
    if let Some(scales) = scales {
        value = value / scales[column];
    }
    value
}

#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all"
))]
pub(crate) fn dense<F: Scalar + ParallelData>(
    data: &(impl MatrixRead<F> + ParallelData + ?Sized),
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &mut (impl MatrixWrite<F> + ?Sized),
) {
    validate_output(data, out, centers, scales);
    let rows_first = out.write_rows_first().unwrap_or(true);
    #[cfg(feature = "parallel")]
    if parallel::copy_dense(data, rows_first, centers, scales, out) {
        return;
    }
    for_each_cell(data.nrows(), data.ncols(), rows_first, |i, j| {
        out.set(i, j, normalized(data.get(i, j), j, centers, scales));
    });
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
pub(crate) fn normalize_dense<F: Scalar + ParallelData>(
    data: &mut (impl MatrixRead<F> + MatrixWrite<F>),
    centers: Option<&[F]>,
    scales: Option<&[F]>,
) {
    crate::gram::validate_normalization(data.ncols(), centers, scales);
    if centers.is_none() && scales.is_none() {
        return;
    }
    #[cfg(feature = "parallel")]
    if parallel::map(data, |v, _, j| normalized(v, j, centers, scales)) {
        return;
    }
    if data.ncols() != 0 && data.contiguous_entries_mut(false, 0).is_some() {
        for j in 0..data.ncols() {
            let column = data.contiguous_entries_mut(false, j).unwrap();
            normalize_lane_portable(column, None, Some(j), centers, scales);
        }
        return;
    }
    map_dense(data, |v, _, j| normalized(v, j, centers, scales));
}

#[cfg(feature = "parallel")]
pub(crate) fn map_lane<F: Scalar>(
    lane: &mut (impl crate::VectorViewMut<F> + ?Sized),
    entry: impl Fn(F, usize) -> F,
) {
    if let Some(values) = lane.contiguous_values_mut() {
        for (i, value) in values.iter_mut().enumerate() {
            *value = entry(*value, i);
        }
    } else {
        for i in 0..lane.len() {
            lane.set(i, entry(lane.get(i), i));
        }
    }
}

pub(crate) fn map_dense<F: Scalar>(
    data: &mut (impl MatrixRead<F> + MatrixWrite<F>),
    entry: impl Fn(F, usize, usize) -> F,
) {
    for_each_cell(
        data.nrows(),
        data.ncols(),
        data.write_rows_first().unwrap_or(false),
        |i, j| data.set(i, j, entry(data.get(i, j), i, j)),
    );
}

pub(crate) fn for_each_cell(
    nrows: usize,
    ncols: usize,
    rows_first: bool,
    mut visit: impl FnMut(usize, usize),
) {
    if rows_first {
        for i in 0..nrows {
            for j in 0..ncols {
                visit(i, j);
            }
        }
    } else {
        for j in 0..ncols {
            for i in 0..nrows {
                visit(i, j);
            }
        }
    }
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
pub(crate) fn sparse<F: Scalar + ParallelData, O: MatrixWrite<F> + ?Sized>(
    data: &impl MatrixShape,
    csc: bool,
    _canonical: bool,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &mut O,
    visit: impl Fn(usize, &mut dyn FnMut(usize, F)) + ParallelData,
) {
    validate_output(data, out, centers, scales);
    #[cfg(feature = "parallel")]
    if parallel::copy_sparse(csc, _canonical, centers, scales, out, &visit) {
        return;
    }
    write_sparse_outer(data, csc, centers, scales, out, visit);
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
pub(crate) fn sparse_outer<F: Scalar, O: MatrixWrite<F> + ?Sized>(
    shape: &impl MatrixShape,
    csc: bool,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &mut O,
    visit: impl FnMut(usize, &mut dyn FnMut(usize, F)),
) {
    validate_output(shape, out, centers, scales);
    write_sparse_outer(shape, csc, centers, scales, out, visit);
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
fn write_sparse_outer<F: Scalar, O: MatrixWrite<F> + ?Sized>(
    shape: &impl MatrixShape,
    csc: bool,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &mut O,
    mut visit: impl FnMut(usize, &mut dyn FnMut(usize, F)),
) {
    let (outer_len, inner_len) = if csc {
        (shape.ncols(), shape.nrows())
    } else {
        (shape.nrows(), shape.ncols())
    };
    if inner_len == 0 || outer_len == 0 {
        return;
    }
    let mut values = vec![F::zero(); inner_len];
    let mut seen = vec![false; inner_len];
    for outer in 0..outer_len {
        values.fill(F::zero());
        seen.fill(false);
        visit(outer, &mut |inner, value| {
            // Assign the first value directly to preserve explicitly stored negative zero.
            values[inner] = if seen[inner] {
                values[inner] + value
            } else {
                value
            };
            seen[inner] = true;
        });
        for (inner, &value) in values.iter().enumerate() {
            let (row, col) = if csc { (inner, outer) } else { (outer, inner) };
            out.set(row, col, normalized(value, col, centers, scales));
        }
    }
}

#[cfg(all(test, target_arch = "x86_64", not(target_feature = "avx2")))]
#[test]
fn lane_dispatch_respects_width_and_portable_scope() {
    let avx2 = std::arch::is_x86_feature_detected!("avx2");
    assert!(!use_avx2_lane::<f32>(63));
    assert!(!use_avx2_lane::<f64>(31));
    assert_eq!(use_avx2_lane::<f32>(64), avx2);
    assert_eq!(use_avx2_lane::<f64>(32), avx2);
    let _guard = crate::Simd::Portable.enter();
    assert!(!use_avx2_lane::<f32>(64));
    assert!(!use_avx2_lane::<f64>(32));
}
