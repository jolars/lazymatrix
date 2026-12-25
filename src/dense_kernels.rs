//! Kernels for contiguous column operands.

use crate::Scalar;

pub(crate) mod dispatch;
mod gram;
pub(crate) use gram::accumulate_gram_panel;
mod reductions;
pub(crate) use reductions::{centered_sum, centered_sum_squares, ordered_dot, sum, sum_squares};
mod updates;
mod weighted;

#[cfg(any(
    feature = "ndarray_all",
    feature = "faer_all",
    feature = "nalgebra_all"
))]
pub(crate) use updates::affine_add;
pub(crate) use updates::{add_centered, affine_add_to_checked};
#[cfg(all(
    target_arch = "x86_64",
    not(target_feature = "avx2"),
    any(feature = "ndarray_all", feature = "faer_all")
))]
pub(crate) use weighted::weighted_sum;
pub(crate) use weighted::{
    weighted_norm_squared, weighted_pair_generic, weighted_sum_and_squared_norm,
};

use dispatch::Dispatch;
#[cfg(target_arch = "x86_64")]
use dispatch::InstructionSet;

#[inline(always)]
pub(crate) fn dot_with_dispatch<F: Scalar>(left: &[F], right: &[F], dispatch: Dispatch) -> F {
    // The ordered kernel outperforms the FMA variant for 32-bit operands.
    if std::mem::size_of::<F>() == 4 {
        return reductions::ordered_dot_with_dispatch(left, right, dispatch);
    }
    assert_eq!(left.len(), right.len(), "reduction: length mismatch");
    #[cfg(target_arch = "x86_64")]
    if left.len() >= 32
        && std::mem::size_of::<F>() == 8
        && dispatch.supports(InstructionSet::Avx2Fma)
    {
        // SAFETY: Runtime detection checked both target features.
        let sum = unsafe { dot_avx2(left, right) };
        if sum.is_finite() {
            return sum;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = dispatch;
    crate::reductions::dot(left, right)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2<F: Scalar>(left: &[F], right: &[F]) -> F {
    // SAFETY: this function already requires both target features.
    unsafe { mapped_dot_avx2(left, right, |x| x) }
}

pub(crate) fn indexed_dot<F: Scalar>(
    rows: &[usize],
    values: &[F],
    vector: &[F],
    dispatch: Dispatch,
) -> F {
    assert_eq!(rows.len(), vector.len(), "reduction: length mismatch");
    #[cfg(target_arch = "x86_64")]
    if rows.len() >= 32
        && std::mem::size_of::<F>() == 8
        && dispatch.supports(InstructionSet::Avx2Fma)
    {
        // SAFETY: runtime detection checked both target features.
        let sum = unsafe { mapped_dot_avx2(rows, vector, |i| values[i]) };
        if sum.is_finite() {
            return sum;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = dispatch;
    crate::reductions::sum_map2(rows, vector, |i, v| values[i] * v)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mapped_dot_avx2<F: Scalar, T: Copy>(
    left: &[T],
    right: &[F],
    value: impl Fn(T) -> F,
) -> F {
    // Independent accumulators keep multiple packed multiply-adds in flight.
    let mut sums = [F::zero(); 16];
    let mut left = left.chunks_exact(sums.len());
    let mut right = right.chunks_exact(sums.len());
    for (x, y) in left.by_ref().zip(right.by_ref()) {
        for lane in 0..sums.len() {
            sums[lane] = value(x[lane]).mul_add(y[lane], sums[lane]);
        }
    }
    let mut left = left.remainder().chunks_exact(4);
    let mut right = right.remainder().chunks_exact(4);
    for (x, y) in left.by_ref().zip(right.by_ref()) {
        for lane in 0..4 {
            sums[lane] = value(x[lane]).mul_add(y[lane], sums[lane]);
        }
    }
    let [a, b, c, d] = std::array::from_fn(|lane| {
        (sums[lane] + sums[lane + 4]) + (sums[lane + 8] + sums[lane + 12])
    });
    let mut sum = (a + b) + (c + d);
    for (&x, &y) in left.remainder().iter().zip(right.remainder()) {
        sum = sum + value(x) * y;
    }
    sum
}

#[inline(always)]
pub(crate) fn centered_dot_with_dispatch<F: Scalar>(
    column: &[F],
    vector: &[F],
    center: F,
    dispatch: Dispatch,
) -> F {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if dispatch::meets_minimum::<F>(column.len(), 64, 32) && dispatch.supports(InstructionSet::Avx2)
    {
        // SAFETY: Runtime detection checked AVX2.
        return unsafe { centered_dot_avx2(column, vector, center) };
    }
    #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
    let _ = dispatch;
    crate::reductions::sum_map2(column, vector, |x, v| (x - center) * v)
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
unsafe fn centered_dot_avx2<F: Scalar>(column: &[F], vector: &[F], center: F) -> F {
    // Instantiate the mapped reduction here so LLVM can inline the loop into
    // the AVX2 function.
    crate::reductions::sum_map2(column, vector, |x, v| (x - center) * v)
}

#[inline(always)]
pub(crate) fn weighted_dot_with_dispatch<F: Scalar, const CENTERED: bool>(
    column: &[F],
    weights: &[F],
    vector: &[F],
    center: F,
    dispatch: Dispatch,
) -> F {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if dispatch::meets_minimum::<F>(column.len(), 64, 32)
        && (std::mem::size_of::<F>() != 4 || column.len() <= 8192)
        && dispatch.supports(InstructionSet::Avx2)
    {
        // SAFETY: Runtime detection checked AVX2.
        return unsafe { weighted_dot_avx2::<F, CENTERED>(column, weights, vector, center) };
    }
    #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
    let _ = dispatch;
    if CENTERED {
        crate::reductions::sum_map3(column, weights, vector, |x, w, v| (x - center) * w * v)
    } else {
        crate::reductions::weighted_dot(column, weights, vector)
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
unsafe fn weighted_dot_avx2<F: Scalar, const CENTERED: bool>(
    column: &[F],
    weights: &[F],
    vector: &[F],
    center: F,
) -> F {
    crate::reductions::sum_map3(column, weights, vector, |x, w, v| {
        let x = if CENTERED { x - center } else { x };
        x * w * v
    })
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn add_scaled_checked_prefetch<F: Scalar>(
    column: &[F],
    multiplier: F,
    output: &mut [F],
    next: &[F],
) -> bool {
    use std::arch::x86_64::{_MM_HINT_T1, _mm_prefetch};
    // Interleave small batches of L2 hints with the existing checked kernel.
    // A separate pass over the entire next column delays the current update.
    let batch = 256;
    let mut valid = true;
    for ((values, dst), upcoming) in column
        .chunks(batch)
        .zip(output.chunks_mut(batch))
        .zip(next.chunks(batch))
    {
        for line in upcoming.chunks(8) {
            // SAFETY: SSE is baseline on x86-64 and each line is nonempty.
            unsafe { _mm_prefetch(line.as_ptr().cast(), _MM_HINT_T1) };
        }
        // Finish the update even if an earlier batch overflowed.
        valid &= add_scaled_checked(values, multiplier, dst);
    }
    valid
}

#[inline]
pub(crate) fn add_scaled_checked<F: Scalar>(
    column: &[F],
    multiplier: F,
    destination: &mut [F],
) -> bool {
    add_scaled_checked_with_dispatch(column, multiplier, destination, Dispatch::Auto)
}

#[inline]
fn add_scaled_checked_with_dispatch<F: Scalar>(
    column: &[F],
    multiplier: F,
    destination: &mut [F],
    dispatch: Dispatch,
) -> bool {
    assert_eq!(column.len(), destination.len(), "update: length mismatch");
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if dispatch::meets_minimum::<F>(column.len(), 32, 32) && dispatch.supports(InstructionSet::Avx2)
    {
        // SAFETY: Runtime detection includes AVX2.
        return unsafe { add_scaled_checked_avx2(column, multiplier, destination) };
    }
    #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
    let _ = dispatch;
    update_and_check(column, multiplier, destination)
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
unsafe fn add_scaled_checked_avx2<F: Scalar>(
    column: &[F],
    multiplier: F,
    destination: &mut [F],
) -> bool {
    // AVX2 can accumulate comparison masks directly if the counter matches
    // the lane width. A wider counter halves the number of f32 lanes.
    let finite = column.iter().zip(destination).map(|(&value, output)| {
        *output = *output + multiplier * value;
        output.is_finite()
    });
    if std::mem::size_of::<F>() == 4 && u32::try_from(column.len()).is_ok() {
        finite.map(u32::from).sum::<u32>() as usize == column.len()
    } else {
        finite.map(usize::from).sum::<usize>() == column.len()
    }
}

#[inline(always)]
fn update_and_check<F: Scalar>(column: &[F], multiplier: F, destination: &mut [F]) -> bool {
    let mut finite = true;
    for (&value, output) in column.iter().zip(destination) {
        *output = *output + multiplier * value;
        finite &= output.is_finite();
    }
    finite
}

#[cfg(test)]
mod tests {
    use super::{
        Dispatch, add_scaled_checked_with_dispatch, centered_dot_with_dispatch, dot_with_dispatch,
        weighted_dot_with_dispatch,
    };
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn dense_dot_can_force_portable_arithmetic() {
        // The second product rounds to one before addition in the portable
        // kernel, while FMA retains its deviation from one.
        let delta = 2.0_f64.powi(-27);
        let mut left = [0.0; 33];
        let mut right = [0.0; 33];
        left[0] = -1.0;
        right[0] = 1.0;
        left[16] = 1.0 + delta;
        right[16] = 1.0 - delta;
        #[cfg(target_arch = "x86_64")]
        let use_fma = Dispatch::Auto.supports(super::InstructionSet::Avx2Fma);
        #[cfg(not(target_arch = "x86_64"))]
        let use_fma = false;
        for len in [31, 32, 33] {
            let (left, right) = (&left[..len], &right[..len]);
            assert_eq!(dot_with_dispatch(left, right, Dispatch::Portable), 0.0);
            let expected = if use_fma && len >= 32 {
                -delta * delta
            } else {
                0.0
            };
            assert_eq!(dot_with_dispatch(left, right, Dispatch::Auto), expected);
        }

        let delta = 2.0_f32.powi(-13);
        let mut left = [0.0_f32; 32];
        let mut right = [0.0_f32; 32];
        left[0] = -1.0;
        right[0] = 1.0;
        left[16] = 1.0 + delta;
        right[16] = 1.0 - delta;
        assert_eq!(dot_with_dispatch(&left, &right, Dispatch::Auto), 0.0);
    }

    #[test]
    fn dense_dot_dispatch_matches_reference_across_tails() {
        let mut rng = ChaCha8Rng::seed_from_u64(6712);
        let left: Vec<f64> = (0..259).map(|_| rng.random_range(-1.0..1.0)).collect();
        let right: Vec<f64> = (0..260).map(|_| rng.random_range(-1.0..1.0)).collect();
        for len in (0..=65).chain([129, 257]) {
            let left = &left[1..1 + len];
            let right = &right[2..2 + len];
            let expected = left.iter().zip(right).map(|(&x, &y)| x * y).sum::<f64>();
            for dispatch in [Dispatch::Auto, Dispatch::Portable] {
                approx::assert_relative_eq!(
                    dot_with_dispatch(left, right, dispatch),
                    expected,
                    epsilon = 1e-12,
                    max_relative = 1e-12
                );
            }
        }
    }

    fn assert_same_reduction(actual: f64, expected: f64) {
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }

    fn check_centered_and_weighted_dots(
        column: &[f64],
        weights: &[f64],
        vector: &[f64],
        center: f64,
    ) {
        for (actual, expected) in [
            (
                centered_dot_with_dispatch(column, vector, center, Dispatch::Auto),
                centered_dot_with_dispatch(column, vector, center, Dispatch::Portable),
            ),
            (
                weighted_dot_with_dispatch::<f64, false>(
                    column,
                    weights,
                    vector,
                    0.0,
                    Dispatch::Auto,
                ),
                weighted_dot_with_dispatch::<f64, false>(
                    column,
                    weights,
                    vector,
                    0.0,
                    Dispatch::Portable,
                ),
            ),
            (
                weighted_dot_with_dispatch::<f64, true>(
                    column,
                    weights,
                    vector,
                    center,
                    Dispatch::Auto,
                ),
                weighted_dot_with_dispatch::<f64, true>(
                    column,
                    weights,
                    vector,
                    center,
                    Dispatch::Portable,
                ),
            ),
        ] {
            assert_same_reduction(actual, expected);
        }
    }

    #[test]
    fn centered_and_weighted_dots_match_portable_arithmetic() {
        let mut rng = ChaCha8Rng::seed_from_u64(7219);
        let column: Vec<f64> = (0..259).map(|_| rng.random_range(-1.0..1.0)).collect();
        let weights: Vec<f64> = (0..260).map(|_| rng.random_range(-1.0..1.0)).collect();
        let vector: Vec<f64> = (0..261).map(|_| rng.random_range(-1.0..1.0)).collect();
        for len in (0..=73).chain([127, 128, 129, 257]) {
            check_centered_and_weighted_dots(
                &column[1..1 + len],
                &weights[2..2 + len],
                &vector[3..3 + len],
                0.375,
            );
        }

        let mut column = [1.0; 65];
        let mut weights = [1.0; 65];
        let mut vector = [1.0; 65];
        weights[32] = 0.0;
        vector[64] = -0.0;
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX, -0.0] {
            column[32] = value;
            for center in [0.375, -0.0, f64::INFINITY, f64::NAN] {
                check_centered_and_weighted_dots(&column, &weights, &vector, center);
            }
        }
    }

    #[test]
    fn weighted_dots_preserve_product_order_at_extreme_magnitudes() {
        // The product of the weight and vector alone would overflow or underflow.
        for (value, weight, vector_value, expected) in [
            (
                2.0_f64.powi(-1000),
                2.0_f64.powi(700),
                2.0_f64.powi(500),
                2.0_f64.powi(200),
            ),
            (
                2.0_f64.powi(900),
                2.0_f64.powi(-600),
                2.0_f64.powi(-600),
                2.0_f64.powi(-300),
            ),
        ] {
            let mut column = [0.0; 65];
            let mut centered = [value; 65];
            let mut weights = [1.0; 65];
            let mut vector = [1.0; 65];
            column[32] = value;
            centered[32] = value * 2.0;
            weights[32] = weight;
            vector[32] = vector_value;
            for dispatch in [Dispatch::Auto, Dispatch::Portable] {
                assert_eq!(
                    weighted_dot_with_dispatch::<f64, false>(
                        &column, &weights, &vector, 0.0, dispatch,
                    ),
                    expected
                );
                assert_eq!(
                    weighted_dot_with_dispatch::<f64, true>(
                        &centered, &weights, &vector, value, dispatch,
                    ),
                    expected
                );
            }
        }
    }

    #[test]
    fn centered_and_affine_updates_preserve_arithmetic() {
        let mut rng = ChaCha8Rng::seed_from_u64(758);
        let mut column: Vec<f64> = (0..259).map(|_| rng.random_range(-1.0..1.0)).collect();
        let mut initial: Vec<f64> = (0..261).map(|_| rng.random_range(-1.0..1.0)).collect();
        for exceptional in [false, true] {
            if exceptional {
                column[2] = f64::MAX;
                column[32] = f64::NAN;
                initial[67] = f64::NEG_INFINITY;
                column[64] = -0.0;
                initial[66] = -0.0;
            }
            for len in (0..=73).chain([127, 128, 129, 257]) {
                let values = &column[1..1 + len];
                let initial = &initial[3..3 + len];
                for (center, multiplier, offset) in [
                    (0.375, -2.0, 0.125),
                    (-0.0, 1.0, -0.0),
                    (f64::MAX, 2.0, -f64::MAX),
                    (f64::NAN, 1.0, f64::INFINITY),
                ] {
                    for dispatch in [Dispatch::Auto, Dispatch::Portable] {
                        let mut storage = vec![17.0; len + 5];
                        let output = &mut storage[2..2 + len];
                        output.copy_from_slice(initial);
                        super::updates::add_centered_with_dispatch(
                            values, center, multiplier, output, dispatch,
                        );
                        for ((&actual, &x), &y) in output.iter().zip(values).zip(initial) {
                            assert_same_reduction(actual, y + multiplier * (x - center));
                        }
                        for checked in [false, true] {
                            output.copy_from_slice(initial);
                            let finite = if checked {
                                super::updates::affine_add_with_dispatch::<f64, true>(
                                    values, multiplier, offset, output, dispatch,
                                )
                            } else {
                                super::updates::affine_add_with_dispatch::<f64, false>(
                                    values, multiplier, offset, output, dispatch,
                                )
                            };
                            for ((&actual, &x), &y) in output.iter().zip(values).zip(initial) {
                                assert_same_reduction(actual, y + multiplier * x + offset);
                            }
                            if checked {
                                assert_eq!(finite, output.iter().all(|x| x.is_finite()));
                            }
                        }
                        assert_eq!(storage[..2], [17.0; 2]);
                        assert_eq!(storage[2 + len..], [17.0; 3]);
                    }
                }
            }
        }
    }

    #[test]
    fn weighted_summaries_match_portable_arithmetic() {
        let mut rng = ChaCha8Rng::seed_from_u64(875);
        let mut column: Vec<f64> = (0..259).map(|_| rng.random_range(-1.0..1.0)).collect();
        let mut weights: Vec<f64> = (0..260).map(|_| rng.random_range(-1.0..1.0)).collect();
        for exceptional in [false, true] {
            if exceptional {
                column[23] = f64::MAX;
                column[68] = -0.0;
                weights[24] = 0.0;
                weights[69] = f64::INFINITY;
                weights[122] = f64::NAN;
            }
            for len in (0..=73).chain([127, 128, 129, 257]) {
                let column = &column[1..1 + len];
                let weights = &weights[2..2 + len];
                for (center, scale) in [
                    (0.375, -1.75),
                    (0.0, f64::MAX),
                    (0.0, f64::MIN_POSITIVE),
                    (f64::INFINITY, 1.0),
                    (0.0, f64::NAN),
                ] {
                    let actual = super::weighted::weighted_pair_with_dispatch::<f64>(
                        column,
                        weights,
                        center,
                        scale,
                        Dispatch::Auto,
                    );
                    let expected = crate::reductions::sum_pair_map2(column, weights, |x, w| {
                        let value = (x - center) / scale;
                        let weighted = w * value;
                        (weighted, weighted * value)
                    });
                    let portable = super::weighted::weighted_pair_with_dispatch::<f64>(
                        column,
                        weights,
                        center,
                        scale,
                        Dispatch::Portable,
                    );
                    assert_same_reduction(portable.0, expected.0);
                    assert_same_reduction(portable.1, expected.1);
                    assert_same_reduction(actual.0, expected.0);
                    assert_same_reduction(actual.1, expected.1);
                    for dispatch in [Dispatch::Auto, Dispatch::Portable] {
                        let norm = super::weighted::weighted_summary_with_dispatch::<f64, false>(
                            column, weights, center, scale, dispatch,
                        )
                        .1;
                        assert_same_reduction(norm, expected.1);
                    }
                }
            }
        }
    }

    #[test]
    fn single_operand_reductions_preserve_portable_arithmetic() {
        let mut rng = ChaCha8Rng::seed_from_u64(582);
        let mut values: Vec<f64> = (0..259).map(|_| rng.random_range(-1.0..1.0)).collect();
        for exceptional in [false, true] {
            if exceptional {
                values[2] = f64::MAX;
                values[32] = -f64::MAX;
                values[64] = f64::NAN;
                values[66] = -0.0;
                values[129] = f64::MIN_POSITIVE;
            }
            for len in (0..=73).chain([127, 128, 129, 257]) {
                let values = &values[1..1 + len];
                for center in [0.375, -0.0, f64::MAX, f64::INFINITY, f64::NAN] {
                    for dispatch in [Dispatch::Auto, Dispatch::Portable] {
                        use super::reductions::sum_with_dispatch;
                        assert_same_reduction(
                            sum_with_dispatch::<f64, false, false>(values, center, dispatch),
                            crate::reductions::sum(values),
                        );
                        assert_same_reduction(
                            sum_with_dispatch::<f64, true, false>(values, center, dispatch),
                            crate::reductions::sum_map(values, |x| x - center),
                        );
                        assert_same_reduction(
                            sum_with_dispatch::<f64, false, true>(values, center, dispatch),
                            crate::reductions::sum_map(values, |x| x * x),
                        );
                        assert_same_reduction(
                            sum_with_dispatch::<f64, true, true>(values, center, dispatch),
                            crate::reductions::centered_sum_squares(values, center),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn ordered_vector_dot_preserves_portable_products_and_tails() {
        let mut rng = ChaCha8Rng::seed_from_u64(329);
        let mut left: Vec<f64> = (0..8195).map(|_| rng.random_range(-1.0..1.0)).collect();
        let mut right: Vec<f64> = (0..8196).map(|_| rng.random_range(-1.0..1.0)).collect();
        for exceptional in [false, true] {
            if exceptional {
                left[2] = f64::MAX;
                right[3] = 2.0;
                left[31] = -f64::MAX;
                right[32] = 2.0;
                left[65] = f64::INFINITY;
                right[66] = 0.0;
            }
            for len in (0..=73).chain([127, 128, 129, 257, 8191, 8192, 8193]) {
                let left = &left[1..1 + len];
                let right = &right[2..2 + len];
                let expected = crate::reductions::dot(left, right);
                for dispatch in [Dispatch::Auto, Dispatch::Portable] {
                    assert_same_reduction(
                        super::reductions::ordered_dot_with_dispatch(left, right, dispatch),
                        expected,
                    );
                }
            }
        }
    }

    #[test]
    fn f32_kernels_preserve_portable_arithmetic_across_dispatch_cutoffs() {
        let same = |actual: f32, expected: f32| {
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        };
        let mut rng = ChaCha8Rng::seed_from_u64(642);
        let mut column: Vec<f32> = (0..8195).map(|_| rng.random_range(-1.0..1.0)).collect();
        let mut weights: Vec<f32> = (0..8196).map(|_| rng.random_range(-1.0..1.0)).collect();
        let vector: Vec<f32> = (0..8197).map(|_| rng.random_range(-1.0..1.0)).collect();
        for exceptional in [false, true] {
            if exceptional {
                column[2] = f32::MAX;
                column[32] = -f32::MAX;
                column[64] = f32::INFINITY;
                column[66] = -0.0;
                weights[65] = 0.0;
                weights[123] = f32::NAN;
                column[131] = f32::MIN_POSITIVE;
            }
            for len in (0..=73).chain([127, 128, 129, 257, 8191, 8192, 8193]) {
                let column = &column[1..1 + len];
                let weights = &weights[2..2 + len];
                let vector = &vector[3..3 + len];
                let expected_dot = crate::reductions::dot(column, vector);
                same(
                    dot_with_dispatch(column, vector, Dispatch::Auto),
                    expected_dot,
                );
                for (center, scale) in [
                    (0.375, -1.75),
                    (-0.0, f32::MAX),
                    (0.0, f32::MIN_POSITIVE),
                    (f32::INFINITY, 1.0),
                    (0.0, f32::NAN),
                ] {
                    for dispatch in [Dispatch::Auto, Dispatch::Portable] {
                        use super::reductions::{ordered_dot_with_dispatch, sum_with_dispatch};
                        same(
                            ordered_dot_with_dispatch(column, vector, dispatch),
                            expected_dot,
                        );
                        same(
                            centered_dot_with_dispatch(column, vector, center, dispatch),
                            crate::reductions::sum_map2(column, vector, |x, v| (x - center) * v),
                        );
                        same(
                            weighted_dot_with_dispatch::<f32, false>(
                                column, weights, vector, center, dispatch,
                            ),
                            crate::reductions::weighted_dot(column, weights, vector),
                        );
                        same(
                            weighted_dot_with_dispatch::<f32, true>(
                                column, weights, vector, center, dispatch,
                            ),
                            crate::reductions::sum_map3(column, weights, vector, |x, w, v| {
                                (x - center) * w * v
                            }),
                        );
                        same(
                            sum_with_dispatch::<f32, false, false>(column, center, dispatch),
                            crate::reductions::sum(column),
                        );
                        same(
                            sum_with_dispatch::<f32, true, false>(column, center, dispatch),
                            crate::reductions::sum_map(column, |x| x - center),
                        );
                        same(
                            sum_with_dispatch::<f32, false, true>(column, center, dispatch),
                            crate::reductions::sum_map(column, |x| x * x),
                        );
                        same(
                            sum_with_dispatch::<f32, true, true>(column, center, dispatch),
                            crate::reductions::centered_sum_squares(column, center),
                        );
                        let expected = crate::reductions::sum_pair_map2(column, weights, |x, w| {
                            let v = (x - center) / scale;
                            let weighted = w * v;
                            (weighted, weighted * v)
                        });
                        let actual = super::weighted::weighted_pair_with_dispatch::<f32>(
                            column, weights, center, scale, dispatch,
                        );
                        same(actual.0, expected.0);
                        same(actual.1, expected.1);
                        same(
                            super::weighted::weighted_summary_with_dispatch::<f32, false>(
                                column, weights, center, scale, dispatch,
                            )
                            .1,
                            expected.1,
                        );
                    }
                }
                for dispatch in [Dispatch::Auto, Dispatch::Portable] {
                    let mut storage = vec![17.0; len + 5];
                    let output = &mut storage[2..2 + len];
                    output.copy_from_slice(vector);
                    super::updates::add_centered_with_dispatch(
                        column, 0.375, -2.0, output, dispatch,
                    );
                    for ((&actual, &x), &y) in output.iter().zip(column).zip(vector) {
                        same(actual, y - 2.0 * (x - 0.375));
                    }
                    output.copy_from_slice(vector);
                    let finite = add_scaled_checked_with_dispatch(column, 2.0, output, dispatch);
                    for ((&actual, &x), &y) in output.iter().zip(column).zip(vector) {
                        same(actual, y + 2.0 * x);
                    }
                    assert_eq!(finite, output.iter().all(|x| x.is_finite()));
                    for checked in [false, true] {
                        output.copy_from_slice(vector);
                        let finite = if checked {
                            super::updates::affine_add_with_dispatch::<f32, true>(
                                column, 2.0, -0.125, output, dispatch,
                            )
                        } else {
                            super::updates::affine_add_with_dispatch::<f32, false>(
                                column, 2.0, -0.125, output, dispatch,
                            )
                        };
                        for ((&actual, &x), &y) in output.iter().zip(column).zip(vector) {
                            same(actual, y + 2.0 * x - 0.125);
                        }
                        if checked {
                            assert_eq!(finite, output.iter().all(|x| x.is_finite()));
                        }
                    }
                    assert_eq!(storage[..2], [17.0; 2]);
                    assert_eq!(storage[2 + len..], [17.0; 3]);
                }
            }
        }
        // FMA would recover a small product error in this cancellation case.
        let delta = 2.0_f32.powi(-13);
        let mut left = [0.0_f32; 65];
        let mut right = [0.0_f32; 65];
        left[0] = -1.0;
        right[0] = 1.0;
        left[16] = 1.0 + delta;
        right[16] = 1.0 - delta;
        assert_eq!(dot_with_dispatch(&left, &right, Dispatch::Auto), 0.0);
    }

    #[test]
    fn dense_dot_retries_when_packed_accumulators_overflow() {
        let mut left = [0.0_f64; 33];
        left[0] = f64::MAX;
        left[8] = -f64::MAX;
        left[16] = f64::MAX;
        left[24] = -f64::MAX;
        let right = [1.0; 33];
        #[cfg(target_arch = "x86_64")]
        if Dispatch::Auto.supports(super::InstructionSet::Avx2Fma) {
            // SAFETY: Runtime detection checked both target features.
            assert!(!unsafe { super::dot_avx2(&left, &right) }.is_finite());
        }
        for dispatch in [Dispatch::Auto, Dispatch::Portable] {
            assert_eq!(dot_with_dispatch(&left, &right, dispatch), 0.0);
        }
    }

    #[test]
    fn checked_updates_preserve_arithmetic_across_dispatch_paths() {
        let delta = 2.0_f64.powi(-27);
        let multiplier = 1.0 + delta;
        // Check the vector body and scalar tail independently.
        for (overflow, nan) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut column = [1.0 - delta; 35];
            let mut initial = [-1.0; 35];
            if overflow {
                column[4] = f64::MAX;
            }
            if nan {
                initial[34] = f64::NAN;
            }
            for dispatch in [Dispatch::Auto, Dispatch::Portable] {
                let mut output = initial;
                let finite =
                    add_scaled_checked_with_dispatch(&column, multiplier, &mut output, dispatch);
                assert_eq!(finite, !overflow && !nan);
                for (i, value) in output.into_iter().enumerate() {
                    if nan && i == 34 {
                        assert!(value.is_nan());
                    } else {
                        let expected = if overflow && i == 4 {
                            f64::INFINITY
                        } else {
                            0.0
                        };
                        assert_eq!(value.to_bits(), expected.to_bits());
                    }
                }
            }
        }
    }
}
