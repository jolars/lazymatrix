//! Kernels for contiguous column operands.

use crate::Scalar;

mod dispatch;

use dispatch::Dispatch;
#[cfg(target_arch = "x86_64")]
use dispatch::InstructionSet;

#[inline]
pub(crate) fn dot<F: Scalar>(left: &[F], right: &[F]) -> F {
    dot_with_dispatch(left, right, Dispatch::Auto)
}

#[inline]
fn dot_with_dispatch<F: Scalar>(left: &[F], right: &[F], dispatch: Dispatch) -> F {
    assert_eq!(left.len(), right.len(), "reduction: length mismatch");
    #[cfg(target_arch = "x86_64")]
    if left.len() >= 32
        && std::mem::size_of::<F>() == std::mem::size_of::<f64>()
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
    // Independent accumulators keep multiple packed multiply-adds in flight.
    let mut sums = [F::zero(); 16];
    let mut left = left.chunks_exact(sums.len());
    let mut right = right.chunks_exact(sums.len());
    for (x, y) in left.by_ref().zip(right.by_ref()) {
        for lane in 0..sums.len() {
            sums[lane] = x[lane].mul_add(y[lane], sums[lane]);
        }
    }
    let mut left = left.remainder().chunks_exact(4);
    let mut right = right.remainder().chunks_exact(4);
    for (x, y) in left.by_ref().zip(right.by_ref()) {
        for lane in 0..4 {
            sums[lane] = x[lane].mul_add(y[lane], sums[lane]);
        }
    }
    let [a, b, c, d] = std::array::from_fn(|lane| {
        (sums[lane] + sums[lane + 4]) + (sums[lane + 8] + sums[lane + 12])
    });
    let mut sum = (a + b) + (c + d);
    for (&x, &y) in left.remainder().iter().zip(right.remainder()) {
        sum = sum + x * y;
    }
    sum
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
    #[cfg(target_arch = "x86_64")]
    if column.len() >= 32
        && std::mem::size_of::<F>() == std::mem::size_of::<f64>()
        && dispatch.supports(InstructionSet::Avx2)
    {
        // SAFETY: Runtime detection includes AVX2.
        return unsafe { add_scaled_checked_avx2(column, multiplier, destination) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = dispatch;
    update_and_check(column, multiplier, destination)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_scaled_checked_avx2<F: Scalar>(
    column: &[F],
    multiplier: F,
    destination: &mut [F],
) -> bool {
    update_and_check(column, multiplier, destination)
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
    use super::{Dispatch, add_scaled_checked_with_dispatch, dot, dot_with_dispatch};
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
            assert_eq!(dot(left, right), expected);
        }

        let delta = 2.0_f32.powi(-13);
        let mut left = [0.0_f32; 32];
        let mut right = [0.0_f32; 32];
        left[0] = -1.0;
        right[0] = 1.0;
        left[16] = 1.0 + delta;
        right[16] = 1.0 - delta;
        assert_eq!(dot(&left, &right), 0.0);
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
        for exceptional in [false, true] {
            let mut column = [1.0 - delta; 35];
            let mut initial = [-1.0; 35];
            if exceptional {
                column[4] = f64::MAX;
                initial[34] = f64::NAN;
            }
            for dispatch in [Dispatch::Auto, Dispatch::Portable] {
                let mut output = initial;
                let finite =
                    add_scaled_checked_with_dispatch(&column, multiplier, &mut output, dispatch);
                assert_eq!(finite, !exceptional);
                for (i, value) in output.into_iter().enumerate() {
                    if exceptional && i == 34 {
                        assert!(value.is_nan());
                    } else {
                        let expected = if exceptional && i == 4 {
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
