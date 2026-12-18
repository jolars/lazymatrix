//! Kernels for contiguous column operands.

use crate::Scalar;

#[cfg(target_arch = "x86_64")]
static AVX2_FMA: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
});

#[cfg(target_arch = "x86_64")]
fn use_avx2<F>(len: usize) -> bool {
    len >= 32 && std::mem::size_of::<F>() == std::mem::size_of::<f64>() && *AVX2_FMA
}

#[inline]
pub(crate) fn dot<F: Scalar>(left: &[F], right: &[F]) -> F {
    assert_eq!(left.len(), right.len(), "reduction: length mismatch");
    #[cfg(target_arch = "x86_64")]
    if use_avx2::<F>(left.len()) {
        // SAFETY: Runtime detection checked both target features.
        let sum = unsafe { dot_avx2(left, right) };
        if sum.is_finite() {
            return sum;
        }
    }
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
    assert_eq!(column.len(), destination.len(), "update: length mismatch");
    #[cfg(target_arch = "x86_64")]
    if use_avx2::<F>(column.len()) {
        // SAFETY: Runtime detection includes AVX2.
        return unsafe { add_scaled_checked_avx2(column, multiplier, destination) };
    }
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
    #[test]
    fn dense_dot_retries_when_packed_accumulators_overflow() {
        let mut left = [0.0_f64; 33];
        left[0] = f64::MAX;
        left[8] = -f64::MAX;
        left[16] = f64::MAX;
        left[24] = -f64::MAX;
        let right = [1.0; 33];
        assert_eq!(super::dot(&left, &right), 0.0);
    }
}
