//! Arithmetic-preserving dense vector and single-column reductions.

use super::Dispatch;
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
use super::InstructionSet;
use crate::Scalar;

#[inline(always)]
pub(crate) fn sum<F: Scalar>(values: &[F]) -> F {
    sum_with_dispatch::<F, false, false>(values, F::zero(), Dispatch::Auto)
}

#[inline(always)]
pub(crate) fn centered_sum<F: Scalar>(values: &[F], center: F) -> F {
    sum_with_dispatch::<F, true, false>(values, center, Dispatch::Auto)
}

#[inline(always)]
pub(crate) fn sum_squares<F: Scalar>(values: &[F]) -> F {
    sum_with_dispatch::<F, false, true>(values, F::zero(), Dispatch::Auto)
}

#[inline(always)]
pub(crate) fn centered_sum_squares<F: Scalar>(values: &[F], center: F) -> F {
    sum_with_dispatch::<F, true, true>(values, center, Dispatch::Auto)
}

#[inline(always)]
fn term<F: Scalar, const CENTERED: bool, const SQUARED: bool>(value: F, center: F) -> F {
    let value = if CENTERED { value - center } else { value };
    if SQUARED { value * value } else { value }
}

#[inline(always)]
fn portable_sum<F: Scalar, const CENTERED: bool, const SQUARED: bool>(
    values: &[F],
    center: F,
) -> F {
    if CENTERED && SQUARED {
        crate::reductions::centered_sum_squares(values, center)
    } else if !CENTERED && !SQUARED {
        crate::reductions::sum(values)
    } else {
        crate::reductions::sum_map(values, |x| term::<F, CENTERED, SQUARED>(x, center))
    }
}

#[inline(always)]
pub(super) fn sum_with_dispatch<F: Scalar, const CENTERED: bool, const SQUARED: bool>(
    values: &[F],
    center: F,
    dispatch: Dispatch,
) -> F {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if values.len() >= 64 && std::mem::size_of::<F>() == std::mem::size_of::<f64>() {
        return sum_dispatch::<F, CENTERED, SQUARED>(values, center, dispatch);
    }
    #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
    let _ = dispatch;
    portable_sum::<F, CENTERED, SQUARED>(values, center)
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline(never)]
fn sum_dispatch<F: Scalar, const CENTERED: bool, const SQUARED: bool>(
    values: &[F],
    center: F,
    dispatch: Dispatch,
) -> F {
    if dispatch.supports(InstructionSet::Avx2) {
        // SAFETY: Runtime detection checked AVX2.
        return unsafe { sum_avx2::<F, CENTERED, SQUARED>(values, center) };
    }
    portable_sum::<F, CENTERED, SQUARED>(values, center)
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
unsafe fn sum_avx2<F: Scalar, const CENTERED: bool, const SQUARED: bool>(
    values: &[F],
    center: F,
) -> F {
    // Instantiate the mapped loop inside the feature-specific function.
    crate::reductions::sum_map(values, |x| term::<F, CENTERED, SQUARED>(x, center))
}

#[inline(always)]
pub(crate) fn ordered_dot<F: Scalar>(left: &[F], right: &[F]) -> F {
    ordered_dot_with_dispatch(left, right, Dispatch::Auto)
}

#[inline(always)]
pub(super) fn ordered_dot_with_dispatch<F: Scalar>(
    left: &[F],
    right: &[F],
    dispatch: Dispatch,
) -> F {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    // Long streaming vectors benchmark better with the portable reduction.
    if (64..=8192).contains(&left.len()) && std::mem::size_of::<F>() == std::mem::size_of::<f64>() {
        return ordered_dot_dispatch(left, right, dispatch);
    }
    #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
    let _ = dispatch;
    crate::reductions::dot(left, right)
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline(never)]
fn ordered_dot_dispatch<F: Scalar>(left: &[F], right: &[F], dispatch: Dispatch) -> F {
    if dispatch.supports(InstructionSet::Avx2) {
        // SAFETY: Runtime detection checked AVX2.
        return unsafe { ordered_dot_avx2(left, right) };
    }
    crate::reductions::dot(left, right)
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
unsafe fn ordered_dot_avx2<F: Scalar>(left: &[F], right: &[F]) -> F {
    crate::reductions::sum_map2(left, right, |x, y| x * y)
}
