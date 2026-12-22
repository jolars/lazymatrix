//! Weighted reductions that normalize each entry before multiplication.

use super::Dispatch;
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
use super::{InstructionSet, dispatch::meets_minimum};
use crate::Scalar;

#[cfg(target_arch = "x86_64")]
#[path = "weighted_avx2.rs"]
mod avx2;

#[inline(always)]
pub(crate) fn weighted_norm_squared<F: Scalar>(
    column: &[F],
    weights: &[F],
    center: F,
    scale: F,
) -> F {
    weighted_summary_with_dispatch::<F, false>(column, weights, center, scale, Dispatch::Auto).1
}

#[inline(always)]
pub(crate) fn weighted_sum_and_squared_norm<F: Scalar + 'static>(
    column: &[F],
    weights: &[F],
    center: F,
    scale: F,
) -> (F, F) {
    weighted_pair_with_dispatch(column, weights, center, scale, Dispatch::Auto)
}

#[inline(always)]
pub(crate) fn weighted_pair_generic<F: Scalar>(
    column: &[F],
    weights: &[F],
    center: F,
    scale: F,
) -> (F, F) {
    weighted_summary_with_dispatch::<F, true>(column, weights, center, scale, Dispatch::Auto)
}

#[inline(always)]
pub(super) fn weighted_pair_with_dispatch<F: Scalar + 'static>(
    column: &[F],
    weights: &[F],
    center: F,
    scale: F,
    dispatch: Dispatch,
) -> (F, F) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::any::{Any, TypeId};

        macro_rules! primitive {
            ($float:ty, $kernel:ident) => {
                if TypeId::of::<F>() == TypeId::of::<$float>() {
                    let center = *(&center as &dyn Any).downcast_ref::<$float>().unwrap();
                    let scale = *(&scale as &dyn Any).downcast_ref::<$float>().unwrap();
                    // SAFETY: TypeId proves identical element type, layout,
                    // and validity. The AVX2 check dominates this call.
                    let (sum, square) = unsafe {
                        let x = std::slice::from_raw_parts(column.as_ptr().cast(), column.len());
                        let w = std::slice::from_raw_parts(weights.as_ptr().cast(), weights.len());
                        avx2::$kernel(x, w, center, scale)
                    };
                    let sum = *(&sum as &dyn Any).downcast_ref::<F>().unwrap();
                    let square = *(&square as &dyn Any).downcast_ref::<F>().unwrap();
                    return (sum, square);
                }
            };
        }
        #[cfg(not(target_feature = "avx2"))]
        let enabled = || dispatch.supports(InstructionSet::Avx2);
        #[cfg(target_feature = "avx2")]
        let enabled = || dispatch == Dispatch::Auto && Dispatch::current() == Dispatch::Auto;
        if column.len() >= 32 && enabled() {
            primitive!(f32, pair_f32);
            // Let the compiler use wider registers when compiling for AVX-512.
            if !cfg!(target_feature = "avx512f") {
                primitive!(f64, pair_f64);
            }
        }
    }
    weighted_summary_with_dispatch::<F, true>(column, weights, center, scale, dispatch)
}

#[inline(always)]
pub(super) fn weighted_summary_with_dispatch<F: Scalar, const BOTH: bool>(
    column: &[F],
    weights: &[F],
    center: F,
    scale: F,
    dispatch: Dispatch,
) -> (F, F) {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if meets_minimum::<F>(column.len(), 32, 32) {
        return weighted_summary_dispatch::<F, BOTH>(column, weights, center, scale, dispatch);
    }
    #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
    let _ = dispatch;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if BOTH && column.len() >= 32 && matches!(std::mem::size_of::<F>(), 4 | 8) {
        return weighted_pair_blocks(column, weights, center, scale);
    }
    if BOTH {
        crate::reductions::sum_pair_map2(column, weights, |x, w| {
            let value = (x - center) / scale;
            let weighted = w * value;
            (weighted, weighted * value)
        })
    } else {
        (
            F::zero(),
            crate::reductions::sum_map2(column, weights, |x, w| {
                let value = (x - center) / scale;
                w * value * value
            }),
        )
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline(never)]
fn weighted_summary_dispatch<F: Scalar, const BOTH: bool>(
    column: &[F],
    weights: &[F],
    center: F,
    scale: F,
    dispatch: Dispatch,
) -> (F, F) {
    if dispatch.supports(InstructionSet::Avx2) {
        // SAFETY: Runtime detection checked AVX2.
        return unsafe { weighted_summary_avx2::<F, BOTH>(column, weights, center, scale) };
    }
    if BOTH {
        crate::reductions::sum_pair_map2(column, weights, |x, w| {
            let value = (x - center) / scale;
            let weighted = w * value;
            (weighted, weighted * value)
        })
    } else {
        (
            F::zero(),
            crate::reductions::sum_map2(column, weights, |x, w| {
                let value = (x - center) / scale;
                w * value * value
            }),
        )
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
unsafe fn weighted_summary_avx2<F: Scalar, const BOTH: bool>(
    column: &[F],
    weights: &[F],
    center: F,
    scale: F,
) -> (F, F) {
    if BOTH {
        weighted_pair_blocks(column, weights, center, scale)
    } else {
        (
            F::zero(),
            crate::reductions::sum_map2(column, weights, |x, w| {
                let value = (x - center) / scale;
                w * value * value
            }),
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn accumulate_pair<F: Scalar, const N: usize>(
    column: &[F],
    weights: &[F],
    center: F,
    scale: F,
    sums: &mut [F; 8],
    squares: &mut [F; 8],
) {
    // Keeping the normalized and weighted terms in separate blocks lets
    // LLVM vectorize the multiplications as well as the division.
    let mut values = [F::zero(); N];
    let mut weighted = [F::zero(); N];
    for i in 0..N {
        values[i] = (column[i] - center) / scale;
    }
    for i in 0..N {
        weighted[i] = weights[i] * values[i];
    }
    for start in (0..N).step_by(8) {
        for lane in 0..8 {
            sums[lane] = sums[lane] + weighted[start + lane];
        }
        for lane in 0..8 {
            squares[lane] = squares[lane] + weighted[start + lane] * values[start + lane];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn weighted_pair_blocks<F: Scalar>(column: &[F], weights: &[F], center: F, scale: F) -> (F, F) {
    assert_eq!(column.len(), weights.len(), "reduction: length mismatch");
    let mut sums = [F::zero(); 8];
    let mut squares = [F::zero(); 8];
    let mut column = column.chunks_exact(32);
    let mut weights = weights.chunks_exact(32);
    for (x, w) in column.by_ref().zip(weights.by_ref()) {
        accumulate_pair::<F, 32>(x, w, center, scale, &mut sums, &mut squares);
    }
    let mut column = column.remainder().chunks_exact(8);
    let mut weights = weights.remainder().chunks_exact(8);
    for (x, w) in column.by_ref().zip(weights.by_ref()) {
        accumulate_pair::<F, 8>(x, w, center, scale, &mut sums, &mut squares);
    }
    let mut sum = crate::reductions::combine(sums);
    let mut squared_norm = crate::reductions::combine(squares);
    for (&x, &w) in column.remainder().iter().zip(weights.remainder()) {
        let value = (x - center) / scale;
        let weighted = w * value;
        sum = sum + weighted;
        squared_norm = squared_norm + weighted * value;
    }
    (sum, squared_norm)
}

#[cfg(all(
    target_arch = "x86_64",
    not(target_feature = "avx2"),
    any(feature = "ndarray_all", feature = "faer_all")
))]
#[inline]
pub(crate) fn weighted_sum<F: Scalar>(
    column: &[F],
    weights: &[F],
    center: Option<F>,
    scale: F,
) -> F {
    weighted_sum_with_dispatch(column, weights, center, scale, Dispatch::Auto)
}

#[cfg(all(
    target_arch = "x86_64",
    not(target_feature = "avx2"),
    any(feature = "ndarray_all", feature = "faer_all")
))]
#[inline]
fn weighted_sum_with_dispatch<F: Scalar>(
    column: &[F],
    weights: &[F],
    center: Option<F>,
    scale: F,
    dispatch: Dispatch,
) -> F {
    assert_eq!(column.len(), weights.len(), "reduction: length mismatch");
    if dispatch.supports(InstructionSet::Avx2) {
        // SAFETY: Runtime detection checked AVX2.
        return unsafe { weighted_sum_avx2(column, weights, center, scale) };
    }
    ordered_weighted_sum(column, weights, center, scale)
}

#[cfg(all(
    target_arch = "x86_64",
    not(target_feature = "avx2"),
    any(feature = "ndarray_all", feature = "faer_all")
))]
#[target_feature(enable = "avx2")]
unsafe fn weighted_sum_avx2<F: Scalar>(
    column: &[F],
    weights: &[F],
    center: Option<F>,
    scale: F,
) -> F {
    // Compute several independent terms together, then add them in the
    // original row order to preserve the intercept cross term's arithmetic.
    let term = |x: F, w: F| (center.map_or(x, |c| x - c) / scale) * w;
    let mut sum = std::iter::empty::<F>().sum();
    let mut column = column.chunks_exact(8);
    let mut weights = weights.chunks_exact(8);
    for (x, w) in column.by_ref().zip(weights.by_ref()) {
        let terms: [F; 8] = std::array::from_fn(|i| term(x[i], w[i]));
        for value in terms {
            sum = sum + value;
        }
    }
    for (&x, &w) in column.remainder().iter().zip(weights.remainder()) {
        sum = sum + term(x, w);
    }
    sum
}

#[cfg(all(
    target_arch = "x86_64",
    not(target_feature = "avx2"),
    any(feature = "ndarray_all", feature = "faer_all")
))]
#[inline(always)]
fn ordered_weighted_sum<F: Scalar>(column: &[F], weights: &[F], center: Option<F>, scale: F) -> F {
    column
        .iter()
        .zip(weights)
        .map(|(&x, &w)| (center.map_or(x, |c| x - c) / scale) * w)
        .sum()
}

#[cfg(all(
    test,
    target_arch = "x86_64",
    not(target_feature = "avx2"),
    any(feature = "ndarray_all", feature = "faer_all")
))]
#[test]
fn weighted_sum_preserves_sequential_accumulation() {
    check_weighted_sum_order::<f32>();
    check_weighted_sum_order::<f64>();
}

#[cfg(all(
    test,
    target_arch = "x86_64",
    not(target_feature = "avx2"),
    any(feature = "ndarray_all", feature = "faer_all")
))]
fn check_weighted_sum_order<F: Scalar>() {
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    let mut rng = ChaCha8Rng::seed_from_u64(41);
    let mut column: Vec<F> = (0..259)
        .map(|_| F::from_f64(rng.random_range(-1.0..1.0)).unwrap())
        .collect();
    let mut weights: Vec<F> = (0..260)
        .map(|_| F::from_f64(rng.random_range(-1.0..1.0)).unwrap())
        .collect();
    for exceptional in [false, true] {
        if exceptional {
            column[1..5].copy_from_slice(&[
                F::max_value(),
                F::max_value(),
                -F::max_value(),
                -F::max_value(),
            ]);
            weights[2..6].fill(F::one());
            column[67] = F::infinity();
            weights[68] = F::zero();
            column[101] = -F::zero();
        }
        for len in (0..=73).chain([127, 128, 129, 257]) {
            let column = &column[1..1 + len];
            let weights = &weights[2..2 + len];
            for center in [None, F::from_f64(0.375), Some(-F::zero())] {
                for scale in [
                    F::one(),
                    F::from_f64(-1.75).unwrap(),
                    F::min_positive_value(),
                    F::nan(),
                ] {
                    let expected = ordered_weighted_sum(column, weights, center, scale);
                    let actual =
                        weighted_sum_with_dispatch(column, weights, center, scale, Dispatch::Auto);
                    if expected.is_nan() {
                        assert!(actual.is_nan());
                    } else {
                        assert_eq!(actual, expected);
                        assert_eq!(actual.is_sign_negative(), expected.is_sign_negative());
                    }
                }
            }
        }
    }
}
