//! Weighted reductions that normalize each entry before multiplication.

use super::Dispatch;
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
use super::InstructionSet;
use crate::Scalar;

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
pub(crate) fn weighted_sum_and_squared_norm<F: Scalar>(
    column: &[F],
    weights: &[F],
    center: F,
    scale: F,
) -> (F, F) {
    weighted_summary_with_dispatch::<F, true>(column, weights, center, scale, Dispatch::Auto)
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
    if column.len() >= 64 && std::mem::size_of::<F>() == std::mem::size_of::<f64>() {
        return weighted_summary_dispatch::<F, BOTH>(column, weights, center, scale, dispatch);
    }
    #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
    let _ = dispatch;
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
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    let mut rng = ChaCha8Rng::seed_from_u64(41);
    let mut column: Vec<f64> = (0..259).map(|_| rng.random_range(-1.0..1.0)).collect();
    let mut weights: Vec<f64> = (0..260).map(|_| rng.random_range(-1.0..1.0)).collect();
    for exceptional in [false, true] {
        if exceptional {
            column[1..5].copy_from_slice(&[f64::MAX, f64::MAX, -f64::MAX, -f64::MAX]);
            weights[2..6].fill(1.0);
            column[67] = f64::INFINITY;
            weights[68] = 0.0;
            column[101] = -0.0;
        }
        for len in (0..=73).chain([127, 128, 129, 257]) {
            let column = &column[1..1 + len];
            let weights = &weights[2..2 + len];
            for center in [None, Some(0.375), Some(-0.0)] {
                for scale in [1.0, -1.75, f64::MIN_POSITIVE, f64::NAN] {
                    let expected = ordered_weighted_sum(column, weights, center, scale);
                    let actual =
                        weighted_sum_with_dispatch(column, weights, center, scale, Dispatch::Auto);
                    if expected.is_nan() {
                        assert!(actual.is_nan());
                    } else {
                        assert_eq!(actual.to_bits(), expected.to_bits());
                    }
                }
            }
        }
    }
}
