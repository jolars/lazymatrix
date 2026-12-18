//! Arithmetic-preserving updates of contiguous columns and destinations.

use super::Dispatch;
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
use super::{InstructionSet, dispatch::meets_minimum};
use crate::{RawColumn, Scalar, VectorViewMut};

#[inline(always)]
pub(crate) fn add_centered<F: Scalar>(
    column: &[F],
    center: F,
    multiplier: F,
    destination: &mut [F],
) {
    add_centered_with_dispatch(column, center, multiplier, destination, Dispatch::Auto);
}

#[inline(always)]
pub(super) fn add_centered_with_dispatch<F: Scalar>(
    column: &[F],
    center: F,
    multiplier: F,
    destination: &mut [F],
    dispatch: Dispatch,
) {
    assert_eq!(column.len(), destination.len(), "update: length mismatch");
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if meets_minimum::<F>(column.len(), 64, 64)
        && (std::mem::size_of::<F>() != 4 || column.len() <= 8192)
    {
        return add_centered_dispatch(column, center, multiplier, destination, dispatch);
    }
    #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
    let _ = dispatch;
    centered_update(column, center, multiplier, destination);
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline(never)]
fn add_centered_dispatch<F: Scalar>(
    column: &[F],
    center: F,
    multiplier: F,
    destination: &mut [F],
    dispatch: Dispatch,
) {
    if dispatch.supports(InstructionSet::Avx2) {
        // SAFETY: Runtime detection checked AVX2.
        unsafe { add_centered_avx2(column, center, multiplier, destination) };
    } else {
        centered_update(column, center, multiplier, destination);
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
unsafe fn add_centered_avx2<F: Scalar>(
    column: &[F],
    center: F,
    multiplier: F,
    destination: &mut [F],
) {
    centered_update(column, center, multiplier, destination);
}

#[inline(always)]
fn centered_update<F: Scalar>(column: &[F], center: F, multiplier: F, destination: &mut [F]) {
    for (&value, output) in column.iter().zip(destination) {
        *output = *output + multiplier * (value - center);
    }
}

#[cfg(any(
    feature = "ndarray_all",
    feature = "faer_all",
    feature = "nalgebra_all"
))]
#[inline(always)]
pub(crate) fn affine_add<F: Scalar>(column: &[F], multiplier: F, offset: F, destination: &mut [F]) {
    affine_add_with_dispatch::<F, false>(column, multiplier, offset, destination, Dispatch::Auto);
}

// The built-in dense overrides add the offset last. The RawColumn default
// adds it first, and custom columns can define their own update order.
#[inline]
pub(crate) fn affine_add_to_checked<
    F: Scalar,
    C: RawColumn<F> + ?Sized,
    V: VectorViewMut<F> + ?Sized,
    const OFFSET_LAST: bool,
>(
    column: &C,
    multiplier: F,
    offset: F,
    destination: &mut V,
) -> bool {
    assert_eq!(
        destination.len(),
        column.len(),
        "destination length must equal column length"
    );
    if OFFSET_LAST || offset == F::zero() {
        if let (Some(values), Some(output)) =
            (column.dense_values(), destination.contiguous_values_mut())
        {
            if offset == F::zero() {
                return super::add_scaled_checked(values, multiplier, output);
            }
            return affine_add_with_dispatch::<F, true>(
                values,
                multiplier,
                offset,
                output,
                Dispatch::Auto,
            );
        }
    }
    column.affine_add_to(multiplier, offset, destination);
    (0..destination.len()).all(|i| destination.get(i).is_finite())
}

#[inline(always)]
pub(super) fn affine_add_with_dispatch<F: Scalar, const CHECK: bool>(
    column: &[F],
    multiplier: F,
    offset: F,
    destination: &mut [F],
    dispatch: Dispatch,
) -> bool {
    assert_eq!(column.len(), destination.len(), "update: length mismatch");
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        let eligible = if CHECK {
            meets_minimum::<F>(column.len(), 32, 48)
        } else {
            meets_minimum::<F>(column.len(), 64, 64) && column.len() <= 8192
        };
        if eligible {
            return affine_add_dispatch::<F, CHECK>(
                column,
                multiplier,
                offset,
                destination,
                dispatch,
            );
        }
    }
    #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
    let _ = dispatch;
    affine_update::<F, CHECK>(column, multiplier, offset, destination)
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline(never)]
fn affine_add_dispatch<F: Scalar, const CHECK: bool>(
    column: &[F],
    multiplier: F,
    offset: F,
    destination: &mut [F],
    dispatch: Dispatch,
) -> bool {
    if dispatch.supports(InstructionSet::Avx2) {
        // SAFETY: Runtime detection checked AVX2.
        return unsafe { affine_add_avx2::<F, CHECK>(column, multiplier, offset, destination) };
    }
    affine_update::<F, CHECK>(column, multiplier, offset, destination)
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
unsafe fn affine_add_avx2<F: Scalar, const CHECK: bool>(
    column: &[F],
    multiplier: F,
    offset: F,
    destination: &mut [F],
) -> bool {
    affine_update::<F, CHECK>(column, multiplier, offset, destination)
}

#[inline(always)]
fn affine_update<F: Scalar, const CHECK: bool>(
    column: &[F],
    multiplier: F,
    offset: F,
    destination: &mut [F],
) -> bool {
    let mut finite = true;
    for (&value, output) in column.iter().zip(destination) {
        *output = *output + multiplier * value + offset;
        if CHECK {
            finite &= output.is_finite();
        }
    }
    finite
}
