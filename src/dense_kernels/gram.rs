use crate::{Scalar, gram::TILE};

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
use super::dispatch::{Dispatch, InstructionSet, meets_minimum};

#[inline(always)]
pub(crate) fn accumulate_gram_panel<F: Scalar>(
    left: &[F; TILE * TILE],
    right: &[F; TILE * TILE],
    block: &mut [F; TILE * TILE],
    weights: &[F],
    columns: (usize, usize),
    diagonal: bool,
) {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if weights.len() >= 4
        && meets_minimum::<F>(columns.1, 16, 8)
        && Dispatch::Auto.supports(InstructionSet::Avx2)
    {
        // SAFETY: Runtime detection checked AVX2.
        unsafe { accumulate_avx2(left, right, block, weights, columns, diagonal) };
        return;
    }
    accumulate(left, right, block, weights, columns, diagonal);
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_avx2<F: Scalar>(
    left: &[F; TILE * TILE],
    right: &[F; TILE * TILE],
    block: &mut [F; TILE * TILE],
    weights: &[F],
    columns: (usize, usize),
    diagonal: bool,
) {
    accumulate(left, right, block, weights, columns, diagonal);
}

#[inline(always)]
fn accumulate<F: Scalar>(
    left: &[F; TILE * TILE],
    right: &[F; TILE * TILE],
    block: &mut [F; TILE * TILE],
    weights: &[F],
    (nj, nk): (usize, usize),
    diagonal: bool,
) {
    // Update across columns so each lane follows the original row order.
    // Four input rows share each load and store of the accumulators. On
    // AVX-512 targets the compiler's single-row loop is faster for wide f32
    // panels.
    let grouped = if cfg!(target_feature = "avx512f") && std::mem::size_of::<F>() == 4 {
        0
    } else {
        weights.len()
    };
    let mut groups = weights[..grouped].chunks_exact(4);
    for (group, w) in groups.by_ref().enumerate() {
        let start = group * 4 * TILE;
        let x = &left[start..][..4 * TILE];
        let y = &right[start..][..4 * TILE];
        for (a, dst) in block.chunks_exact_mut(TILE).take(nj).enumerate() {
            let x0 = x[a] * w[0];
            let x1 = x[TILE + a] * w[1];
            let x2 = x[2 * TILE + a] * w[2];
            let x3 = x[3 * TILE + a] * w[3];
            let first = if diagonal { a } else { 0 };
            for (b, sum) in dst[..nk].iter_mut().enumerate().skip(first) {
                let s0 = *sum + x0 * y[b];
                let s1 = s0 + x1 * y[TILE + b];
                let s2 = s1 + x2 * y[2 * TILE + b];
                *sum = s2 + x3 * y[3 * TILE + b];
            }
        }
    }
    let tail = grouped - groups.remainder().len();
    for (r, &weight) in (tail..).zip(&weights[tail..]) {
        let x = &left[r * TILE..][..nj];
        let y = &right[r * TILE..][..nk];
        for (a, (&value, dst)) in x.iter().zip(block.chunks_exact_mut(TILE)).enumerate() {
            let weighted = value * weight;
            let first = if diagonal { a } else { 0 };
            for (sum, &rhs) in dst[first..nk].iter_mut().zip(&y[first..]) {
                *sum = *sum + weighted * rhs;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check<F: Scalar>() {
        let convert = |value| F::from_f64(value).unwrap();
        let left = std::array::from_fn(|i| convert((i % 7) as f64 - 2.0));
        let mut right = std::array::from_fn(|i| convert((i % 11) as f64 * 0.125));
        right[TILE + 4] = F::infinity();
        let weights = [1e30, 0.0, -1e30, 0.5, -2.0, 0.125, -0.5, 1.0, 0.25].map(convert);

        for (columns, diagonal) in [((32, 32), false), ((17, 26), false), ((31, 31), true)] {
            let (nj, nk) = columns;
            let rhs = if diagonal { &left } else { &right };
            let mut actual = [F::one(); TILE * TILE];
            let mut expected = actual;
            accumulate_gram_panel(&left, rhs, &mut actual, &weights, columns, diagonal);
            for (r, &weight) in weights.iter().enumerate() {
                for a in 0..nj {
                    let weighted = left[r * TILE + a] * weight;
                    let first = if diagonal { a } else { 0 };
                    for b in first..nk {
                        let sum = &mut expected[a * TILE + b];
                        *sum = *sum + weighted * rhs[r * TILE + b];
                    }
                }
            }
            for (&actual, expected) in actual.iter().zip(expected) {
                if expected.is_nan() {
                    assert!(actual.is_nan());
                } else {
                    assert_eq!(actual, expected);
                    assert_eq!(actual.is_sign_negative(), expected.is_sign_negative());
                }
            }
        }
    }

    #[test]
    fn gram_panel_preserves_order_and_leaves_inactive_entries_alone() {
        check::<f32>();
        check::<f64>();
    }
}
