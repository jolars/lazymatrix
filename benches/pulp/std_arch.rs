//! AVX2 counterparts to the explicit pulp kernels.

use super::{Panel, TILE, reductions};
use std::arch::x86_64::*;

// Each type keeps eight logical accumulators for ordered reductions. The
// array chunks prove the load and store bounds without requiring alignment.
macro_rules! vectors {
    ($module:ident, $float:ident, $reg:ident, $lanes:literal, $registers:literal,
        $load:ident, $store:ident, $splat:ident, $add:ident, $sub:ident, $mul:ident,
        $divide:ident, $and:ident, $andnot:ident, $cmp:ident, $movemask:ident) => {
        pub(super) mod $module {
            use super::*;

            type F = $float;
            type Chunk = [F; $lanes];
            type Reg = $reg;

            #[target_feature(enable = "avx2")]
            #[inline]
            pub(super) fn load(chunk: &Chunk) -> Reg {
                // SAFETY: The array contains a full register of initialized values.
                unsafe { $load(chunk.as_ptr()) }
            }

            #[target_feature(enable = "avx2")]
            #[inline]
            pub(super) fn store(chunk: &mut Chunk, value: Reg) {
                // SAFETY: The array is writable for a full register.
                unsafe { $store(chunk.as_mut_ptr(), value) }
            }

            #[target_feature(enable = "avx2")]
            #[inline]
            fn combine(registers: [Reg; $registers]) -> F {
                let mut lanes = [0.0; 8];
                for (chunk, register) in lanes.as_chunks_mut::<$lanes>().0.iter_mut().zip(registers)
                {
                    store(chunk, register);
                }
                reductions::combine(lanes)
            }

            #[target_feature(enable = "avx2")]
            #[inline]
            pub(in super::super) fn ordered<const CENTER: bool>(x: &[F], y: &[F], center: F) -> F {
                assert_eq!(x.len(), y.len());
                let (x, x_tail) = x.as_chunks::<8>();
                let (y, y_tail) = y.as_chunks::<8>();
                let packed_center = $splat(center);
                let mut sums = [$splat(0.0); $registers];
                for (a, b) in x.iter().zip(y) {
                    let a = a.as_chunks::<$lanes>().0;
                    let b = b.as_chunks::<$lanes>().0;
                    for lane in 0..$registers {
                        let value = load(&a[lane]);
                        let value = if CENTER {
                            $sub(value, packed_center)
                        } else {
                            value
                        };
                        sums[lane] = $add(sums[lane], $mul(value, load(&b[lane])));
                    }
                }
                let mut sum = combine(sums);
                for (&a, &b) in x_tail.iter().zip(y_tail) {
                    sum += if CENTER { (a - center) * b } else { a * b };
                }
                sum
            }

            #[target_feature(enable = "avx2")]
            #[inline]
            pub(in super::super) fn pair(x: &[F], weights: &[F], center: F, scale: F) -> (F, F) {
                assert_eq!(x.len(), weights.len());
                let (x, x_tail) = x.as_chunks::<8>();
                let (weights, w_tail) = weights.as_chunks::<8>();
                let packed_center = $splat(center);
                let divisor = $splat(scale);
                let mut sums = [$splat(0.0); $registers];
                let mut squares = sums;
                for (x, weights) in x.iter().zip(weights) {
                    let x = x.as_chunks::<$lanes>().0;
                    let weights = weights.as_chunks::<$lanes>().0;
                    for lane in 0..$registers {
                        let value = $divide($sub(load(&x[lane]), packed_center), divisor);
                        let weighted = $mul(load(&weights[lane]), value);
                        sums[lane] = $add(sums[lane], weighted);
                        squares[lane] = $add(squares[lane], $mul(weighted, value));
                    }
                }
                let mut sum = combine(sums);
                let mut square = combine(squares);
                for (&x, &weight) in x_tail.iter().zip(w_tail) {
                    let value = (x - center) / scale;
                    let weighted = weight * value;
                    sum += weighted;
                    square += weighted * value;
                }
                (sum, square)
            }

            #[target_feature(enable = "avx2")]
            #[inline]
            pub(in super::super) fn update(x: &[F], y: &mut [F], alpha: F) -> bool {
                let (x, x_tail) = x.as_chunks::<$lanes>();
                let (y, y_tail) = y.as_chunks_mut::<$lanes>();
                let factor = $splat(alpha);
                let infinity = $splat(F::INFINITY);
                let sign = $splat(-0.0);
                let mut valid = $cmp::<_CMP_LT_OQ>($splat(0.0), infinity);
                for (x, y) in x.iter().zip(y) {
                    let result = $add(load(y), $mul(factor, load(x)));
                    store(y, result);
                    valid = $and(valid, $cmp::<_CMP_LT_OQ>($andnot(sign, result), infinity));
                }
                let mut all_finite = $movemask(valid) == (1 << $lanes) - 1;
                for (&x, y) in x_tail.iter().zip(y_tail) {
                    *y += alpha * x;
                    all_finite &= y.is_finite();
                }
                all_finite
            }

            #[target_feature(enable = "avx2")]
            #[inline]
            pub(in super::super) fn gram(
                left: &Panel<F>,
                right: &Panel<F>,
                output: &mut Panel<F>,
                weights: &[F],
                (nj, nk): (usize, usize),
                diagonal: bool,
            ) {
                let (groups, tail) = weights.as_chunks::<4>();
                for (group, weights) in groups.iter().enumerate() {
                    let start = group * 4 * TILE;
                    let left = &left[start..][..4 * TILE];
                    let right = &right[start..][..4 * TILE];
                    for (a, row) in output.chunks_exact_mut(TILE).take(nj).enumerate() {
                        let first = if diagonal { a } else { 0 };
                        let scalar: [F; 4] =
                            std::array::from_fn(|r| left[r * TILE + a] * weights[r]);
                        let factors = scalar.map(|value| $splat(value));
                        let rhs: [_; 4] = std::array::from_fn(|r| {
                            right[r * TILE + first..r * TILE + nk].as_chunks::<$lanes>()
                        });
                        let (body, tail) = row[first..nk].as_chunks_mut::<$lanes>();
                        for (i, dst) in body.iter_mut().enumerate() {
                            let mut sum = load(dst);
                            for r in 0..4 {
                                sum = $add(sum, $mul(factors[r], load(&rhs[r].0[i])));
                            }
                            store(dst, sum);
                        }
                        for (i, dst) in tail.iter_mut().enumerate() {
                            for r in 0..4 {
                                *dst += scalar[r] * rhs[r].1[i];
                            }
                        }
                    }
                }
                for (r, &weight) in (groups.len() * 4..).zip(tail) {
                    for (a, row) in output.chunks_exact_mut(TILE).take(nj).enumerate() {
                        let first = if diagonal { a } else { 0 };
                        let scalar = left[r * TILE + a] * weight;
                        let factor = $splat(scalar);
                        let (body, tail) = row[first..nk].as_chunks_mut::<$lanes>();
                        let (rhs, rest) =
                            right[r * TILE + first..r * TILE + nk].as_chunks::<$lanes>();
                        for (dst, src) in body.iter_mut().zip(rhs) {
                            store(dst, $add(load(dst), $mul(factor, load(src))));
                        }
                        for (dst, &src) in tail.iter_mut().zip(rest) {
                            *dst += scalar * src;
                        }
                    }
                }
            }
        }
    };
}

vectors!(
    single,
    f32,
    __m256,
    8,
    1,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_set1_ps,
    _mm256_add_ps,
    _mm256_sub_ps,
    _mm256_mul_ps,
    _mm256_div_ps,
    _mm256_and_ps,
    _mm256_andnot_ps,
    _mm256_cmp_ps,
    _mm256_movemask_ps
);
vectors!(
    double,
    f64,
    __m256d,
    4,
    2,
    _mm256_loadu_pd,
    _mm256_storeu_pd,
    _mm256_set1_pd,
    _mm256_add_pd,
    _mm256_sub_pd,
    _mm256_mul_pd,
    _mm256_div_pd,
    _mm256_and_pd,
    _mm256_andnot_pd,
    _mm256_cmp_pd,
    _mm256_movemask_pd
);

#[target_feature(enable = "avx2")]
#[inline]
pub(super) fn raw_f32(x: &[f32], y: &[f32]) -> f32 {
    single::ordered::<false>(x, y, 0.0)
}

#[target_feature(enable = "avx2,fma")]
#[inline]
pub(super) fn fused(x: &[f64], y: &[f64]) -> f64 {
    let (x, x_tail) = x.as_chunks::<16>();
    let (y, y_tail) = y.as_chunks::<16>();
    let mut acc = [_mm256_setzero_pd(); 4];
    for (x, y) in x.iter().zip(y) {
        let x = x.as_chunks::<4>().0;
        let y = y.as_chunks::<4>().0;
        for lane in 0..4 {
            acc[lane] = _mm256_fmadd_pd(double::load(&x[lane]), double::load(&y[lane]), acc[lane]);
        }
    }
    let (x, x_tail) = x_tail.as_chunks::<4>();
    let (y, y_tail) = y_tail.as_chunks::<4>();
    for (x, y) in x.iter().zip(y) {
        acc[0] = _mm256_fmadd_pd(double::load(x), double::load(y), acc[0]);
    }
    let packed = _mm256_add_pd(_mm256_add_pd(acc[0], acc[1]), _mm256_add_pd(acc[2], acc[3]));
    let mut lanes = [0.0; 4];
    double::store(&mut lanes, packed);
    let [a, b, c, d] = lanes;
    x_tail
        .iter()
        .zip(y_tail)
        .fold((a + b) + (c + d), |sum, (&x, &y)| sum + x * y)
}
