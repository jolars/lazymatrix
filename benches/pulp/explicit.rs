//! Explicit V3 vectors with the same reduction trees and scalar tails as LazyMatrix.
use super::{Panel, Simd, TILE, V3, reductions};
use pulp::bytemuck::cast;

#[inline(always)]
fn fused(s: V3, x: &[f64], y: &[f64]) -> f64 {
    let (x, xt) = V3::as_simd_f64s(x);
    let (y, yt) = V3::as_simd_f64s(y);
    let mut acc = [s.splat_f64s(0.0); 4];
    let mut xs = x.chunks_exact(4);
    let mut ys = y.chunks_exact(4);
    for (a, b) in xs.by_ref().zip(ys.by_ref()) {
        for j in 0..4 {
            acc[j] = s.mul_add_f64s(a[j], b[j], acc[j]);
        }
    }
    for (&a, &b) in xs.remainder().iter().zip(ys.remainder()) {
        acc[0] = s.mul_add_f64s(a, b, acc[0]);
    }
    let [a, b, c, d]: [f64; 4] =
        cast(s.add_f64s(s.add_f64s(acc[0], acc[1]), s.add_f64s(acc[2], acc[3])));
    xt.iter()
        .zip(yt)
        .fold((a + b) + (c + d), |sum, (&x, &y)| sum + x * y)
}

macro_rules! raw {
    (f64) => {
        #[inline(always)]
        pub(in super::super) fn raw(s: V3, x: &[f64], y: &[f64]) -> f64 {
            fused(s, x, y)
        }
    };
    (f32) => {
        #[inline(always)]
        pub(in super::super) fn raw(s: V3, x: &[f32], y: &[f32]) -> f32 {
            ordered::<false>(s, x, y, 0.0)
        }
    };
}

// V3 uses eight f32 or four f64 values per register. Keep eight
// logical accumulators in both cases, with type-specific pulp operations.
macro_rules! vectors {
    ($module:ident, $f:ident, $n:literal,
        $reg:ident, $as_simd:ident, $as_mut_simd:ident, $splat:ident, $sub:ident, $add:ident,
        $mul:ident, $div:ident, $less_than:ident, $and:ident, $abs:ident,
        $select:ident, $reduce_min:ident) => {
        pub(super) mod $module {
            use super::*;
            raw!($f);
            type F = $f;
            type VecReg = <V3 as Simd>::$reg;

            #[inline(always)]
            fn split(x: &[F]) -> (&[VecReg], &[F]) {
                V3::$as_simd(x)
            }

            #[inline(always)]
            fn split_mut(x: &mut [F]) -> (&mut [VecReg], &mut [F]) {
                V3::$as_mut_simd(x)
            }

            #[inline(always)]
            fn ordered<const CENTER: bool>(s: V3, x: &[F], y: &[F], c: F) -> F {
                assert_eq!(x.len(), y.len());
                let end = x.len() / 8 * 8;
                let mut acc = [s.$splat(0.0); $n];
                let center = s.$splat(c);
                for (a, b) in split(&x[..end])
                    .0
                    .chunks_exact($n)
                    .zip(split(&y[..end]).0.chunks_exact($n))
                {
                    for i in 0..$n {
                        let v = if CENTER { s.$sub(a[i], center) } else { a[i] };
                        acc[i] = s.$add(acc[i], s.$mul(v, b[i]));
                    }
                }
                let mut sum = reductions::combine::<F>(cast(acc));
                for (&a, &b) in x[end..].iter().zip(&y[end..]) {
                    sum += if CENTER { (a - c) * b } else { a * b };
                }
                sum
            }

            #[inline(always)]
            pub(in super::super) fn centered(s: V3, x: &[F], y: &[F], c: F) -> F {
                ordered::<true>(s, x, y, c)
            }

            #[inline(always)]
            pub(in super::super) fn pair(s: V3, x: &[F], w: &[F], c: F, scale: F) -> (F, F) {
                assert_eq!(x.len(), w.len());
                let end = x.len() / 8 * 8;
                let mut sums = [s.$splat(0.0); $n];
                let mut squares = sums;
                let center = s.$splat(c);
                let divisor = s.$splat(scale);
                for (a, b) in split(&x[..end])
                    .0
                    .chunks_exact($n)
                    .zip(split(&w[..end]).0.chunks_exact($n))
                {
                    for i in 0..$n {
                        let v = s.$div(s.$sub(a[i], center), divisor);
                        let weighted = s.$mul(b[i], v);
                        sums[i] = s.$add(sums[i], weighted);
                        squares[i] = s.$add(squares[i], s.$mul(weighted, v));
                    }
                }
                let mut sum = reductions::combine::<F>(cast(sums));
                let mut square = reductions::combine::<F>(cast(squares));
                for (&a, &b) in x[end..].iter().zip(&w[end..]) {
                    let v = (a - c) / scale;
                    sum += b * v;
                    square += b * v * v;
                }
                (sum, square)
            }

            #[inline(always)]
            pub(in super::super) fn update(s: V3, x: &[F], y: &mut [F], alpha: F) -> bool {
                let (x, xt) = split(x);
                let (y, yt) = split_mut(y);
                let zero = s.$splat(0.0);
                let inf = s.$splat(F::INFINITY);
                let factor = s.$splat(alpha);
                let mut valid = s.$less_than(zero, inf);
                for (&a, b) in x.iter().zip(y) {
                    *b = s.$add(*b, s.$mul(factor, a));
                    valid = s.$and(valid, s.$less_than(s.$abs(*b), inf));
                }
                let test = s.$select(valid, s.$splat(1.0), zero);
                let mut ok = s.$reduce_min(test) == 1.0;
                for (&a, b) in xt.iter().zip(yt) {
                    *b += alpha * a;
                    ok &= b.is_finite();
                }
                ok
            }

            #[inline(always)]
            pub(in super::super) fn gram(
                s: V3,
                x: &Panel<F>,
                y: &Panel<F>,
                out: &mut Panel<F>,
                w: &[F],
                (nj, nk): (usize, usize),
                diagonal: bool,
            ) {
                let mut groups = w.chunks_exact(4);
                for (g, weights) in groups.by_ref().enumerate() {
                    let start = g * 4 * TILE;
                    let left = &x[start..][..4 * TILE];
                    let right = &y[start..][..4 * TILE];
                    for (a, row) in out.chunks_exact_mut(TILE).take(nj).enumerate() {
                        let first = if diagonal { a } else { 0 };
                        let scalar: [F; 4] =
                            std::array::from_fn(|r| left[r * TILE + a] * weights[r]);
                        let factors = scalar.map(|v| s.$splat(v));
                        let rhs: [_; 4] =
                            std::array::from_fn(|r| split(&right[r * TILE + first..r * TILE + nk]));
                        let (body, tail) = split_mut(&mut row[first..nk]);
                        for (i, d) in body.iter_mut().enumerate() {
                            let mut sum = *d;
                            for r in 0..4 {
                                sum = s.$add(sum, s.$mul(factors[r], rhs[r].0[i]));
                            }
                            *d = sum;
                        }
                        for (i, d) in tail.iter_mut().enumerate() {
                            for r in 0..4 {
                                *d += scalar[r] * rhs[r].1[i];
                            }
                        }
                    }
                }
                for (r, &weight) in (w.len() / 4 * 4..).zip(groups.remainder()) {
                    for (a, row) in out.chunks_exact_mut(TILE).take(nj).enumerate() {
                        let first = if diagonal { a } else { 0 };
                        let v = x[r * TILE + a] * weight;
                        let factor = s.$splat(v);
                        let (body, tail) = split_mut(&mut row[first..nk]);
                        let (rhs, rest) = split(&y[r * TILE + first..r * TILE + nk]);
                        for (d, &b) in body.iter_mut().zip(rhs) {
                            *d = s.$add(*d, s.$mul(factor, b));
                        }
                        for (d, &b) in tail.iter_mut().zip(rest) {
                            *d += v * b;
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
    1,
    f32s,
    as_simd_f32s,
    as_mut_simd_f32s,
    splat_f32s,
    sub_f32s,
    add_f32s,
    mul_f32s,
    div_f32s,
    less_than_f32s,
    and_m32s,
    abs_f32s,
    select_f32s,
    reduce_min_f32s
);
vectors!(
    double,
    f64,
    2,
    f64s,
    as_simd_f64s,
    as_mut_simd_f64s,
    splat_f64s,
    sub_f64s,
    add_f64s,
    mul_f64s,
    div_f64s,
    less_than_f64s,
    and_m64s,
    abs_f64s,
    select_f64s,
    reduce_min_f64s
);
