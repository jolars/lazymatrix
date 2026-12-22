//! Paired reductions over contiguous primitive floats.

use std::arch::x86_64::*;

// Keep eight logical accumulators in both precisions so the reduction tree
// and scalar tail match the portable kernel.
macro_rules! pair {
    ($name:ident, $float:ty, $regs:literal,
     $splat:ident, $load:ident, $store:ident, $sub:ident, $div:ident, $mul:ident, $add:ident) => {
        #[target_feature(enable = "avx2")]
        pub(super) unsafe fn $name(
            column: &[$float],
            weights: &[$float],
            center: $float,
            scale: $float,
        ) -> ($float, $float) {
            assert_eq!(column.len(), weights.len(), "reduction: length mismatch");
            let packed_center = $splat(center);
            let divisor = $splat(scale);
            let mut sums = [$splat(0.0); $regs];
            let mut squares = sums;
            let mut columns = column.chunks_exact(8);
            let mut weights = weights.chunks_exact(8);
            for (x, w) in columns.by_ref().zip(weights.by_ref()) {
                for lane in 0..$regs {
                    let start = lane * (8 / $regs);
                    // SAFETY: Each chunk holds eight scalars. Each load stays
                    // within the chunk and does not require SIMD alignment.
                    let (x, w) =
                        unsafe { ($load(x.as_ptr().add(start)), $load(w.as_ptr().add(start))) };
                    let value = $div($sub(x, packed_center), divisor);
                    let weighted = $mul(w, value);
                    sums[lane] = $add(sums[lane], weighted);
                    squares[lane] = $add(squares[lane], $mul(weighted, value));
                }
            }
            let mut sum_lanes = [0.0; 8];
            let mut square_lanes = [0.0; 8];
            for lane in 0..$regs {
                let start = lane * (8 / $regs);
                // SAFETY: The unaligned stores cover disjoint pieces of the
                // two eight-element arrays.
                unsafe {
                    $store(sum_lanes.as_mut_ptr().add(start), sums[lane]);
                    $store(square_lanes.as_mut_ptr().add(start), squares[lane]);
                }
            }
            let mut sum = crate::reductions::combine(sum_lanes);
            let mut square = crate::reductions::combine(square_lanes);
            for (&x, &w) in columns.remainder().iter().zip(weights.remainder()) {
                let value = (x - center) / scale;
                let weighted = w * value;
                sum += weighted;
                square += weighted * value;
            }
            (sum, square)
        }
    };
}

pair!(
    pair_f32,
    f32,
    1,
    _mm256_set1_ps,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_sub_ps,
    _mm256_div_ps,
    _mm256_mul_ps,
    _mm256_add_ps
);
pair!(
    pair_f64,
    f64,
    2,
    _mm256_set1_pd,
    _mm256_loadu_pd,
    _mm256_storeu_pd,
    _mm256_sub_pd,
    _mm256_div_pd,
    _mm256_mul_pd,
    _mm256_add_pd
);
