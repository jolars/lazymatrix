//! Three implementations of each kernel with a common call boundary.
use super::{Dispatch, gram, weighted};
use crate::{Scalar, gram::TILE, reductions};
use pulp::{Arch, Simd, x86::V3};
use std::sync::LazyLock;

#[path = "explicit.rs"]
mod explicit;
#[path = "measure.rs"]
mod measure;
#[cfg(feature = "std-arch")]
#[path = "std_arch.rs"]
mod std_arch;

const CURRENT: u8 = 0;
const SECOND: u8 = 1;
const EXPLICIT: u8 = 2;
const PANEL: usize = TILE * TILE;
type Panel<F> = [F; PANEL];
static ARCH: LazyLock<Arch> = LazyLock::new(Arch::new);

#[inline(always)]
fn engine() -> Option<V3> {
    if Dispatch::current() == Dispatch::Auto {
        if let Arch::V3(simd) = *ARCH {
            return Some(simd);
        }
    }
    None
}

// Match the CPU check, policy, and length cutoffs for the two explicit
// implementations. The std::arch functions supply their own target boundary.
macro_rules! vectorize {
    ($mode:ident, $simd:ident, $intrinsics:expr, $body:expr) => {{
        #[cfg(feature = "std-arch")]
        let output = if $mode == SECOND {
            // SAFETY: The cached V3 token guarantees both AVX2 and FMA.
            unsafe { $intrinsics }
        } else {
            Simd::vectorize($simd, || $body)
        };
        #[cfg(not(feature = "std-arch"))]
        let output = Simd::vectorize($simd, || $body);
        output
    }};
}

trait Kernels: Scalar {
    fn raw<const M: u8>(x: &[Self], y: &[Self]) -> Self;
    fn centered<const M: u8>(x: &[Self], y: &[Self], center: Self) -> Self;
    fn update<const M: u8>(x: &[Self], y: &mut [Self], alpha: Self) -> bool;
    fn pair<const M: u8>(x: &[Self], w: &[Self], center: Self, scale: Self) -> (Self, Self);
    fn gram<const M: u8>(
        x: &Panel<Self>,
        y: &Panel<Self>,
        out: &mut Panel<Self>,
        w: &[Self],
        cols: (usize, usize),
        diagonal: bool,
    );
}

macro_rules! kernels {
    ($f:ident, $ops:ident, $min:literal, $width:literal, $fused:literal, $raw:path) => {
        impl Kernels for $f {
            #[inline(never)]
            fn raw<const M: u8>(x: &[Self], y: &[Self]) -> Self {
                if M == CURRENT {
                    return super::dot_with_dispatch(x, y, Dispatch::Auto);
                }
                assert_eq!(x.len(), y.len());
                if x.len() >= $min && ($fused || x.len() <= 8192) {
                    if let Some(s) = engine() {
                        let sum = vectorize!(M, s, $raw(x, y), {
                            if M == EXPLICIT {
                                explicit::$ops::raw(s, x, y)
                            } else if $fused {
                                super::plain_dot_avx2(x, y)
                            } else {
                                reductions::sum_map2(x, y, |a, b| a * b)
                            }
                        });
                        if !$fused || sum.is_finite() {
                            return sum;
                        }
                    }
                }
                reductions::dot(x, y)
            }

            #[inline(never)]
            fn centered<const M: u8>(x: &[Self], y: &[Self], c: Self) -> Self {
                if M == CURRENT {
                    return super::centered_dot_with_dispatch(x, y, c, Dispatch::Auto);
                }
                if x.len() >= $min {
                    if let Some(s) = engine() {
                        return vectorize!(M, s, std_arch::$ops::ordered::<true>(x, y, c), {
                            if M == EXPLICIT {
                                explicit::$ops::centered(s, x, y, c)
                            } else {
                                reductions::sum_map2(x, y, |a, b| (a - c) * b)
                            }
                        });
                    }
                }
                reductions::sum_map2(x, y, |a, b| (a - c) * b)
            }

            #[inline(never)]
            fn update<const M: u8>(x: &[Self], y: &mut [Self], alpha: Self) -> bool {
                if M == CURRENT {
                    return super::add_scaled_checked(x, alpha, y);
                }
                assert_eq!(x.len(), y.len());
                if x.len() >= 32 {
                    if let Some(s) = engine() {
                        return vectorize!(M, s, std_arch::$ops::update(x, y, alpha), {
                            if M == EXPLICIT {
                                explicit::$ops::update(s, x, y, alpha)
                            } else if cfg!(target_feature = "avx2") {
                                super::update_and_check(x, alpha, y)
                            } else {
                                super::plain_add_scaled_checked_avx2(x, alpha, y)
                            }
                        });
                    }
                }
                super::update_and_check(x, alpha, y)
            }

            #[inline(never)]
            fn pair<const M: u8>(x: &[Self], w: &[Self], c: Self, scale: Self) -> (Self, Self) {
                if M == CURRENT {
                    return weighted::weighted_sum_and_squared_norm(x, w, c, scale);
                }
                if x.len() >= 32 {
                    if let Some(s) = engine() {
                        return vectorize!(M, s, std_arch::$ops::pair(x, w, c, scale), {
                            if M == EXPLICIT {
                                explicit::$ops::pair(s, x, w, c, scale)
                            } else {
                                weighted::weighted_pair_blocks(x, w, c, scale)
                            }
                        });
                    }
                }
                reductions::sum_pair_map2(x, w, |a, b| {
                    let v = (a - c) / scale;
                    (b * v, b * v * v)
                })
            }

            #[inline(never)]
            fn gram<const M: u8>(
                x: &Panel<Self>,
                y: &Panel<Self>,
                out: &mut Panel<Self>,
                w: &[Self],
                cols: (usize, usize),
                diagonal: bool,
            ) {
                if M == CURRENT {
                    return gram::accumulate_gram_panel(x, y, out, w, cols, diagonal);
                }
                if w.len() >= 4 && cols.1 >= $width {
                    if let Some(s) = engine() {
                        return vectorize!(
                            M,
                            s,
                            std_arch::$ops::gram(x, y, out, w, cols, diagonal),
                            {
                                if M == EXPLICIT {
                                    explicit::$ops::gram(s, x, y, out, w, cols, diagonal)
                                } else {
                                    gram::accumulate(x, y, out, w, cols, diagonal)
                                }
                            }
                        );
                    }
                }
                gram::accumulate(x, y, out, w, cols, diagonal)
            }
        }
    };
}

kernels!(f32, single, 64, 16, false, std_arch::raw_f32);
kernels!(f64, double, 32, 8, true, std_arch::fused);

pub fn run() {
    assert!(
        matches!(*ARCH, Arch::V3(_)),
        "this probe requires x86-64-v3"
    );
    measure::run();
}
