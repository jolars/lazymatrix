//! Only for the disposable, serial f64 benchmark crate.
use crate::{LazyMatrix, RawColumn, RawColumns};
use std::sync::LazyLock;

type Dot = unsafe fn(&[f64], &[f64], f64) -> f64;
type Add = unsafe fn(&[f64], f64, f64, &mut [f64]);
#[derive(Clone, Copy, Debug)]
pub(crate) enum Plan {
    Current,
    Matched,
    Flags(bool),
    Global,
    Outer,
    Prepared(Dot, Add),
}

static MODE: LazyLock<String> = LazyLock::new(|| std::env::var("MODE").unwrap());
static GLOBAL: LazyLock<(Dot, Add)> = LazyLock::new(|| {
    if avx() {
        (dot_avx, add_avx)
    } else {
        (dot, add)
    }
});

fn avx() -> bool {
    use crate::dense_kernels::dispatch::{Dispatch, InstructionSet};
    Dispatch::Auto.supports(InstructionSet::Avx2)
}

impl Plan {
    pub(crate) fn new(rows: usize) -> Self {
        match MODE.as_str() {
            "current" => Self::Current,
            "matched" => Self::Matched,
            "flags" => Self::Flags(avx()),
            "global" => Self::Global,
            "outer" => Self::Outer,
            "prepared" => Self::Prepared(
                if rows >= 32 { GLOBAL.0 } else { dot },
                if rows >= 64 { GLOBAL.1 } else { add },
            ),
            _ => unreachable!(),
        }
    }
}

#[inline(always)]
fn dot(x: &[f64], v: &[f64], c: f64) -> f64 {
    crate::reductions::sum_map2(x, v, |a, b| (a - c) * b)
}
#[inline(always)]
fn add(x: &[f64], c: f64, m: f64, y: &mut [f64]) {
    assert_eq!(x.len(), y.len());
    for (out, &a) in y.iter_mut().zip(x) {
        *out += m * (a - c);
    }
}
use crate::dense_kernels::{centered_dot_avx2 as dot_avx, updates::add_centered_avx2 as add_avx};

// Same view construction, fallback, and scaling around each dispatch experiment.
#[inline(always)]
fn sweep<const UPDATE: bool, M: RawColumns<f64>>(
    a: &LazyMatrix<M>,
    v: &[f64],
    sum: f64,
    y: &mut [f64],
    d: impl Fn(&[f64], &[f64], f64) -> f64,
    u: impl Fn(&[f64], f64, f64, &mut [f64]),
) {
    for j in 0..a.ncols() {
        let col = a.column(j);
        let c = col.center();
        let s = col.scale();
        if let Some(x) = col.raw().dense_values().filter(|_| c != 0.) {
            if UPDATE {
                let m = v[j] / s;
                assert!(m.is_normal());
                u(x, c, m, y);
            } else {
                y[j] = d(x, v, c) / s;
            }
        } else if UPDATE {
            col.scaled_add_to(v[j], y);
        } else {
            y[j] = col.dot_with_sum(v, sum);
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn outer<const UPDATE: bool, M: RawColumns<f64>>(
    a: &LazyMatrix<M>,
    v: &[f64],
    sum: f64,
    y: &mut [f64],
) {
    // The caller checked the required CPU feature for the whole sweep.
    sweep::<UPDATE, _>(
        a,
        v,
        sum,
        y,
        |x, v, c| unsafe { dot_avx(x, v, c) },
        |x, c, m, y| unsafe { add_avx(x, c, m, y) },
    )
}

#[inline(never)]
pub fn run<const UPDATE: bool, M: RawColumns<f64>>(
    a: &LazyMatrix<M>,
    v: &[f64],
    sum: f64,
    y: &mut [f64],
) {
    use crate::dense_kernels::{add_centered, centered_dot};
    // All indirect AVX2 calls use pointers selected after runtime detection.
    match a.plan {
        Plan::Current => {
            for j in 0..a.ncols() {
                let col = a.column(j);
                if UPDATE {
                    col.scaled_add_to(v[j], y);
                } else {
                    y[j] = col.dot_with_sum(v, sum);
                }
            }
        }
        Plan::Matched => sweep::<UPDATE, _>(a, v, sum, y, centered_dot, add_centered),
        Plan::Flags(enabled) => sweep::<UPDATE, _>(
            a,
            v,
            sum,
            y,
            |x, v, c| {
                if enabled && x.len() >= 32 {
                    unsafe { dot_avx(x, v, c) }
                } else {
                    dot(x, v, c)
                }
            },
            |x, c, m, y| {
                if enabled && x.len() >= 64 {
                    unsafe { add_avx(x, c, m, y) }
                } else {
                    add(x, c, m, y)
                }
            },
        ),
        Plan::Global => sweep::<UPDATE, _>(
            a,
            v,
            sum,
            y,
            |x, v, c| {
                if x.len() >= 32 {
                    unsafe { (GLOBAL.0)(x, v, c) }
                } else {
                    dot(x, v, c)
                }
            },
            |x, c, m, y| {
                if x.len() >= 64 {
                    unsafe { (GLOBAL.1)(x, c, m, y) }
                } else {
                    add(x, c, m, y)
                }
            },
        ),
        Plan::Outer => {
            if a.nrows() >= if UPDATE { 64 } else { 32 } && avx() {
                unsafe { outer::<UPDATE, _>(a, v, sum, y) }
            } else {
                sweep::<UPDATE, _>(a, v, sum, y, dot, add)
            }
        }
        Plan::Prepared(d, u) => sweep::<UPDATE, _>(
            a,
            v,
            sum,
            y,
            |x, v, c| unsafe { d(x, v, c) },
            |x, c, m, y| unsafe { u(x, c, m, y) },
        ),
    }
}
