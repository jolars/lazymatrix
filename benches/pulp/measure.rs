use super::*;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::{hint::black_box, time::Instant};

fn same<F: Scalar>(a: F, b: F) {
    if a.is_nan() {
        assert!(b.is_nan());
    } else {
        assert_eq!(a, b);
        assert_eq!(a.is_sign_negative(), b.is_sign_negative());
    }
}

fn random<F: Scalar>(rng: &mut ChaCha8Rng) -> F {
    F::from_f64(rng.random_range(-1.0..1.0)).unwrap()
}

fn check_pair<F: Kernels, const M: u8>(x: &[F], w: &[F], c: F, scale: F) {
    let (a, b) = F::pair::<CURRENT>(x, w, c, scale);
    let (u, v) = F::pair::<M>(x, w, c, scale);
    same(a, u);
    same(b, v);
}

fn check_vector<F: Kernels, const M: u8>(x: &[F], y: &[F], c: F, scale: F) {
    same(F::raw::<CURRENT>(x, y), F::raw::<M>(x, y));
    same(F::centered::<CURRENT>(x, y, c), F::centered::<M>(x, y, c));
    check_pair::<F, M>(x, y, c, scale);
    let mut expected = y.to_vec();
    let mut actual = y.to_vec();
    let valid = F::update::<CURRENT>(x, &mut expected, scale);
    assert_eq!(valid, F::update::<M>(x, &mut actual, scale));
    assert_eq!(valid, actual.iter().all(|v| v.is_finite()));
    for (a, b) in expected.into_iter().zip(actual) {
        same(a, b);
    }
}

fn validate<F: Kernels>(rng: &mut ChaCha8Rng) {
    let c = F::from_f64(0.375).unwrap();
    let scale = F::from_f64(-1.75).unwrap();
    let mut x: Vec<F> = (0..8200).map(|_| random(rng)).collect();
    let mut y: Vec<F> = (0..8200).map(|_| random(rng)).collect();
    for divisor in [F::min_positive_value(), -F::max_value(), F::infinity()] {
        for n in [31, 32, 37, 64, 69] {
            check_pair::<F, SECOND>(&x[1..1 + n], &y[2..2 + n], c, divisor);
            check_pair::<F, EXPLICIT>(&x[1..1 + n], &y[2..2 + n], c, divisor);
        }
    }
    for special in 0..4 {
        match special {
            1 => {
                x[1] = F::max_value();
                x[9] = -F::max_value();
                x[17] = F::max_value();
                y[2] = F::one();
                y[10] = F::one();
                y[18] = F::one();
            }
            2 => {
                x[1] = -F::zero();
                x[9] = F::min_positive_value();
                x[17] = F::zero();
                x[66] = F::infinity();
            }
            3 => {
                x[2] = F::nan();
                y[34] = F::neg_infinity();
            }
            _ => (),
        }
        for n in (0..=96).chain([127, 128, 129, 535, 536, 537, 4096, 8191, 8192, 8193]) {
            let a = &x[1..1 + n];
            let b = &y[2..2 + n];
            check_vector::<F, SECOND>(a, b, c, scale);
            check_vector::<F, EXPLICIT>(a, b, c, scale);
        }
    }
    let left: Panel<F> = std::array::from_fn(|_| random(rng));
    let mut right: Panel<F> = std::array::from_fn(|_| random(rng));
    let initial: Panel<F> = std::array::from_fn(|_| random(rng));
    let mut weights: [F; TILE] = std::array::from_fn(|_| random(rng));
    for special in [false, true] {
        if special {
            right[12] = F::infinity();
            weights[0] = F::zero();
            weights[5] = F::nan();
        }
        for rows in [0, 1, 3, 4, 5, 7, 8, 17, 29, 31, 32] {
            for (nj, nk, diag) in [
                (32, 32, false),
                (32, 32, true),
                (31, 31, true),
                (17, 26, false),
                (5, 7, false),
                (1, 8, false),
                (8, 16, false),
            ] {
                let rhs = if diag { &left } else { &right };
                let mut expected = initial;
                let mut alternative = initial;
                let mut explicit = initial;
                let w = &weights[..rows];
                F::gram::<CURRENT>(&left, rhs, &mut expected, w, (nj, nk), diag);
                F::gram::<SECOND>(&left, rhs, &mut alternative, w, (nj, nk), diag);
                F::gram::<EXPLICIT>(&left, rhs, &mut explicit, w, (nj, nk), diag);
                for i in 0..PANEL {
                    same(expected[i], alternative[i]);
                    same(expected[i], explicit[i]);
                }
            }
        }
    }
}

// Balance all six execution orders within each group of rounds.
const ORDERS: [[u8; 3]; 6] = [
    [0, 1, 2],
    [2, 1, 0],
    [1, 2, 0],
    [0, 2, 1],
    [2, 0, 1],
    [1, 0, 2],
];
const NAMES: [&str; 3] = [
    "current",
    if cfg!(feature = "std-arch") {
        "std_arch"
    } else {
        "dispatch"
    },
    "explicit",
];
const RAW: u8 = 0;
const CENTERED: u8 = 1;
const UPDATE: u8 = 2;
const PAIR: u8 = 3;

fn vectors<F: Kernels, const OP: u8, const M: u8>(x: &[F], y: &[F], passes: usize) -> f64 {
    let c = black_box(F::from_f64(0.375).unwrap());
    let scale = black_box(F::from_f64(-1.75).unwrap());
    let alpha = black_box(F::from_f64(0.03125).unwrap());
    let mut dst = y.to_vec();
    let n = y.len();
    let start = Instant::now();
    for pass in 0..passes {
        let factor = if pass % 2 == 0 { alpha } else { -alpha };
        for values in x.chunks_exact(n) {
            let values = black_box(values);
            match OP {
                RAW => {
                    black_box(F::raw::<M>(values, black_box(y)));
                }
                CENTERED => {
                    black_box(F::centered::<M>(values, black_box(y), c));
                }
                UPDATE => {
                    assert!(F::update::<M>(values, black_box(&mut dst), factor));
                }
                PAIR => {
                    black_box(F::pair::<M>(values, black_box(y), c, scale));
                }
                _ => unreachable!(),
            }
        }
    }
    let elapsed = start.elapsed();
    black_box(dst);
    elapsed.as_secs_f64() * 1e9 / (passes * (x.len() / n)) as f64
}

fn trial<F: Kernels, const OP: u8>(x: &[F], y: &[F], rounds: usize) {
    let n = y.len();
    let cols = x.len() / n;
    let passes = (4_000_000 / x.len()).max(2).next_multiple_of(2);
    let op = ["raw", "centered", "update", "pair"][OP as usize];
    for round in 0..=rounds {
        for m in ORDERS[round % 6] {
            let ns = match m {
                CURRENT => vectors::<F, OP, CURRENT>(x, y, passes),
                SECOND => vectors::<F, OP, SECOND>(x, y, passes),
                _ => vectors::<F, OP, EXPLICIT>(x, y, passes),
            };
            if round != 0 {
                println!(
                    "{},{op},{n},{cols},0,false,{round},{},{},{ns:.6}",
                    std::any::type_name::<F>(),
                    NAMES[m as usize],
                    passes * cols
                );
            }
        }
    }
}

fn panels<F: Kernels, const M: u8>(
    left: &Panel<F>,
    right: &Panel<F>,
    w: &[F],
    cols: (usize, usize),
    diag: bool,
    calls: usize,
) -> f64 {
    let mut block = [F::zero(); PANEL];
    let start = Instant::now();
    for _ in 0..calls {
        F::gram::<M>(
            black_box(left),
            black_box(right),
            black_box(&mut block),
            black_box(w),
            black_box(cols),
            black_box(diag),
        );
    }
    let elapsed = start.elapsed();
    black_box(block);
    elapsed.as_secs_f64() * 1e9 / calls as f64
}

fn bench<F: Kernels>(rounds: usize) {
    let mut rng = ChaCha8Rng::seed_from_u64(7219);
    for policy in [Dispatch::Auto, Dispatch::Portable] {
        policy.run(|| validate::<F>(&mut rng));
    }
    eprintln!("{} validation passed", std::any::type_name::<F>());
    if rounds == 0 {
        return;
    }
    for (n, cols) in [
        (31, 64),
        (32, 64),
        (64, 64),
        (129, 64),
        (536, 64),
        (4096, 64),
        (8192, 64),
        (8193, 64),
        (536, 17322),
        (262144, 1),
    ] {
        let x: Vec<F> = (0..n * cols).map(|_| random(&mut rng)).collect();
        let y: Vec<F> = (0..n).map(|_| random(&mut rng)).collect();
        trial::<F, RAW>(&x, &y, rounds);
        trial::<F, CENTERED>(&x, &y, rounds);
        trial::<F, UPDATE>(&x, &y, rounds);
        trial::<F, PAIR>(&x, &y, rounds);
    }
    let left: Panel<F> = std::array::from_fn(|_| random(&mut rng));
    let right: Panel<F> = std::array::from_fn(|_| random(&mut rng));
    let weights: [F; TILE] = std::array::from_fn(|_| random(&mut rng));
    for (n, nj, nk, diag) in [
        (32, 32, 32, false),
        (32, 32, 32, true),
        (29, 17, 26, false),
        (31, 31, 31, true),
        (4, 16, 16, false),
        (3, 16, 16, false),
    ] {
        let rhs = if diag { &left } else { &right };
        let w = &weights[..n];
        let calls = 12_000_000 / (n * nj * nk);
        for round in 0..=rounds {
            for m in ORDERS[round % 6] {
                let ns = match m {
                    CURRENT => panels::<F, CURRENT>(&left, rhs, w, (nj, nk), diag, calls),
                    SECOND => panels::<F, SECOND>(&left, rhs, w, (nj, nk), diag, calls),
                    _ => panels::<F, EXPLICIT>(&left, rhs, w, (nj, nk), diag, calls),
                };
                if round != 0 {
                    println!(
                        "{},gram,{n},{nj},{nk},{diag},{round},{},{calls},{ns:.6}",
                        std::any::type_name::<F>(),
                        NAMES[m as usize]
                    );
                }
            }
        }
    }
}

pub(super) fn run() {
    let rounds = std::env::var("ROUNDS").map_or(12, |s| s.parse().unwrap());
    assert_eq!(rounds % 6, 0);
    println!("scalar,kernel,rows,cols,right,diagonal,round,variant,calls,ns");
    bench::<f32>(rounds);
    bench::<f64>(rounds);
}
