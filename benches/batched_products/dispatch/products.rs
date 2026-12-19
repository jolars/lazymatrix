//! Run as a temporary example with ndarray_v0_17 and parallel.
use lazymatrix::{Execution, LazyMatrix, MatMatInto, MatTransposeMatInto, Simd, WeightedGramInto};
use ndarray::{Array2, ShapeBuilder};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

fn measure<F: Copy + PartialEq + std::fmt::Debug>(
    case: &str,
    shape: (usize, usize),
    parallel: bool,
    mut run: impl FnMut(&Execution, &mut Array2<F>),
    mut out: Array2<F>,
) {
    let exec = if parallel {
        Execution::default()
    } else {
        Execution::serial()
    };
    run(&exec.clone().with_simd(Simd::Portable), &mut out);
    let reference = out.clone();
    run(&exec, &mut out);
    assert_eq!(out, reference);
    let start = Instant::now();
    let mut count = 0;
    while count < 3 || start.elapsed() < Duration::from_millis(12) {
        run(black_box(&exec), black_box(&mut out));
        black_box(&out);
        count += 1;
    }
    let ns = start.elapsed().as_nanos() / count;
    println!(
        "{},{case},{},{},{},{ns}",
        std::any::type_name::<F>(),
        shape.0,
        shape.1,
        if parallel { 4 } else { 1 }
    );
}

macro_rules! cases {
    ($t:ty) => {{
        for (n, p, k) in [
            (31, 17, 4),
            (64, 32, 8),
            (128, 64, 16),
            (129, 67, 19),
            (512, 128, 32),
            (2048, 65, 17),
        ] {
            let data =
                Array2::from_shape_fn((n, p).f(), |(i, j)| ((i * 37 + j * 17) % 137) as $t / 53.0);
            let a = LazyMatrix::from_column_parts(
                &data,
                Some(vec![0.37 as $t; p]),
                Some(vec![1.13 as $t; p]),
            );
            let rhs = |rows| {
                Array2::from_shape_fn((rows, k), |(i, j)| ((i * 13 + j * 3) % 79) as $t / 37.0)
            };
            let b = rhs(p);
            let c = rhs(n);
            let weights: Vec<$t> = (0..n).map(|i| (i % 31) as $t / 13.0 - 0.8).collect();
            let columns: Vec<_> = (0..p).rev().collect();
            let sel = a.select_columns(&columns);
            for parallel in [false, true] {
                if parallel && n * p * k < 1_000_000 {
                    continue;
                }
                measure(
                    &format!("forward{k}"),
                    (n, p),
                    parallel,
                    |e, y| a.matmat_with_execution(&b, y, e).unwrap(),
                    Array2::zeros((n, k)),
                );
                measure(
                    &format!("transpose{k}"),
                    (n, p),
                    parallel,
                    |e, y| a.mat_transpose_mat_with_execution(&c, y, e).unwrap(),
                    Array2::zeros((p, k)),
                );
                measure(
                    "gram",
                    (n, p),
                    parallel,
                    |e, y| sel.weighted_gram_with_execution(&weights, y, e).unwrap(),
                    Array2::zeros((p, p)),
                );
            }
        }
    }};
}
fn main() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            cases!(f32);
            cases!(f64);
        });
}
