//! Compare stable centered vector and batched products with native ndarray kernels.

#[path = "../tests/common/backend_aliases.rs"]
mod backend_aliases;

use backend_aliases::ndarray;
use lazymatrix::{
    LazyMatrix, MatMatInto, MatTransposeMatInto, MatTransposeVecScaledInto, MatVecScaledInto,
    Scalar,
};
use ndarray::{Array1, Array2, ArrayView2, LinalgScalar, ShapeBuilder, linalg, s};
use std::{hint::black_box, time::Instant};

fn measure<F: Scalar>(
    name: &str,
    (rows, cols): (usize, usize),
    calls: usize,
    mut run: impl FnMut(),
) {
    run();
    let start = Instant::now();
    for _ in 0..calls {
        run();
    }
    let ns = start.elapsed().as_secs_f64() * 1e9 / calls as f64;
    println!(
        "{},{name},{rows},{cols},{calls},{ns}",
        std::any::type_name::<F>()
    );
}

fn verify<F: Scalar>(actual: impl Iterator<Item = F>, expected: &[F], depth: usize) {
    let epsilon = F::epsilon().to_f64().unwrap() * 64.0 * (depth as f64 + 1.0);
    for (a, &e) in actual.zip(expected) {
        let a = a.to_f64().unwrap();
        let e = e.to_f64().unwrap();
        assert!(
            a.is_finite() && (a - e).abs() <= epsilon * (1.0 + e.abs()),
            "{a} != {e}"
        );
    }
}

fn probe_products<F: Scalar + LinalgScalar + Send + Sync + 'static>(
    data: ArrayView2<'_, F>,
    normalized: ArrayView2<'_, F>,
    centers: &[F],
    scales: Option<&[F]>,
    name: &str,
    budget: usize,
) {
    let (rows, cols) = data.dim();
    let lazy =
        LazyMatrix::from_column_parts(&data, Some(centers.to_vec()), scales.map(<[_]>::to_vec));
    let f = |x| F::from_f64(x).unwrap();
    let (alpha, beta) = (f(0.75), f(-0.25));
    for transpose in [false, true] {
        let (direction, a) = if transpose {
            ("transpose", normalized.t())
        } else {
            ("forward", normalized.view())
        };
        let (output, depth) = a.dim();
        let name = format!("{name}/{direction}");
        let x = Array1::from_shape_fn(depth, |j| f((j % 11) as f64 / 7.0 - 0.4));
        let mut y = Array1::from_elem(output, f(0.3));
        let expected: Vec<F> = (0..output)
            .map(|i| alpha * (0..depth).map(|j| a[(i, j)] * x[j]).sum::<F>() + beta * f(0.3))
            .collect();
        let calls = (budget / (rows * cols)).max(2);
        let operator = |y: &mut Array1<F>| {
            if transpose {
                lazy.mat_transpose_vec_scaled_into(alpha, black_box(&x), beta, y)
                    .unwrap();
            } else {
                lazy.matvec_scaled_into(alpha, black_box(&x), beta, y)
                    .unwrap();
            }
        };
        operator(&mut y);
        verify(y.iter().copied(), &expected, depth);
        measure::<F>(&format!("{name}/vector/lazy"), (rows, cols), calls, || {
            operator(black_box(&mut y))
        });
        y.fill(f(0.3));
        linalg::general_mat_vec_mul(alpha, &a, &x, beta, &mut y);
        verify(y.iter().copied(), &expected, depth);
        measure::<F>(
            &format!("{name}/vector/native"),
            (rows, cols),
            calls,
            || {
                linalg::general_mat_vec_mul(
                    alpha,
                    black_box(&a),
                    black_box(&x),
                    beta,
                    black_box(&mut y),
                );
            },
        );

        for (width, column_rhs) in [(1, false), (4, false), (16, false), (16, true), (17, false)] {
            let rhs = Array2::from_shape_fn((depth, width).set_f(column_rhs), |(j, k)| {
                f(((j * 3 + k * 7) % 17) as f64 / 9.0 - 0.5)
            });
            let name = format!(
                "{name}/batch{width}/{}",
                if column_rhs { "column" } else { "row" }
            );
            let mut out = Array2::from_elem((output, width), F::nan());
            let expected: Vec<F> = (0..output)
                .flat_map(|i| {
                    let rhs = &rhs;
                    let a = &a;
                    (0..width).map(move |k| (0..depth).map(|j| a[(i, j)] * rhs[(j, k)]).sum())
                })
                .collect();
            let calls = (budget / (rows * cols * width)).max(2);
            let operator = |out: &mut Array2<F>| {
                if transpose {
                    lazy.mat_transpose_mat_into(black_box(&rhs), out).unwrap();
                } else {
                    lazy.matmat_into(black_box(&rhs), out).unwrap();
                }
            };
            operator(&mut out);
            verify(out.iter().copied(), &expected, depth);
            measure::<F>(&format!("{name}/lazy"), (rows, cols), calls, || {
                operator(black_box(&mut out))
            });
            out.fill(F::nan());
            linalg::general_mat_mul(F::one(), &a, &rhs, F::zero(), &mut out);
            verify(out.iter().copied(), &expected, depth);
            measure::<F>(&format!("{name}/native"), (rows, cols), calls, || {
                linalg::general_mat_mul(
                    F::one(),
                    black_box(&a),
                    black_box(&rhs),
                    F::zero(),
                    black_box(&mut out),
                );
            });
        }
    }
}

fn probe<F: Scalar + LinalgScalar + Send + Sync + 'static>(budget: usize) {
    let f = |x| F::from_f64(x).unwrap();
    for (rows, cols) in [(129, 33), (536, 128), (2048, 257), (129, 1024)] {
        let centers: Vec<F> = (0..cols).map(|j| f(1e6 + (j % 11) as f64)).collect();
        let scales: Vec<F> = (0..cols).map(|j| f([1.3, -2.7, 0.75][j % 3])).collect();
        for (layout, column_major, step) in [
            ("row", false, 1),
            ("column", true, 1),
            ("strided", false, 2),
        ] {
            let shape = (rows * step, cols * step).set_f(column_major);
            let raw = Array2::from_shape_fn(shape, |(i, j)| {
                centers[j / step] + f(((i * 7 + j * 3) % 97) as f64 / 16.0 - 3.0)
            });
            let data = raw.slice(s![..;step, ..;step]);
            for (normalization, scales) in [("centered", None), ("scaled", Some(scales.as_slice()))]
            {
                let materialized = Array2::from_shape_fn(shape, |(i, j)| {
                    let value = raw[(i, j)] - centers[j / step];
                    scales.map_or(value, |s| value / s[j / step])
                });
                let normalized = materialized.slice(s![..;step, ..;step]);
                probe_products(
                    data,
                    normalized,
                    &centers,
                    scales,
                    &format!("{layout}/{normalization}"),
                    budget,
                );
            }
        }
    }
}

fn main() {
    let budget =
        std::env::var("PROBE_ELEMENTS").map_or(2_000_000, |value| value.parse::<usize>().unwrap());
    println!("scalar,operation,rows,cols,calls,ns_per_call");
    probe::<f32>(budget);
    probe::<f64>(budget);
}
