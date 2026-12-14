use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use lazymatrix::{
    LazyMatrix, MatTransposeVecScaledInto, MatVecScaledInto, VectorOwned, VectorViewMut,
};

#[path = "../tests/common/backend_aliases.rs"]
mod backend_aliases;
use backend_aliases::{faer, nalgebra, ndarray};
use ndarray::{Array1, Array2, ArrayView1, ArrayViewMut1, ShapeBuilder};

const ROWS: usize = 8192;
const COLS: usize = 256;

fn entry(i: usize, j: usize) -> f64 {
    ((7 * i + 13 * j) % 103) as f64 / 51.0 - 1.0
}

fn measure<M, V>(
    c: &mut Criterion,
    backend: &str,
    matrix: &M,
    vector: impl Fn(&[f64]) -> V,
    copy_buffers: bool,
) where
    M: MatVecScaledInto<V, V, f64> + MatTransposeVecScaledInto<V, V, f64>,
    V: VectorOwned<f64, Owned = V> + VectorViewMut<f64>,
{
    for (mode, scales) in [
        ("raw", None),
        (
            "scale_only",
            Some((0..COLS).map(|j| [0.75, -1.3, 2.7][j % 3]).collect()),
        ),
    ] {
        let matrix = LazyMatrix::from_column_parts(matrix, None, scales);
        for (direction, input_len, output_len) in
            [("forward", COLS, ROWS), ("transpose", ROWS, COLS)]
        {
            let input: Vec<_> = (0..input_len)
                .map(|i| (i % 23) as f64 / 11.0 - 1.0)
                .collect();
            let mut x = vector(&input);
            let mut y = V::owned_from_fn(output_len, |_| 0.0);
            let mut scratch = V::owned_from_fn(COLS, |_| 0.0);
            let mut output = vec![0.0; output_len];
            let product = |x: &V, y: &mut V, scratch: &mut V| {
                if direction == "forward" {
                    matrix
                        .matvec_scaled_with_workspace(1.0, x, 0.0, y, scratch)
                        .unwrap();
                } else {
                    matrix
                        .mat_transpose_vec_scaled_with_workspace(1.0, x, 0.0, y, scratch)
                        .unwrap();
                }
            };
            product(&x, &mut y, &mut scratch);
            check(
                &input,
                |i| y.get(i),
                direction,
                matrix.normalization().scales(),
            );
            let mut group = c.benchmark_group(format!("uncentered/{backend}/{mode}/{direction}"));
            group.throughput(Throughput::Elements((ROWS * COLS) as u64));
            group.bench_function("owned", |b| {
                b.iter(|| product(black_box(&x), black_box(&mut y), &mut scratch));
            });
            if copy_buffers {
                group.bench_function("copied", |b| {
                    b.iter(|| {
                        for (i, &value) in black_box(&input).iter().enumerate() {
                            x.set(i, value);
                        }
                        product(&x, &mut y, &mut scratch);
                        for (i, value) in output.iter_mut().enumerate() {
                            *value = y.get(i);
                        }
                        black_box(&output);
                    });
                });
            }
        }
    }
}

fn borrowed(c: &mut Criterion, layout: &str, data: &Array2<f64>) {
    for (mode, scales) in [
        ("raw", None),
        (
            "scale_only",
            Some((0..COLS).map(|j| [0.75, -1.3, 2.7][j % 3]).collect()),
        ),
    ] {
        let matrix = LazyMatrix::from_column_parts(data, None, scales);
        for (direction, input_len, output_len) in
            [("forward", COLS, ROWS), ("transpose", ROWS, COLS)]
        {
            let input: Vec<_> = (0..input_len)
                .map(|i| (i % 23) as f64 / 11.0 - 1.0)
                .collect();
            let mut output = vec![0.0; output_len];
            let mut scratch = Array1::zeros(COLS);
            let mut product = |input: &[f64], output: &mut [f64]| {
                let x = ArrayView1::from(input);
                let mut y = ArrayViewMut1::from(output);
                if direction == "forward" {
                    matrix
                        .matvec_scaled_with_workspace(1.0, &x, 0.0, &mut y, &mut scratch)
                        .unwrap();
                } else {
                    matrix
                        .mat_transpose_vec_scaled_with_workspace(1.0, &x, 0.0, &mut y, &mut scratch)
                        .unwrap();
                }
            };
            product(&input, &mut output);
            check(
                &input,
                |i| output[i],
                direction,
                matrix.normalization().scales(),
            );
            let mut group =
                c.benchmark_group(format!("uncentered/ndarray_{layout}/{mode}/{direction}"));
            group.throughput(Throughput::Elements((ROWS * COLS) as u64));
            group.bench_function("borrowed", |b| {
                b.iter(|| product(black_box(&input), black_box(&mut output)));
            });
        }
    }
}

fn check(input: &[f64], get: impl Fn(usize) -> f64, direction: &str, scales: Option<&[f64]>) {
    let scale = |j| scales.map_or(1.0, |s| s[j]);
    if direction == "forward" {
        for i in 0..ROWS {
            let expected: f64 = (0..COLS).map(|j| entry(i, j) * (input[j] / scale(j))).sum();
            approx::assert_abs_diff_eq!(get(i), expected, epsilon = 1e-10);
        }
    } else {
        for j in 0..COLS {
            let expected = (0..ROWS).map(|i| entry(i, j) * input[i]).sum::<f64>() / scale(j);
            approx::assert_abs_diff_eq!(get(j), expected, epsilon = 1e-10);
        }
    }
}

fn bench(c: &mut Criterion) {
    let col = Array2::from_shape_fn((ROWS, COLS).f(), |(i, j)| entry(i, j));
    let row = Array2::from_shape_fn((ROWS, COLS), |(i, j)| entry(i, j));
    for (layout, data) in [("column", col), ("row", row)] {
        measure(
            c,
            &format!("ndarray_{layout}"),
            &data,
            |x| Array1::from_vec(x.to_vec()),
            true,
        );
        borrowed(c, layout, &data);
    }
    let faer = faer::Mat::from_fn(ROWS, COLS, entry);
    measure(
        c,
        "faer_column",
        &faer,
        |x| faer::Col::from_fn(x.len(), |i| x[i]),
        false,
    );
    let nalgebra = nalgebra::DMatrix::from_fn(ROWS, COLS, entry);
    measure(
        c,
        "nalgebra_column",
        &nalgebra,
        nalgebra::DVector::from_column_slice,
        false,
    );
}

criterion_group!(benches, bench);
criterion_main!(benches);
