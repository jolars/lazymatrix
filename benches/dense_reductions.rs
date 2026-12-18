//! Measure contiguous and reversed column and vector reductions.

#[path = "../tests/common/backend_aliases.rs"]
mod backend_aliases;

use std::{hint::black_box, time::Instant};

use backend_aliases::ndarray;
use lazymatrix::{
    DotProduct, DotSlice, L2Norm, LazyMatrix, RawColumn, RawColumns, SumEntries, VectorView,
};
use ndarray::{Array2, ShapeBuilder, s};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn measure(
    layout: &str,
    operation: &str,
    rows: usize,
    cols: usize,
    passes: usize,
    mut pass: impl FnMut(),
) {
    pass();
    let start = Instant::now();
    for _ in 0..passes {
        pass();
    }
    let ns = start.elapsed().as_secs_f64() * 1e9 / (cols * passes) as f64;
    println!("{layout},{operation},{rows},{cols},{},{ns}", cols * passes);
}

fn vector<V>(layout: &str, x: &V, y: &V, coefficients: &[f64], budget: usize)
where
    V: VectorView<f64> + DotProduct<f64> + DotSlice<f64> + SumEntries<f64> + L2Norm<f64>,
{
    let len = x.len();
    let sum: f64 = (0..len).map(|i| x.get(i)).sum();
    let dot: f64 = (0..len).map(|i| x.get(i) * y.get(i)).sum();
    let norm = (0..len).map(|i| x.get(i).powi(2)).sum::<f64>().sqrt();
    let weight_dot: f64 = (0..len).map(|i| x.get(i) * coefficients[i]).sum();
    let tol = 1e-12 * (1.0 + len as f64);
    for (actual, expected) in [
        (x.sum(), sum),
        (x.sum_entries(), sum),
        (x.dot(y), dot),
        (x.dot_slice(coefficients), weight_dot),
        (x.norm_l2(), norm),
    ] {
        assert!((actual - expected).abs() <= tol);
    }
    let passes = (budget / len.max(1)).clamp(4, 500_000);
    measure(layout, "vector_sum", len, 1, passes, || {
        black_box(black_box(x).sum());
    });
    measure(layout, "sum_entries", len, 1, passes, || {
        black_box(black_box(x).sum_entries());
    });
    measure(layout, "dot", len, 1, passes, || {
        black_box(black_box(x).dot(black_box(y)));
    });
    measure(layout, "dot_slice", len, 1, passes, || {
        black_box(black_box(x).dot_slice(black_box(coefficients)));
    });
    measure(layout, "norm", len, 1, passes, || {
        black_box(black_box(x).norm_l2());
    });
}

fn main() {
    let mut rng = ChaCha8Rng::seed_from_u64(7219);
    let budget =
        std::env::var("PROBE_ELEMENTS").map_or(8_000_000, |value| value.parse::<usize>().unwrap());
    println!("layout,operation,rows,cols,calls,ns_per_call");
    for rows in [
        16, 33, 64, 129, 536, 2048, 4096, 5000, 8192, 16384, 65536, 262144,
    ] {
        let values: Vec<f64> = (0..rows).map(|_| rng.random_range(-1.0..1.0)).collect();
        let other: Vec<f64> = (0..rows).map(|_| rng.random_range(-1.0..1.0)).collect();
        vector("vec", &values, &other, &other, budget);
        let x = ndarray::ArrayView1::from(&values);
        let y = ndarray::ArrayView1::from(&other);
        vector("ndarray", &x, &y, &other, budget);
        let xr = x.slice(s![..;-1]);
        let yr = y.slice(s![..;-1]);
        vector("ndarray_reversed", &xr, &yr, &other, budget);
    }
    for (rows, cols) in [
        (16, 64),
        (64, 64),
        (129, 64),
        (536, 64),
        (5000, 64),
        (536, 17322),
        (5000, 1000),
    ] {
        let data = Array2::from_shape_fn((rows, cols).f(), |_| rng.random_range(-1.0_f64..1.0));
        let (center, scale) = (0.375, -1.75);
        let passes = (budget / (rows * cols)).max(4);
        for (layout, data) in [
            ("column", data.view()),
            ("column_reversed", data.slice(s![..;-1, ..])),
        ] {
            let matrix = LazyMatrix::from_column_parts(
                data,
                Some(vec![center; cols]),
                Some(vec![scale; cols]),
            );
            for j in 0..cols {
                let raw = data.column(j);
                let column = matrix.column(j);
                let sum: f64 = raw.iter().sum();
                let centered: f64 = raw.iter().map(|&x| x - center).sum::<f64>() / scale;
                let norm: f64 =
                    raw.iter().map(|&x| (x - center).powi(2)).sum::<f64>() / (scale * scale);
                for (actual, expected) in [
                    (data.raw_column(j).raw_sum(), sum),
                    (column.sum(), centered),
                    (column.norm_squared(), norm),
                ] {
                    assert!((actual - expected).abs() <= 1e-12 * (1.0 + rows as f64));
                }
            }
            measure(layout, "raw_sum", rows, cols, passes, || {
                for j in 0..cols {
                    black_box(black_box(data.raw_column(black_box(j))).raw_sum());
                }
            });
            measure(layout, "centered_sum", rows, cols, passes, || {
                for j in 0..cols {
                    black_box(black_box(matrix.column(black_box(j))).sum());
                }
            });
            measure(layout, "centered_norm", rows, cols, passes, || {
                for j in 0..cols {
                    black_box(black_box(matrix.column(black_box(j))).norm_squared());
                }
            });
        }
    }
}
