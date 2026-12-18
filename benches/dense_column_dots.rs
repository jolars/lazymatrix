//! Compare contiguous column dots across column lengths and working sets.

#[path = "../tests/common/backend_aliases.rs"]
mod backend_aliases;

use std::{hint::black_box, time::Instant};

use backend_aliases::ndarray;
use lazymatrix::{LazyMatrix, RawColumns};
use ndarray::{Array2, ShapeBuilder};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

#[inline(never)]
fn measure<M: RawColumns<f64>, const WEIGHTED: bool>(
    matrix: &LazyMatrix<M>,
    vector: &[f64],
    weights: &[f64],
    sum: f64,
    weighted_sum: f64,
    cols: usize,
    passes: usize,
) -> f64 {
    let start = Instant::now();
    for _ in 0..passes {
        for j in 0..cols {
            let column = black_box(matrix.column(black_box(j)));
            let value = if WEIGHTED {
                column.weighted_dot_with_sum(
                    black_box(vector),
                    black_box(weights),
                    black_box(weighted_sum),
                )
            } else {
                column.dot_with_sum(black_box(vector), black_box(sum))
            };
            black_box(value);
        }
    }
    start.elapsed().as_secs_f64() * 1e9 / (passes * cols) as f64
}

fn main() {
    let shapes = [
        (16, 64),
        (31, 64),
        (32, 64),
        (33, 64),
        (64, 64),
        (129, 64),
        (536, 64),
        (5000, 64),
        (536, 17322),
        (5000, 1000),
    ];
    let mut rng = ChaCha8Rng::seed_from_u64(8421);
    let elements_per_case =
        std::env::var("PROBE_ELEMENTS").map_or(24_000_000, |value| value.parse::<usize>().unwrap());
    println!("operation,rows,cols,calls,ns_per_call");
    for (rows, cols) in shapes {
        let data = Array2::from_shape_fn((rows, cols).f(), |_| rng.random_range(-1.0_f64..1.0));
        let vector: Vec<f64> = (0..rows).map(|_| rng.random_range(-1.0..1.0)).collect();
        let weights: Vec<f64> = (0..rows).map(|_| rng.random_range(-1.0..1.0)).collect();
        let sum: f64 = vector.iter().sum();
        let weighted_sum: f64 = vector.iter().zip(&weights).map(|(&v, &w)| v * w).sum();
        let passes = (elements_per_case / (rows * cols)).max(3);
        for (center, label) in [(0.0, "raw"), (0.375, "centered")] {
            let scale = -1.75;
            let matrix = LazyMatrix::from_column_parts(
                &data,
                Some(vec![center; cols]),
                Some(vec![scale; cols]),
            );
            // Verify every column against its explicitly normalized entries.
            for j in 0..cols {
                let column = matrix.column(j);
                for weighted in [false, true] {
                    let actual = if weighted {
                        column.weighted_dot_with_sum(
                            vector.as_slice(),
                            weights.as_slice(),
                            weighted_sum,
                        )
                    } else {
                        column.dot_with_sum(vector.as_slice(), sum)
                    };
                    let (expected, absolute) = (0..rows)
                        .map(|i| {
                            let x = (data[(i, j)] - center) / scale;
                            if weighted {
                                x * weights[i] * vector[i]
                            } else {
                                x * vector[i]
                            }
                        })
                        .fold((0.0_f64, 0.0_f64), |(sum, abs), term| {
                            (sum + term, abs + term.abs())
                        });
                    assert!(
                        actual.is_finite() && (actual - expected).abs() <= 1e-12 * (1.0 + absolute),
                        "{label} weighted={weighted} rows={rows} col={j}: {actual} != {expected}"
                    );
                }
            }
            black_box(measure::<_, false>(
                &matrix,
                &vector,
                &weights,
                sum,
                weighted_sum,
                cols,
                1,
            ));
            black_box(measure::<_, true>(
                &matrix,
                &vector,
                &weights,
                sum,
                weighted_sum,
                cols,
                1,
            ));
            let ordinary =
                measure::<_, false>(&matrix, &vector, &weights, sum, weighted_sum, cols, passes);
            let weighted =
                measure::<_, true>(&matrix, &vector, &weights, sum, weighted_sum, cols, passes);
            println!("{label}_dot,{rows},{cols},{},{ordinary}", passes * cols);
            println!(
                "{label}_weighted_dot,{rows},{cols},{},{weighted}",
                passes * cols
            );
        }
    }
}
