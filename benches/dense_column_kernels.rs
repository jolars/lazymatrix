//! Compare contiguous column updates and weighted summaries.

#[path = "../tests/common/backend_aliases.rs"]
mod backend_aliases;

use std::{hint::black_box, time::Instant};

use backend_aliases::ndarray;
use lazymatrix::{
    LazyMatrix, RawColumn, RawColumns, WeightedColumnSumsInto, WeightedColumnWorkspace,
};
use ndarray::{Array2, ShapeBuilder};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn measure(operation: &str, rows: usize, cols: usize, passes: usize, mut pass: impl FnMut(f64)) {
    pass(1.0);
    pass(-1.0);
    let start = Instant::now();
    for i in 0..passes {
        pass(if i % 2 == 0 { 1.0 } else { -1.0 });
    }
    let ns = start.elapsed().as_secs_f64() * 1e9 / (passes * cols) as f64;
    println!("{operation},{rows},{cols},{},{ns}", passes * cols);
}

fn main() {
    let mut rng = ChaCha8Rng::seed_from_u64(7219);
    let budget =
        std::env::var("PROBE_ELEMENTS").map_or(12_000_000, |value| value.parse::<usize>().unwrap());
    let (center, scale) = (0.375, -1.75);
    let multiplier = 0.03125;
    let offset = 0.125;
    println!("operation,rows,cols,calls,ns_per_call");
    for (rows, cols) in [
        (16, 64),
        (33, 64),
        (64, 64),
        (129, 64),
        (536, 64),
        (5000, 64),
        (536, 17322),
        (5000, 1000),
    ] {
        let data = Array2::from_shape_fn((rows, cols).f(), |_| rng.random_range(-1.0_f64..1.0));
        let weights: Vec<f64> = (0..rows).map(|_| rng.random_range(-1.0..1.0)).collect();
        let matrix =
            LazyMatrix::from_column_parts(&data, Some(vec![center; cols]), Some(vec![scale; cols]));
        let indices: Vec<_> = (0..cols).rev().collect();
        let selected = matrix.select_columns(&indices);
        let mut workspace = WeightedColumnWorkspace::new();
        let mut sums = vec![0.0; cols];
        let mut squares = vec![0.0; cols];
        let mut destination = vec![0.5; rows];
        let mut expected = Vec::with_capacity(cols);
        let mut passes = (budget / (rows * cols)).max(3);
        passes += passes % 2;
        for j in 0..cols {
            let normalized = data.column(j).mapv(|value| (value - center) / scale);
            let (sum, squares, abs) = normalized.iter().zip(&weights).fold(
                (0.0_f64, 0.0_f64, 0.0_f64),
                |(sum, squares, abs), (&value, &weight)| {
                    let weighted = weight * value;
                    (
                        sum + weighted,
                        squares + weighted * value,
                        abs + weighted.abs(),
                    )
                },
            );
            expected.push((sum, squares, 1e-12 * (1.0 + abs)));
            let column = matrix.column(j);
            assert!((column.weighted_norm_squared(&weights) - squares).abs() <= expected[j].2);
            destination.fill(0.5);
            column.scaled_add_to(multiplier, &mut destination);
            for i in 0..rows {
                assert_eq!(
                    destination[i],
                    0.5 + (multiplier / scale) * (data[(i, j)] - center)
                );
            }
            for offset in [0.0, offset] {
                destination.fill(0.5);
                assert!(data.raw_column(j).affine_add_to_checked(
                    multiplier,
                    offset,
                    &mut destination
                ));
                for i in 0..rows {
                    assert_eq!(destination[i], 0.5 + multiplier * data[(i, j)] + offset);
                }
            }
        }
        matrix
            .weighted_column_sums_into(&weights, &mut sums)
            .unwrap();
        for (sum, &(reference, _, tolerance)) in sums.iter().zip(&expected) {
            assert!((sum - reference).abs() <= tolerance);
        }
        matrix
            .weighted_column_sums_and_squared_norms_with_workspace(
                &weights,
                &mut sums,
                &mut squares,
                &mut workspace,
            )
            .unwrap();
        for ((sum, square), &(reference, norm, tolerance)) in
            sums.iter().zip(&squares).zip(&expected)
        {
            assert!((sum - reference).abs() <= tolerance);
            assert!((square - norm).abs() <= tolerance);
        }
        selected
            .weighted_column_sums_and_squared_norms_with_workspace(
                &weights,
                &mut sums,
                &mut squares,
                &mut workspace,
            )
            .unwrap();
        for ((sum, square), &(reference, norm, tolerance)) in
            sums.iter().zip(&squares).zip(expected.iter().rev())
        {
            assert!((sum - reference).abs() <= tolerance);
            assert!((square - norm).abs() <= tolerance);
        }

        destination.fill(0.5);
        measure("centered_add", rows, cols, passes, |sign| {
            for j in 0..cols {
                black_box(matrix.column(black_box(j)))
                    .scaled_add_to(black_box(sign * multiplier), black_box(&mut destination));
            }
        });
        for (offset, method) in [(0.0, "raw_add"), (offset, "affine_add")] {
            destination.fill(0.5);
            measure(method, rows, cols, passes, |sign| {
                for j in 0..cols {
                    black_box(data.raw_column(black_box(j))).affine_add_to(
                        black_box(sign * multiplier),
                        black_box(sign * offset),
                        black_box(&mut destination),
                    );
                }
            });
            destination.fill(0.5);
            let checked = if offset == 0.0 {
                "raw_checked"
            } else {
                "affine_checked"
            };
            measure(checked, rows, cols, passes, |sign| {
                for j in 0..cols {
                    assert!(
                        black_box(data.raw_column(black_box(j))).affine_add_to_checked(
                            black_box(sign * multiplier),
                            black_box(sign * offset),
                            black_box(&mut destination)
                        )
                    );
                }
            });
        }
        measure("weighted_norm", rows, cols, passes, |_| {
            for j in 0..cols {
                black_box(
                    black_box(matrix.column(black_box(j)))
                        .weighted_norm_squared(black_box(&weights)),
                );
            }
        });
        measure("weighted_sum", rows, cols, passes, |_| {
            black_box(&matrix)
                .weighted_column_sums_into(black_box(&weights), black_box(&mut sums))
                .unwrap();
            black_box(&sums);
        });
        for (center, scale, name) in [
            (None, None, "weighted_sum_raw"),
            (Some(center), None, "weighted_sum_center_only"),
            (None, Some(scale), "weighted_sum_scale_only"),
        ] {
            let op = LazyMatrix::from_column_parts(
                &data,
                center.map(|value| vec![value; cols]),
                scale.map(|value| vec![value; cols]),
            );
            op.weighted_column_sums_into(&weights, &mut sums).unwrap();
            for (j, &sum) in sums.iter().enumerate() {
                let expected: f64 = data
                    .column(j)
                    .iter()
                    .zip(&weights)
                    .map(|(&x, &w)| {
                        let x = center.map_or(x, |c| x - c);
                        let x = scale.map_or(x, |s| x / s);
                        x * w
                    })
                    .sum();
                assert_eq!(sum.to_bits(), expected.to_bits());
            }
            measure(name, rows, cols, passes, |_| {
                black_box(&op)
                    .weighted_column_sums_into(black_box(&weights), black_box(&mut sums))
                    .unwrap();
                black_box(&sums);
            });
        }
        measure("weighted_pair", rows, cols, passes, |_| {
            black_box(&matrix)
                .weighted_column_sums_and_squared_norms_with_workspace(
                    black_box(&weights),
                    &mut sums,
                    &mut squares,
                    &mut workspace,
                )
                .unwrap();
            black_box((&sums, &squares));
        });
        measure("selected_pair", rows, cols, passes, |_| {
            black_box(&selected)
                .weighted_column_sums_and_squared_norms_with_workspace(
                    black_box(&weights),
                    &mut sums,
                    &mut squares,
                    &mut workspace,
                )
                .unwrap();
            black_box((&sums, &squares));
        });
    }
}
