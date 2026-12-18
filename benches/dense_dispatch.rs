//! Compare dense kernel dispatch across scalar types, lengths, and working sets.

#[path = "../tests/common/backend_aliases.rs"]
mod backend_aliases;

use std::{hint::black_box, time::Instant};

use backend_aliases::ndarray;
use lazymatrix::{
    DotProduct, DotSlice, L2Norm, LazyMatrix, RawColumn, RawColumns, Scalar, SumEntries,
    WeightedColumnSumsInto, WeightedColumnWorkspace,
};
use ndarray::{Array2, ArrayView1, ShapeBuilder};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn measure<F: Scalar>(
    operation: &str,
    rows: usize,
    cols: usize,
    passes: usize,
    mut pass: impl FnMut(F),
) {
    pass(F::one());
    pass(-F::one());
    let start = Instant::now();
    for i in 0..passes {
        pass(if i % 2 == 0 { F::one() } else { -F::one() });
    }
    let ns = start.elapsed().as_secs_f64() * 1e9 / (cols * passes) as f64;
    println!(
        "{},{operation},{rows},{cols},{},{ns}",
        std::any::type_name::<F>(),
        cols * passes
    );
}

fn probe<F: Scalar + Send + Sync + 'static>(budget: usize) {
    let mut rng = ChaCha8Rng::seed_from_u64(7219);
    let f = |x| F::from_f64(x).unwrap();
    let (center, scale, multiplier, offset) = (f(0.375), f(-1.75), f(0.03125), f(0.125));
    for (rows, cols) in [
        (16, 64),
        (31, 64),
        (32, 64),
        (33, 64),
        (48, 64),
        (64, 64),
        (65, 64),
        (96, 64),
        (129, 64),
        (256, 64),
        (536, 64),
        (1024, 64),
        (2048, 64),
        (4096, 64),
        (5000, 64),
        (536, 17322),
        (5000, 1000),
        (262144, 1),
    ] {
        let data = Array2::from_shape_fn((rows, cols).f(), |_| f(rng.random_range(-1.0_f64..1.0)));
        let vector: Vec<F> = (0..rows).map(|_| f(rng.random_range(-1.0..1.0))).collect();
        let weights: Vec<F> = (0..rows).map(|_| f(rng.random_range(-1.0..1.0))).collect();
        let view = ArrayView1::from(&vector);
        let sum: F = vector.iter().copied().sum();
        let weighted_sum: F = weights.iter().zip(&vector).map(|(&w, &v)| w * v).sum();
        let raw = LazyMatrix::from_column_parts(&data, None, Some(vec![scale; cols]));
        let centered =
            LazyMatrix::from_column_parts(&data, Some(vec![center; cols]), Some(vec![scale; cols]));
        let mut destination = vec![f(0.5); rows];
        let mut sums = vec![F::zero(); cols];
        let mut squares = vec![F::zero(); cols];
        let mut workspace = WeightedColumnWorkspace::new();
        let passes = (budget / (rows * cols)).max(4).next_multiple_of(2);
        let as_f64 = |x: F| x.to_f64().unwrap();
        let check = |actual: F, expected: f64| {
            let tol = as_f64(F::epsilon()) * 32.0 * (1.0 + rows as f64);
            assert!(
                actual.is_finite() && (as_f64(actual) - expected).abs() <= tol,
                "{rows}x{cols}: {actual:?} != {expected}"
            );
        };
        centered
            .weighted_column_sums_and_squared_norms_with_workspace(
                &weights,
                &mut sums,
                &mut squares,
                &mut workspace,
            )
            .unwrap();
        for j in 0..cols {
            let x = data.column(j);
            let vector_dot = x
                .iter()
                .zip(&vector)
                .map(|(&x, &v)| as_f64(x) * as_f64(v))
                .sum();
            check(DotProduct::dot(&x, &view), vector_dot);
            check(x.dot_slice(&vector), vector_dot);
            check(x.sum_entries(), x.iter().map(|&x| as_f64(x)).sum());
            check(
                L2Norm::norm_l2(&x),
                x.iter().map(|&x| as_f64(x).powi(2)).sum::<f64>().sqrt(),
            );
            let column = centered.column(j);
            let normalized = x
                .iter()
                .map(|&v| (as_f64(v) - as_f64(center)) / as_f64(scale));
            check(column.sum(), normalized.clone().sum());
            check(
                column.norm_squared(),
                normalized.clone().map(|v| v * v).sum(),
            );
            check(
                column.dot_with_sum(&vector, sum),
                normalized
                    .clone()
                    .zip(&vector)
                    .map(|(x, &v)| x * as_f64(v))
                    .sum(),
            );
            check(
                column.weighted_dot_with_sum(&vector, &weights, weighted_sum),
                normalized
                    .clone()
                    .zip(&vector)
                    .zip(&weights)
                    .map(|((x, &v), &w)| x * as_f64(v) * as_f64(w))
                    .sum(),
            );
            let norm = normalized
                .clone()
                .zip(&weights)
                .map(|(x, &w)| x * x * as_f64(w))
                .sum();
            check(column.weighted_norm_squared(&weights), norm);
            check(squares[j], norm);
            check(
                sums[j],
                normalized.zip(&weights).map(|(x, &w)| x * as_f64(w)).sum(),
            );
            let raw_column = raw.column(j);
            check(
                raw_column.dot_with_sum(&vector, sum),
                x.iter()
                    .zip(&vector)
                    .map(|(&x, &v)| as_f64(x) * as_f64(v) / as_f64(scale))
                    .sum(),
            );
            check(
                raw_column.weighted_dot_with_sum(&vector, &weights, weighted_sum),
                x.iter()
                    .zip(&vector)
                    .zip(&weights)
                    .map(|((&x, &v), &w)| as_f64(x) * as_f64(v) * as_f64(w) / as_f64(scale))
                    .sum(),
            );
            destination.fill(f(0.5));
            column.scaled_add_to(multiplier, &mut destination);
            for i in 0..rows {
                assert_eq!(
                    destination[i],
                    f(0.5) + (multiplier / scale) * (data[(i, j)] - center)
                );
            }
            destination.fill(f(0.5));
            assert!(
                data.raw_column(j)
                    .affine_add_to_checked(multiplier, offset, &mut destination)
            );
            for i in 0..rows {
                assert_eq!(destination[i], f(0.5) + multiplier * data[(i, j)] + offset);
            }
        }
        centered
            .weighted_column_sums_into(&weights, &mut sums)
            .unwrap();
        for (j, &actual) in sums.iter().enumerate() {
            check(
                actual,
                data.column(j)
                    .iter()
                    .zip(&weights)
                    .map(|(&x, &w)| ((as_f64(x) - as_f64(center)) / as_f64(scale)) * as_f64(w))
                    .sum(),
            );
        }
        macro_rules! columns {
            ($label:expr, $body:expr) => {
                measure::<F>($label, rows, cols, passes, |sign| {
                    for j in 0..cols {
                        black_box(($body)(black_box(j), sign));
                    }
                })
            };
        }
        columns!("raw_dot", |j, _| black_box(raw.column(j))
            .dot_with_sum(black_box(&vector), black_box(sum)));
        columns!("centered_dot", |j, _| black_box(centered.column(j))
            .dot_with_sum(black_box(&vector), black_box(sum)));
        columns!("raw_weighted_dot", |j, _| black_box(raw.column(j))
            .weighted_dot_with_sum(
                black_box(&vector),
                black_box(&weights),
                black_box(weighted_sum)
            ));
        columns!("centered_weighted_dot", |j, _| black_box(
            centered.column(j)
        )
        .weighted_dot_with_sum(
            black_box(&vector),
            black_box(&weights),
            black_box(weighted_sum)
        ));
        columns!("centered_sum", |j, _| black_box(centered.column(j)).sum());
        columns!("centered_norm", |j, _| black_box(centered.column(j))
            .norm_squared());
        columns!("vector_sum", |j, _| black_box(data.column(j)).sum_entries());
        columns!("vector_dot", |j, _| DotProduct::dot(
            &black_box(data.column(j)),
            black_box(&view)
        ));
        columns!("slice_dot", |j, _| black_box(data.column(j))
            .dot_slice(black_box(&vector)));
        columns!("vector_norm", |j, _| L2Norm::norm_l2(&black_box(
            data.column(j)
        )));
        destination.fill(f(0.5));
        columns!("centered_add", |j, sign| black_box(centered.column(j))
            .scaled_add_to(
                black_box(sign * multiplier),
                black_box(&mut destination)
            ));
        destination.fill(f(0.5));
        columns!("affine_add", |j, sign| black_box(data.raw_column(j))
            .affine_add_to(
                black_box(sign * multiplier),
                black_box(sign * offset),
                black_box(&mut destination)
            ));
        destination.fill(f(0.5));
        columns!("raw_checked", |j, sign| assert!(
            black_box(data.raw_column(j)).affine_add_to_checked(
                black_box(sign * multiplier),
                F::zero(),
                black_box(&mut destination)
            )
        ));
        destination.fill(f(0.5));
        columns!("affine_checked", |j, sign| assert!(
            black_box(data.raw_column(j)).affine_add_to_checked(
                black_box(sign * multiplier),
                black_box(sign * offset),
                black_box(&mut destination)
            )
        ));
        columns!("weighted_norm", |j, _| black_box(centered.column(j))
            .weighted_norm_squared(black_box(&weights)));
        measure::<F>("weighted_sum", rows, cols, passes, |_| {
            black_box(&centered)
                .weighted_column_sums_into(black_box(&weights), black_box(&mut sums))
                .unwrap();
            black_box(&sums);
        });
        measure::<F>("weighted_pair", rows, cols, passes, |_| {
            black_box(&centered)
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

fn main() {
    let budget =
        std::env::var("PROBE_ELEMENTS").map_or(4_000_000, |value| value.parse::<usize>().unwrap());
    println!("scalar,operation,rows,cols,calls,ns_per_call");
    probe::<f32>(budget);
    probe::<f64>(budget);
}
