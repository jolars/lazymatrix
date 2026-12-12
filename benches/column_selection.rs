use criterion::{Criterion, criterion_group, criterion_main};
use lazymatrix::{Centering, ColumnNormalization, LazyMatrix, Scaling, SprsCsc};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use sprs::{CsMatView, TriMat};
use std::hint::black_box;

#[path = "common/allocations.rs"]
mod allocations;

type Design<'a> = LazyMatrix<SprsCsc<CsMatView<'a, f64>>>;

fn forward_by_column(matrix: &Design<'_>, columns: &[usize], x: &[f64], out: &mut [f64]) {
    out.fill(0.0);
    for (&j, &coefficient) in columns.iter().zip(x) {
        matrix.column(j).scaled_add_to(coefficient, out);
    }
}

fn transpose_by_column(matrix: &Design<'_>, columns: &[usize], x: &[f64], out: &mut [f64]) {
    let sum = x.iter().sum();
    for (&j, value) in columns.iter().zip(out) {
        *value = matrix.column(j).dot_with_sum(x, sum);
    }
}

fn benchmark(c: &mut Criterion) {
    const ROWS: usize = 8_192;
    const COLUMNS: usize = 256;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut entries = TriMat::new((ROWS, COLUMNS));
    for j in 0..COLUMNS {
        for i in 0..ROWS {
            if rng.random::<f64>() < 0.025 {
                entries.add_triplet(i, j, rng.random_range(-1.0..3.0));
            }
        }
    }
    let matrix = entries.to_csc::<usize>();
    let y: Vec<f64> = (0..ROWS).map(|_| rng.random_range(-1.0..1.0)).collect();
    for (name, centering, k) in [
        ("centered_4", Centering::Mean, 4),
        ("centered_64", Centering::Mean, 64),
        ("zero_background_64", Centering::None, 64),
    ] {
        let parent = LazyMatrix::new(
            SprsCsc::try_new(matrix.view()).unwrap(),
            ColumnNormalization::new(centering, Scaling::Sd { df: 0 }),
        )
        .unwrap();
        let columns: Vec<_> = (0..k).map(|j| 3 * j).collect();
        let x: Vec<_> = (0..k).map(|j| 0.1 * (j as f64 + 1.0)).collect();
        let mut forward = vec![0.0; ROWS];
        let mut transpose = vec![0.0; k];
        let mut reference = vec![0.0; ROWS];
        forward_by_column(&parent, &columns, &x, &mut reference);
        let view = parent.select_columns(&columns);
        view.matvec_into(&x, &mut forward).unwrap();
        for (&actual, &expected) in forward.iter().zip(&reference) {
            approx::assert_abs_diff_eq!(actual, expected, epsilon = 1e-10);
        }
        reference.resize(k, 0.0);
        transpose_by_column(&parent, &columns, &y, &mut reference);
        view.mat_transpose_vec_into(&y, &mut transpose).unwrap();
        for (&actual, &expected) in transpose.iter().zip(&reference) {
            approx::assert_abs_diff_eq!(actual, expected, epsilon = 1e-10);
        }
        assert_eq!(
            allocations::measure(|| {
                let view = parent.select_columns(&columns);
                view.matvec_into(&x, &mut forward).unwrap();
                view.mat_transpose_vec_into(&y, &mut transpose).unwrap();
            }),
            0
        );
        let mut group = c.benchmark_group(name);
        group.bench_function("forward_by_column", |b| {
            b.iter(|| {
                forward_by_column(
                    black_box(&parent),
                    black_box(&columns),
                    black_box(&x),
                    &mut forward,
                );
                black_box(&forward);
            });
        });
        group.bench_function("forward_selection", |b| {
            b.iter(|| {
                parent
                    .select_columns(black_box(&columns))
                    .matvec_into(black_box(&x), &mut forward)
                    .unwrap();
                black_box(&forward);
            });
        });
        group.bench_function("transpose_by_column", |b| {
            b.iter(|| {
                transpose_by_column(
                    black_box(&parent),
                    black_box(&columns),
                    black_box(&y),
                    &mut transpose,
                );
                black_box(&transpose);
            });
        });
        group.bench_function("transpose_selection", |b| {
            b.iter(|| {
                parent
                    .select_columns(black_box(&columns))
                    .mat_transpose_vec_into(black_box(&y), &mut transpose)
                    .unwrap();
                black_box(&transpose);
            });
        });
        group.finish();
    }
}

criterion_group!(benches, benchmark);
criterion_main!(benches);
