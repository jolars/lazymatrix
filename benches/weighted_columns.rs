use criterion::{Criterion, criterion_group, criterion_main};
use lazymatrix::{LazyMatrix, SparseColumns, SprsCsc, WeightedColumnWorkspace};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use sprs::{CsMatView, TriMat};
use std::hint::black_box;

fn separate(
    matrix: &LazyMatrix<SprsCsc<CsMatView<'_, f64>>>,
    weights: &[f64],
    weight_sum: f64,
    sums: &mut [f64],
    squares: &mut [f64],
) {
    for (j, (sum, squares)) in sums.iter_mut().zip(squares).enumerate() {
        let column = matrix.column(j);
        *sum = column.dot_with_sum(weights, weight_sum);
        *squares = column.weighted_norm_squared(weights);
    }
}

fn direct_gaps(
    matrix: &LazyMatrix<SprsCsc<CsMatView<'_, f64>>>,
    weights: &[f64],
    sums: &mut [f64],
    squares: &mut [f64],
) {
    for (j, (sum, squares)) in sums.iter_mut().zip(squares).enumerate() {
        let (rows, values) = matrix.data().sparse_column(j);
        let center = matrix.normalization().centers().map_or(0.0, |c| c[j]);
        let scale = matrix.normalization().scales().unwrap()[j];
        let background = (0.0 - center) / scale;
        *sum = 0.0;
        *squares = 0.0;
        let mut add = |value, weight| {
            let weighted = weight * value;
            *sum += weighted;
            *squares += weighted * value;
        };
        let mut next = 0;
        for (&row, &value) in rows.iter().zip(values) {
            for &weight in &weights[next..row] {
                add(background, weight);
            }
            add((value - center) / scale, weights[row]);
            next = row + 1;
        }
        for &weight in &weights[next..] {
            add(background, weight);
        }
    }
}

fn benchmark(c: &mut Criterion) {
    const ROWS: usize = 8_192;
    const COLUMNS: usize = 128;
    let mut rng = ChaCha8Rng::seed_from_u64(2026);
    let weights: Vec<f64> = (0..ROWS).map(|_| rng.random_range(0.01..0.25)).collect();
    let weight_sum = weights.iter().sum();
    for density in [0.01, 0.08, 0.20] {
        let mut entries = TriMat::new((ROWS, COLUMNS));
        for j in 0..COLUMNS {
            for i in 0..ROWS {
                if rng.random::<f64>() < density {
                    entries.add_triplet(i, j, rng.random_range(-1.0..3.0));
                }
            }
        }
        let matrix = entries.to_csc::<usize>();
        for centered in [false, true] {
            let label = if centered {
                "centered"
            } else {
                "zero_background"
            };
            let name = format!("{:.0}pct/{label}", density * 100.0);
            let op = LazyMatrix::from_column_parts(
                SprsCsc::try_new(matrix.view()).unwrap(),
                centered.then(|| vec![density; COLUMNS]),
                Some(vec![1.5; COLUMNS]),
            );
            let mut workspace = WeightedColumnWorkspace::new();
            let mut sums = vec![0.0; COLUMNS];
            let mut squares = vec![0.0; COLUMNS];
            let mut reference_sums = vec![0.0; COLUMNS];
            let mut reference_squares = vec![0.0; COLUMNS];
            direct_gaps(&op, &weights, &mut reference_sums, &mut reference_squares);
            let check = |sums: &[f64], squares: &[f64]| {
                for j in 0..COLUMNS {
                    approx::assert_abs_diff_eq!(sums[j], reference_sums[j], epsilon = 1e-10);
                    approx::assert_abs_diff_eq!(squares[j], reference_squares[j], epsilon = 1e-10);
                }
            };
            separate(&op, &weights, weight_sum, &mut sums, &mut squares);
            check(&sums, &squares);
            op.weighted_column_sums_and_squared_norms_with_workspace(
                &weights,
                &mut sums,
                &mut squares,
                &mut workspace,
            )
            .unwrap();
            check(&sums, &squares);
            let mut group = c.benchmark_group(name);
            group.bench_function("separate", |b| {
                b.iter(|| {
                    separate(
                        black_box(&op),
                        black_box(&weights),
                        weight_sum,
                        &mut sums,
                        &mut squares,
                    );
                    black_box((&sums, &squares));
                });
            });
            if centered {
                group.bench_function("direct_gaps", |b| {
                    b.iter(|| {
                        direct_gaps(black_box(&op), black_box(&weights), &mut sums, &mut squares);
                        black_box((&sums, &squares));
                    });
                });
            }
            group.bench_function("fused", |b| {
                b.iter(|| {
                    black_box(&op)
                        .weighted_column_sums_and_squared_norms_with_workspace(
                            black_box(&weights),
                            &mut sums,
                            &mut squares,
                            &mut workspace,
                        )
                        .unwrap();
                    black_box((&sums, &squares));
                });
            });
            group.finish();
        }
    }
}

criterion_group!(benches, benchmark);
criterion_main!(benches);
