//! Dense fitting and eager conversion, timed as separate phases.

use std::{hint::black_box, time::Duration};

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use lazymatrix::{Centering, ColumnNormalization, LazyMatrix, RowNormalization, Scalar, Scaling};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

#[path = "../tests/common/backend_aliases.rs"]
mod backend_aliases;
use backend_aliases::ndarray::{Array2, ShapeBuilder};

fn benchmark_layout<F: Scalar + Send + Sync + 'static>(
    criterion: &mut Criterion,
    dtype: &str,
    (rows, cols): (usize, usize),
    column_major: bool,
) {
    let layout = if column_major { "column" } else { "row" };
    let shape = (rows, cols).set_f(column_major);
    let mut rng = ChaCha8Rng::seed_from_u64(0x5ca1e);
    let row_major: Vec<_> = (0..rows * cols)
        .map(|_| F::from_f64(100.0 + rng.random_range(-1.0..1.0)).unwrap())
        .collect();
    let data = Array2::from_shape_fn(shape, |(i, j)| row_major[i * cols + j]);
    drop(row_major);
    let mut out = Array2::zeros(shape);
    let mut group = criterion.benchmark_group(format!("dense_norm/{dtype}/{layout}/{rows}x{cols}"));
    group
        .throughput(Throughput::Elements((rows * cols) as u64))
        .warm_up_time(Duration::from_millis(100))
        .measurement_time(Duration::from_millis(250))
        .sample_size(12);

    let column_standard = ColumnNormalization::new(Centering::Mean, Scaling::Sd { df: 0 });
    let row_standard = RowNormalization::new(Centering::Mean, Scaling::Sd { df: 0 });
    let chain = row_standard.then(column_standard);
    for (name, recipe) in [
        (
            "fit_mean",
            ColumnNormalization::new(Centering::Mean, Scaling::None),
        ),
        ("fit_sd", column_standard),
        (
            "raw_l1",
            ColumnNormalization::new(Centering::None, Scaling::L1),
        ),
        (
            "raw_l2",
            ColumnNormalization::new(Centering::None, Scaling::L2),
        ),
        (
            "maxabs",
            ColumnNormalization::new(Centering::Mean, Scaling::MaxAbs),
        ),
        (
            "fit_l1",
            ColumnNormalization::new(Centering::Mean, Scaling::L1),
        ),
        (
            "fit_l2",
            ColumnNormalization::new(Centering::Mean, Scaling::L2),
        ),
        (
            "fit_range",
            ColumnNormalization::new(Centering::Min, Scaling::Range),
        ),
    ] {
        group.bench_function(name, |b| {
            b.iter(|| black_box(LazyMatrix::new(black_box(&data), recipe).unwrap()))
        });
    }
    group.bench_function("fit_rows", |b| {
        b.iter(|| black_box(LazyMatrix::new(black_box(&data), row_standard).unwrap()))
    });
    group.bench_function("fit_row_means", |b| {
        let recipe = RowNormalization::new(Centering::Mean, Scaling::None);
        b.iter(|| black_box(LazyMatrix::new(black_box(&data), recipe).unwrap()))
    });
    group.bench_function("fit_row_sds", |b| {
        let recipe = RowNormalization::new(Centering::None, Scaling::Sd { df: 0 });
        b.iter(|| black_box(LazyMatrix::new(black_box(&data), recipe).unwrap()))
    });
    group.bench_function("fit_chain", |b| {
        b.iter(|| black_box(LazyMatrix::new(black_box(&data), chain).unwrap()))
    });

    macro_rules! eager {
        ($name:literal, $in_place:literal, $recipe:expr) => {{
            let lazy = LazyMatrix::new(&data, $recipe).unwrap();
            group.bench_function($name, |b| {
                b.iter(|| {
                    let eager = lazy.to_eager_into(black_box(&mut out)).unwrap();
                    black_box(eager);
                })
            });
            group.bench_function($in_place, |b| {
                b.iter_batched_ref(
                    || data.clone(),
                    |buffer| {
                        let op = LazyMatrix::from_parts(buffer, lazy.normalization().view());
                        black_box(op.into_eager());
                    },
                    criterion::BatchSize::PerIteration,
                )
            });
        }};
    }
    eager!("eager_columns", "in_place_columns", column_standard);
    eager!("eager_rows", "in_place_rows", row_standard);
    eager!("eager_chain", "in_place_chain", chain);
    let constant = Array2::from_elem(shape, F::from_f64(0.1).unwrap());
    group.bench_function("constant_mean", |b| {
        let recipe = ColumnNormalization::new(Centering::Mean, Scaling::None);
        b.iter(|| black_box(LazyMatrix::new(black_box(&constant), recipe).unwrap()))
    });
    group.finish();
}

fn benchmark(criterion: &mut Criterion) {
    for shape in [(256, 64), (8192, 256)] {
        for column_major in [false, true] {
            benchmark_layout::<f32>(criterion, "f32", shape, column_major);
            benchmark_layout::<f64>(criterion, "f64", shape, column_major);
        }
    }
}

criterion_group!(benches, benchmark);
criterion_main!(benches);
