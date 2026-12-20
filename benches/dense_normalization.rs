//! Dense fitting and eager conversion, timed as separate phases.

use std::{hint::black_box, time::Duration};

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use lazymatrix::{Centering, ColumnNormalization, LazyMatrix, RowNormalization, Scalar, Scaling};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

#[path = "../tests/common/backend_aliases.rs"]
mod backend_aliases;
use backend_aliases::ndarray::{Array2, ShapeBuilder};

fn benchmark_matrix<F, M>(
    criterion: &mut Criterion,
    name: &str,
    (rows, cols): (usize, usize),
    data: M,
    mut out: M,
    constant: impl FnOnce() -> M,
) where
    F: Scalar + Send + Sync + 'static,
    M: Clone
        + lazymatrix::MatrixRead<F>
        + lazymatrix::MatrixTraversal<F>
        + lazymatrix::RowStats<F>
        + lazymatrix::ColumnStats<F>
        + lazymatrix::MaterializeDense<F>
        + lazymatrix::DenseNormalize<F>,
    M::Error: std::fmt::Debug,
{
    let dtype = std::any::type_name::<F>();
    let mut group = criterion.benchmark_group(format!("dense_norm/{dtype}/{name}/{rows}x{cols}"));
    let sweep = std::env::var_os("LAZYMATRIX_LANE_SWEEP").is_some()
        || std::env::var_os("LAZYMATRIX_SHAPE_SWEEP").is_some();
    group
        .throughput(Throughput::Elements((rows * cols) as u64))
        .warm_up_time(Duration::from_millis(if sweep { 5 } else { 100 }))
        .measurement_time(Duration::from_millis(if sweep { 15 } else { 250 }))
        .sample_size(12);
    if sweep {
        group.nresamples(2_000);
    }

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
    if std::env::var_os("LAZYMATRIX_LANE_SWEEP").is_some() {
        eager!(
            "eager_center",
            "in_place_center",
            RowNormalization::new(Centering::Mean, Scaling::None)
        );
        eager!(
            "eager_scale",
            "in_place_scale",
            RowNormalization::new(Centering::None, Scaling::Sd { df: 0 })
        );
    } else {
        eager!("eager_columns", "in_place_columns", column_standard);
    }
    eager!("eager_rows", "in_place_rows", row_standard);
    eager!("eager_chain", "in_place_chain", chain);
    let constant = constant();
    group.bench_function("constant_mean", |b| {
        let recipe = ColumnNormalization::new(Centering::Mean, Scaling::None);
        b.iter(|| black_box(LazyMatrix::new(black_box(&constant), recipe).unwrap()))
    });
    group.finish();
}

fn benchmark(criterion: &mut Criterion) {
    let lane_sweep = std::env::var_os("LAZYMATRIX_LANE_SWEEP").is_some();
    let shapes: &[(usize, usize)] = if lane_sweep {
        &[
            (256, 32),
            (256, 33),
            (256, 34),
            (256, 35),
            (256, 36),
            (256, 37),
            (256, 38),
            (256, 39),
            (256, 44),
            (256, 45),
            (256, 46),
            (256, 47),
            (256, 48),
            (256, 60),
            (256, 61),
            (256, 62),
            (256, 63),
            (256, 64),
            (256, 65),
            (256, 66),
            (256, 67),
            (256, 68),
            (256, 127),
            (256, 128),
            (256, 255),
            (256, 256),
            (256, 257),
            (256, 258),
            (256, 259),
            (256, 260),
            (256, 511),
            (256, 512),
            (256, 1023),
            (256, 1024),
            (256, 4096),
        ]
    } else if std::env::var_os("LAZYMATRIX_SHAPE_SWEEP").is_some() {
        &[
            (8, 8),
            (31, 33),
            (64, 64),
            (256, 64),
            (64, 256),
            (4096, 3),
            (4096, 8),
            (4096, 17),
            (4096, 64),
            (3, 4096),
            (8, 4096),
            (17, 4096),
            (64, 4096),
            (511, 513),
            (512, 512),
            (8192, 256),
            (256, 8192),
        ]
    } else {
        &[(256, 64), (8192, 256)]
    };
    for &(rows, cols) in shapes {
        macro_rules! compare {
            ($ty:ty) => {{
                let mut rng = ChaCha8Rng::seed_from_u64(0x5ca1e);
                let values: Vec<_> = (0..rows * cols)
                    .map(|_| (100.0 + rng.random_range(-1.0..1.0)) as $ty)
                    .collect();
                #[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
                let entry = |i: usize, j: usize| values[i * cols + j];
                for (name, fortran) in [("row", false), ("column", true)] {
                    let (rows, cols) = if fortran && lane_sweep {
                        (cols, rows)
                    } else {
                        (rows, cols)
                    };
                    let shape = (rows, cols).set_f(fortran);
                    benchmark_matrix::<$ty, _>(
                        criterion,
                        name,
                        (rows, cols),
                        Array2::from_shape_fn(shape, |(i, j)| values[i * cols + j]),
                        Array2::zeros(shape),
                        || Array2::from_elem(shape, 0.1),
                    );
                }
                #[cfg(feature = "faer_all")]
                {
                    use backend_aliases::faer::Mat;
                    benchmark_matrix::<$ty, _>(
                        criterion,
                        "faer",
                        (rows, cols),
                        Mat::from_fn(rows, cols, entry),
                        Mat::zeros(rows, cols),
                        || Mat::from_fn(rows, cols, |_, _| 0.1),
                    );
                }
                #[cfg(feature = "nalgebra_all")]
                {
                    use backend_aliases::nalgebra::DMatrix;
                    benchmark_matrix::<$ty, _>(
                        criterion,
                        "nalgebra",
                        (rows, cols),
                        DMatrix::from_fn(rows, cols, entry),
                        DMatrix::zeros(rows, cols),
                        || DMatrix::from_element(rows, cols, 0.1),
                    );
                }
            }};
        }
        if !lane_sweep {
            compare!(f32);
        }
        compare!(f64);
    }
}

criterion_group!(benches, benchmark);
criterion_main!(benches);
