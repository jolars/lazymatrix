//! Measure independent normalization fits and direct column reductions.

use std::{hint::black_box, time::Duration};

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use lazymatrix::{
    Centering, ColumnNormalization, ColumnNormalizationOverrides, ColumnStats, Execution,
    MatrixShape, QuantileRange, RowNormalization, RowStats, Scaling,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::{ThreadPool, ThreadPoolBuilder};

#[path = "../tests/common/backend_aliases.rs"]
mod backend_aliases;
use backend_aliases::{ndarray, sprs};
use ndarray::{Array2, ShapeBuilder};

fn iqr() -> Scaling {
    Scaling::QuantileRange {
        range: QuantileRange::default(),
        unit_variance: false,
    }
}

fn benchmark(c: &mut Criterion) {
    let pools: Vec<_> = [2, 4, 8]
        .into_iter()
        .map(|n| ThreadPoolBuilder::new().num_threads(n).build().unwrap())
        .collect();
    for (n, p) in [(512, 64), (2048, 128), (8192, 512)] {
        let shape = format!("{n}x{p}");
        let mut rng = ChaCha8Rng::seed_from_u64(517);
        let x = Array2::from_shape_fn((n, p).f(), |_| 1e12 + rng.random_range(-2.0..2.0));
        let row_major = Array2::from_shape_fn((n, p), |(i, j)| x[(i, j)]);
        measure_columns(c, &pools, &format!("dense_column_major/{shape}"), &x);
        measure_columns(c, &pools, &format!("dense_row_major/{shape}"), &row_major);
        measure_rows(c, &pools, &format!("dense_row_major/{shape}"), &row_major);
        measure_rows(c, &pools, &format!("dense_column_major/{shape}"), &x);
        for skewed in [false, true] {
            let storage = if skewed { "skewed" } else { "uniform" };
            let mut rng = ChaCha8Rng::seed_from_u64(681);
            let mut coo = sprs::TriMat::new((n, p));
            for ((i, j), &value) in x.indexed_iter() {
                let density = if skewed {
                    if j < p / 8 { 0.9 } else { 0.015 }
                } else {
                    0.125
                };
                if rng.random::<f64>() < density {
                    coo.add_triplet(i, j, value - 1e12);
                }
            }
            let csc = coo.to_csc::<usize>();
            let csr = coo.to_csr::<usize>();
            measure_columns(c, &pools, &format!("csc_{storage}/{shape}"), &csc);
            measure_rows(c, &pools, &format!("csr_{storage}/{shape}"), &csr);
        }
    }
}

fn measure_columns<M>(c: &mut Criterion, pools: &[ThreadPool], name: &str, x: &M)
where
    M: ColumnStats<f64> + MatrixShape + Sync,
{
    let centers = vec![0.125; x.ncols()];
    let spec = ColumnNormalization::new(Centering::Median, iqr());
    let mut group = c.benchmark_group(format!("column_fit/{name}"));
    for (label, pool, execution) in policies(pools) {
        group.bench_function(BenchmarkId::new("standardize", &label), |b| {
            let x = x.with_execution(execution.clone());
            run(pool, || {
                b.iter(|| {
                    black_box(
                        ColumnNormalization::standardize()
                            .fit(black_box(&x))
                            .unwrap(),
                    )
                })
            });
        });
        group.bench_function(BenchmarkId::new("median_iqr", &label), |b| {
            let x = x.with_execution(execution.clone());
            run(pool, || {
                b.iter(|| black_box(spec.fit(black_box(&x)).unwrap()))
            });
        });
        group.bench_function(BenchmarkId::new("direct_means", &label), |b| {
            let x = x.with_execution(execution.clone());
            run(pool, || b.iter(|| black_box(x.col_means().unwrap())));
        });
        group.bench_function(BenchmarkId::new("direct_medians", &label), |b| {
            let x = x.with_execution(execution.clone());
            run(pool, || b.iter(|| black_box(x.col_medians().unwrap())));
        });
        group.bench_function(BenchmarkId::new("supplied_centers", &label), |b| {
            let x = x.with_execution(execution.clone());
            let recipe = ColumnNormalization::new(Centering::Mean, Scaling::L2);
            let overrides = ColumnNormalizationOverrides {
                centers: Some(&centers),
                scales: None,
            };
            run(pool, || {
                b.iter(|| black_box(recipe.fit_with_overrides(black_box(&x), overrides).unwrap()))
            });
        });
    }
    group.finish();
}

fn measure_rows<M>(c: &mut Criterion, pools: &[ThreadPool], name: &str, x: &M)
where
    M: RowStats<f64> + Sync,
{
    let mut group = c.benchmark_group(format!("row_fit/{name}"));
    for (label, pool, execution) in policies(pools) {
        let x = x.with_execution(execution);
        for (case, recipe) in [
            ("standardize", RowNormalization::standardize()),
            (
                "median_iqr",
                RowNormalization::new(Centering::Median, iqr()),
            ),
        ] {
            group.bench_function(BenchmarkId::new(case, &label), |b| {
                run(pool, || {
                    b.iter(|| black_box(recipe.fit(black_box(&x)).unwrap()))
                });
            });
        }
    }
    group.finish();
}

fn policies(
    pools: &[ThreadPool],
) -> impl Iterator<Item = (String, Option<&ThreadPool>, Execution)> {
    std::iter::once(("serial".into(), None, Execution::serial())).chain(pools.iter().map(|pool| {
        (
            pool.current_num_threads().to_string(),
            Some(pool),
            Execution::default(),
        )
    }))
}

fn run(pool: Option<&ThreadPool>, measure: impl FnOnce() + Send) {
    if let Some(pool) = pool {
        pool.install(measure);
    } else {
        measure();
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(Duration::from_millis(70))
        .measurement_time(Duration::from_millis(220))
        .sample_size(12);
    targets = benchmark
}
criterion_main!(benches);
