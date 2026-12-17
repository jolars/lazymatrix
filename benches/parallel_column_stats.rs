//! Measure CSR and indexed-row column statistics on reused storage.

use std::{hint::black_box, time::Duration};

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use lazymatrix::{
    Centering, ColumnNormalization, ColumnNormalizationOverrides, ColumnStats, Execution,
    IndexedRows, MatrixShape, Scaling,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::{ThreadPool, ThreadPoolBuilder};

#[path = "../tests/common/backend_aliases.rs"]
mod backend_aliases;
use backend_aliases::{ndarray, sprs};

fn benchmark(c: &mut Criterion) {
    let pools: Vec<_> = [2, 4, 8]
        .into_iter()
        .map(|n| ThreadPoolBuilder::new().num_threads(n).build().unwrap())
        .collect();
    for (n, p) in [(1024, 65), (4096, 129), (8192, 513)] {
        let shape = format!("{n}x{p}");
        let mut rng = ChaCha8Rng::seed_from_u64(923);
        let dense = ndarray::Array2::from_shape_fn((n, p), |_| 1e12 + rng.random_range(-1.0..1.0));
        let rows: Vec<_> = (0..n).filter(|i| i % 4 != 1).collect();
        measure(
            c,
            &pools,
            &format!("dense_indexed/{shape}"),
            &IndexedRows::new(&dense, &rows),
            n < 8192,
        );
        for skewed in [false, true] {
            let storage = if skewed { "skewed" } else { "uniform" };
            let mut rng = ChaCha8Rng::seed_from_u64(825);
            let mut coo = sprs::TriMat::new((n, p));
            for ((i, j), &value) in dense.indexed_iter() {
                let density = if skewed {
                    if i < n / 8 { 0.95 } else { 0.013 }
                } else {
                    0.13
                };
                if rng.random::<f64>() < density {
                    coo.add_triplet(i, j, value - 1e12);
                }
            }
            let csr = coo.to_csr::<usize>();
            let csc = coo.to_csc::<usize>();
            measure(c, &pools, &format!("csr_{storage}/{shape}"), &csr, n < 8192);
            measure(
                c,
                &pools,
                &format!("csr_indexed_{storage}/{shape}"),
                &IndexedRows::new(&csr, &rows),
                n < 8192,
            );
            if !skewed {
                measure(
                    c,
                    &pools,
                    &format!("csc_indexed/{shape}"),
                    &IndexedRows::new(&csc, &rows),
                    n < 8192,
                );
            }
        }
    }
}

fn measure<M>(c: &mut Criterion, pools: &[ThreadPool], name: &str, data: &M, quantiles: bool)
where
    M: ColumnStats<f64> + MatrixShape + Sync,
{
    let centers = vec![0.125; data.ncols()];
    let overrides = ColumnNormalizationOverrides {
        centers: Some(&centers),
        scales: None,
    };
    let mut group = c.benchmark_group(format!("row_storage_stats/{name}"));
    let policies = std::iter::once(("serial".into(), None, Execution::serial())).chain(
        pools.iter().map(|pool| {
            (
                pool.current_num_threads().to_string(),
                Some(pool),
                Execution::default(),
            )
        }),
    );
    for (label, pool, execution) in policies {
        let data = data.with_execution(execution);
        macro_rules! time {
            ($name:literal, $operation:expr) => {
                group.bench_function(BenchmarkId::new($name, &label), |b| {
                    let mut timed = || b.iter(|| black_box($operation.unwrap()));
                    if let Some(pool) = pool {
                        pool.install(timed);
                    } else {
                        timed();
                    }
                });
            };
        }
        time!("means", data.col_means());
        time!("standardize", ColumnNormalization::standardize().fit(&data));
        time!(
            "supplied_centers",
            ColumnNormalization::new(Centering::None, Scaling::L2)
                .fit_with_overrides(&data, overrides)
        );
        if quantiles && pool.is_none_or(|pool| pool.current_num_threads() == 8) {
            time!("median_iqr", ColumnNormalization::robust().fit(&data));
        }
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(Duration::from_millis(70))
        .measurement_time(Duration::from_millis(200))
        .sample_size(12);
    targets = benchmark
}
criterion_main!(benches);
