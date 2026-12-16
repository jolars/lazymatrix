//! Measure centered dense batched products with a fixed Rayon worker budget.

use std::{hint::black_box, time::Duration};

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use lazymatrix::{LazyMatrix, MatMatInto, MatTransposeMatInto};
use rayon::{ThreadPool, ThreadPoolBuilder};

#[path = "../tests/common/backend_aliases.rs"]
mod backend_aliases;
use backend_aliases::{faer, nalgebra, ndarray};

fn benchmark(c: &mut Criterion) {
    let pools: Vec<_> = [1, 2, 4, 8]
        .into_iter()
        .map(|n| ThreadPoolBuilder::new().num_threads(n).build().unwrap())
        .collect();
    for (n, p, k) in [(1024, 129, 17), (4096, 512, 32)] {
        let values = |i, j| 1e12 + ((i + j) % 17) as f64 / 8.0;
        let x = ndarray::Array2::from_shape_fn((n, p), |(i, j)| values(i, j));
        measure(c, &pools, "ndarray", &x, k);
        let x = nalgebra::DMatrix::from_fn(n, p, values);
        measure(c, &pools, "nalgebra", &x, k);
        let x = faer::Mat::from_fn(n, p, values);
        measure(c, &pools, "faer", &x, k);
    }
}

fn measure<M>(c: &mut Criterion, pools: &[ThreadPool], backend: &str, x: &M, k: usize)
where
    M: MatMatInto<f64> + MatTransposeMatInto<f64> + Sync,
{
    let (n, p) = (x.nrows(), x.ncols());
    let matrix = LazyMatrix::from_column_parts(x, Some(vec![1e12; p]), Some(vec![2.0; p]));
    let mut group = c.benchmark_group(format!("centered_batch/{backend}/{n}x{p}x{k}"));
    group.throughput(Throughput::Elements((n * p * k) as u64));

    for (name, transpose) in [("forward", false), ("transpose", true)] {
        let (rows, depth) = if transpose { (p, n) } else { (n, p) };
        let rhs = ndarray::Array2::from_shape_fn((depth, k), |(j, r)| ((j + r) % 7) as f64 - 3.0);
        let mut out = ndarray::Array2::zeros((rows, k));
        for pool in pools {
            group.bench_function(BenchmarkId::new(name, pool.current_num_threads()), |b| {
                pool.install(|| {
                    if transpose {
                        b.iter(|| {
                            matrix
                                .mat_transpose_mat_into(black_box(&rhs), black_box(&mut out))
                                .unwrap();
                        });
                    } else {
                        b.iter(|| {
                            matrix
                                .matmat_into(black_box(&rhs), black_box(&mut out))
                                .unwrap();
                        });
                    }
                });
            });
        }
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(Duration::from_millis(100))
        .measurement_time(Duration::from_millis(300))
        .sample_size(15);
    targets = benchmark
}
criterion_main!(benches);
