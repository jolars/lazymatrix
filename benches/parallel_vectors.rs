//! Measure vector products with the caller's Rayon pool and reusable outputs.

use std::{hint::black_box, time::Duration};

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use lazymatrix::{LazyMatrix, MatTransposeVecInto, MatVecInto};
use rayon::{ThreadPool, ThreadPoolBuilder};

#[path = "../tests/common/backend_aliases.rs"]
mod backend_aliases;
use backend_aliases::{ndarray, sprs};

fn bench(c: &mut Criterion) {
    let pools: Vec<_> = [1, 2, 4, 8]
        .into_iter()
        .map(|n| ThreadPoolBuilder::new().num_threads(n).build().unwrap())
        .collect();
    dense(c, &pools);
    sparse(c, &pools);
    #[cfg(feature = "nalgebra_all")]
    nalgebra_transpose(c, &pools);
}

fn dense(c: &mut Criterion, pools: &[ThreadPool]) {
    let mut group = c.benchmark_group("row_major_forward");
    for (n, p) in [(4096, 64), (32768, 512)] {
        let x = ndarray::Array2::from_shape_fn((n, p), |(i, j)| ((i + j) % 17) as f64 / 8.0);
        let input = ndarray::Array1::from_shape_fn(p, |j| (j % 7) as f64 - 2.0);
        group.throughput(Throughput::Elements((n * p) as u64));
        for (case, centers) in [("raw", None), ("centered", Some(vec![1.0; p]))] {
            let matrix = LazyMatrix::from_column_parts(&x, centers, None);
            let mut out = ndarray::Array1::zeros(n);
            for pool in pools {
                group.bench_function(
                    BenchmarkId::new(format!("{n}x{p}/{case}"), pool.current_num_threads()),
                    |b| {
                        pool.install(|| {
                            b.iter(|| {
                                matrix
                                    .matvec_into(black_box(&input), black_box(&mut out))
                                    .unwrap()
                            });
                        });
                    },
                );
            }
        }
    }
    group.finish();
}

fn sparse(c: &mut Criterion, pools: &[ThreadPool]) {
    let mut group = c.benchmark_group("csc_transpose");
    for (n, p, skewed) in [(4096, 256, false), (32768, 1024, true)] {
        let (offsets, indices, values) = csc_data(n, p, skewed);
        let x = sprs::CsMat::new_csc((n, p), offsets, indices, values);
        let input: Vec<_> = (0..n).map(|i| (i % 7) as f64 - 2.0).collect();
        group.throughput(Throughput::Elements(x.nnz() as u64));
        for (case, centers) in [("raw", None), ("centered", Some(vec![1.0; p]))] {
            let matrix = LazyMatrix::from_column_parts(&x, centers, None);
            let mut out = vec![0.0; p];
            for pool in pools {
                group.bench_function(
                    BenchmarkId::new(format!("{n}x{p}/{case}"), pool.current_num_threads()),
                    |b| {
                        pool.install(|| {
                            b.iter(|| {
                                matrix
                                    .mat_transpose_vec_into(black_box(&input), black_box(&mut out))
                                    .unwrap()
                            });
                        });
                    },
                );
            }
        }
    }
    group.finish();
}

fn csc_data(n: usize, p: usize, skewed: bool) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let mut offsets = vec![0];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for j in 0..p {
        // The first quarter holds most stored entries in the skewed case.
        let step = if skewed && j >= p / 4 { 64 } else { 2 };
        for i in ((j % 2)..n).step_by(step) {
            indices.push(i);
            values.push(((i + j) % 17) as f64 / 8.0);
        }
        offsets.push(indices.len());
    }
    (offsets, indices, values)
}

#[cfg(feature = "nalgebra_all")]
fn nalgebra_transpose(c: &mut Criterion, pools: &[ThreadPool]) {
    use backend_aliases::nalgebra::{DMatrix, DVector};
    use backend_aliases::nalgebra_sparse::CscMatrix;
    use criterion::measurement::WallTime;

    fn measure<M>(
        group: &mut criterion::BenchmarkGroup<'_, WallTime>,
        pools: &[ThreadPool],
        x: &M,
        work: usize,
    ) where
        M: MatTransposeVecInto<DVector<f64>> + Sync,
    {
        let (n, p) = (x.nrows(), x.ncols());
        let input = DVector::from_fn(n, |i, _| (i % 7) as f64 - 2.0);
        let mut out = DVector::zeros(p);
        group.throughput(Throughput::Elements(work as u64));
        for (case, centers) in [("raw", None), ("centered", Some(vec![1.0; p]))] {
            let matrix = LazyMatrix::from_column_parts(x, centers, None);
            for pool in pools {
                group.bench_function(
                    BenchmarkId::new(format!("{n}x{p}/{case}"), pool.current_num_threads()),
                    |b| {
                        pool.install(|| {
                            b.iter(|| {
                                matrix
                                    .mat_transpose_vec_into(black_box(&input), black_box(&mut out))
                                    .unwrap();
                            });
                        });
                    },
                );
            }
        }
    }

    let mut group = c.benchmark_group("nalgebra_dense_transpose");
    for (n, p) in [(4096, 64), (32768, 512)] {
        let matrix = DMatrix::from_fn(n, p, |i, j| ((i + j) % 17) as f64 / 8.0);
        measure(&mut group, pools, &matrix, n * p);
    }
    group.finish();

    let mut group = c.benchmark_group("nalgebra_csc_transpose");
    for (n, p, skewed) in [(4096, 256, false), (32768, 1024, true)] {
        let (offsets, indices, values) = csc_data(n, p, skewed);
        let matrix = CscMatrix::try_from_csc_data(n, p, offsets, indices, values).unwrap();
        measure(&mut group, pools, &matrix, matrix.nnz());
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(Duration::from_millis(100))
        .measurement_time(Duration::from_millis(300))
        .sample_size(15);
    targets = bench
}
criterion_main!(benches);
