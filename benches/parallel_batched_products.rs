//! Measure batched products with a fixed Rayon worker budget.

use std::{hint::black_box, time::Duration};

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use lazymatrix::{Execution, LazyMatrix, MatMatInto, MatTransposeMatInto};
use rayon::{ThreadPool, ThreadPoolBuilder};

#[path = "../tests/common/backend_aliases.rs"]
mod backend_aliases;
use backend_aliases::{faer, nalgebra, nalgebra_sparse, ndarray};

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
    for (n, p, widths) in [
        (512, 129, &[8][..]),
        (1024, 513, &[17][..]),
        (4096, 512, &[8, 32][..]),
        (2048, 2048, &[64][..]),
    ] {
        let value = |i, j| ((i * 13 + j * 7) % 17) as f64 / 8.0;
        let array = ndarray::Array2::from_shape_fn((n, p), |(i, j)| value(i, j));
        let nalgebra = nalgebra::DMatrix::from_fn(n, p, value);
        let faer = faer::Mat::from_fn(n, p, value);
        for &k in widths {
            let shape = format!("{n}x{p}x{k}");
            measure_policy(c, &pools, &format!("raw_batch/ndarray/{shape}"), &array, k);
            measure_policy(
                c,
                &pools,
                &format!("raw_batch/nalgebra/{shape}"),
                &nalgebra,
                k,
            );
            measure_policy(c, &pools, &format!("raw_batch/faer/{shape}"), &faer, k);
        }
    }

    for (n, p, entries_per_col, widths, skewed) in [
        (2048, 513, 16, &[8, 32][..], false),
        (8192, 2048, 64, &[8, 32, 96][..], false),
        (8192, 2048, 64, &[32][..], true),
        (16384, 4096, 128, &[32][..], false),
    ] {
        let entries = (0..p).flat_map(|j| {
            let width = if skewed {
                if j % 8 == 0 { entries_per_col * 8 } else { 1 }
            } else {
                entries_per_col
            };
            (0..width).map(move |t| ((t * 131 + j * 751) % n, j, ((t + j) % 15 + 1) as f64 / 16.0))
        });
        let triplets: Vec<_> = entries
            .clone()
            .map(|(i, j, v)| faer::sparse::Triplet::new(i, j, v))
            .collect();
        let csc = faer::sparse::SparseColMat::try_new_from_triplets(n, p, &triplets).unwrap();
        let csr = csc.as_ref().to_row_major().unwrap();
        #[cfg(feature = "sprs_v0_11")]
        let (sprs_csc, sprs_csr) = {
            let mut coo = sprs::TriMat::with_capacity((n, p), triplets.len());
            for (i, j, v) in entries.clone() {
                coo.add_triplet(i, j, v);
            }
            (coo.to_csc::<usize>(), coo.to_csr::<usize>())
        };
        let mut coo = nalgebra_sparse::CooMatrix::new(n, p);
        for (i, j, v) in entries {
            coo.push(i, j, v);
        }
        let ncsc = nalgebra_sparse::CscMatrix::from(&coo);
        let ncsr = nalgebra_sparse::CsrMatrix::from(&coo);
        for &k in widths {
            let skew = if skewed { "-skew" } else { "" };
            let shape = format!("{n}x{p}x{k}{skew}");
            measure_policy(
                c,
                &pools,
                &format!("sparse_batch/faer-csc/{shape}"),
                &csc,
                k,
            );
            measure_policy(
                c,
                &pools,
                &format!("sparse_batch/faer-csr/{shape}"),
                &csr,
                k,
            );
            measure_policy(
                c,
                &pools,
                &format!("sparse_batch/nalgebra-csc/{shape}"),
                &ncsc,
                k,
            );
            measure_policy(
                c,
                &pools,
                &format!("sparse_batch/nalgebra-csr/{shape}"),
                &ncsr,
                k,
            );
            #[cfg(feature = "sprs_v0_11")]
            {
                measure_policy(
                    c,
                    &pools,
                    &format!("sparse_batch/sprs-csc/{shape}"),
                    &sprs_csc,
                    k,
                );
                measure_policy(
                    c,
                    &pools,
                    &format!("sparse_batch/sprs-csr/{shape}"),
                    &sprs_csr,
                    k,
                );
            }
        }
    }
}

fn measure_policy<M>(c: &mut Criterion, pools: &[ThreadPool], name: &str, x: &M, k: usize)
where
    M: MatMatInto<f64> + MatTransposeMatInto<f64> + Sync,
{
    let mut group = c.benchmark_group(name);
    for (name, transpose) in [("forward", false), ("transpose", true)] {
        let (rows, depth) = if transpose {
            (x.ncols(), x.nrows())
        } else {
            (x.nrows(), x.ncols())
        };
        let rhs = ndarray::Array2::from_shape_fn((depth, k), |(j, r)| ((j + r) % 7) as f64 - 3.0);
        let mut out = ndarray::Array2::zeros((rows, k));
        for (label, pool, execution) in [
            ("serial", &pools[0], Execution::serial()),
            ("2", &pools[1], Execution::default()),
            ("4", &pools[2], Execution::default()),
            ("8", &pools[3], Execution::default()),
        ] {
            group.bench_function(BenchmarkId::new(name, label), |b| {
                pool.install(|| {
                    b.iter(|| {
                        if transpose {
                            x.mat_transpose_mat_with_execution(
                                black_box(&rhs),
                                black_box(&mut out),
                                &execution,
                            )
                            .unwrap();
                        } else {
                            x.matmat_with_execution(
                                black_box(&rhs),
                                black_box(&mut out),
                                &execution,
                            )
                            .unwrap();
                        }
                    });
                });
            });
        }
    }
    group.finish();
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
