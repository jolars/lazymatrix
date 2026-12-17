//! Compare parallel sparse products over the native compressed storage.

use std::{hint::black_box, ops::Range, time::Duration};

use criterion::{
    BenchmarkGroup, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main,
    measurement::WallTime,
};
use lazymatrix::{
    Execution, MatTransposeVecInto, MatVecInto, MatrixShape, VectorOwned, VectorViewMut,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

const MAX_SCRATCH: usize = 8 * 1024 * 1024;

#[path = "../tests/common/backend_aliases.rs"]
mod backend_aliases;

fn fixture(output: usize, outer: usize, per_vector: usize, skewed: bool) -> sprs::CsMat<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(2028);
    let mut offsets = vec![0];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for j in 0..outer {
        // The first quarter holds 75% of the entries in the skewed case.
        let count = if !skewed {
            per_vector
        } else if j < outer / 4 {
            per_vector * 3
        } else {
            per_vector / 3
        };
        for i in 0..count {
            let bin = i * output / count..(i + 1) * output / count;
            indices.push(rng.random_range(bin));
            values.push(rng.random_range(-1.0..1.0));
        }
        offsets.push(indices.len());
    }
    sprs::CsMat::new_csc((output, outer), offsets, indices, values)
}

fn blocks(count: usize, parts: usize, boundary: impl Fn(usize) -> usize) -> Vec<Range<usize>> {
    (0..parts)
        .map(|part| {
            let start = if part == 0 { 0 } else { boundary(part) };
            let end = if part + 1 == parts {
                count
            } else {
                boundary(part + 1)
            };
            start..end
        })
        .collect()
}

fn partials(matrix: &sprs::CsMat<f64>, x: &[f64], out: &mut [f64], workers: usize, balance: bool) {
    let rows = out.len();
    let ranges = if balance {
        let indptr = matrix.indptr();
        let raw = indptr.raw_storage();
        blocks(x.len(), workers, |j| {
            raw.partition_point(|&offset| offset < matrix.nnz() / workers * j)
        })
    } else {
        blocks(x.len(), workers, |j| x.len() / workers * j)
    };
    let mut scratch = vec![0.0; workers * rows];
    scratch
        .par_chunks_mut(rows)
        .zip(ranges)
        .for_each(|(out, cols)| {
            let start = cols.start;
            for (offset, &coefficient) in x[cols].iter().enumerate() {
                let column = matrix.outer_view(start + offset).unwrap();
                for (&i, &v) in column.indices().iter().zip(column.data()) {
                    out[i] += v * coefficient;
                }
            }
        });
    out.copy_from_slice(&scratch[..rows]);
    for partial in scratch[rows..].chunks_exact(rows) {
        for (out, &partial) in out.iter_mut().zip(partial) {
            *out += partial;
        }
    }
}

fn output_ranges(matrix: &sprs::CsMat<f64>, x: &[f64], out: &mut [f64], workers: usize) {
    let size = out.len().div_ceil(workers);
    out.par_chunks_mut(size)
        .enumerate()
        .for_each(|(part, out)| {
            let start = part * size;
            out.fill(0.0);
            for (column, &coefficient) in matrix.outer_iterator().zip(x) {
                let indices = column.indices();
                let lo = indices.partition_point(|&i| i < start);
                let hi = lo + indices[lo..].partition_point(|&i| i < start + out.len());
                for (&i, &v) in indices[lo..hi].iter().zip(&column.data()[lo..hi]) {
                    out[i - start] += v * coefficient;
                }
            }
        });
}

fn measure_backend<C, R, V>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    pools: &[rayon::ThreadPool],
    csc: &C,
    csr: &R,
    x: &[f64],
    expected: &[f64],
) where
    C: MatVecInto<V> + Sync,
    R: MatTransposeVecInto<V> + Sync,
    V: VectorOwned<f64, Owned = V> + VectorViewMut<f64> + Send + Sync,
{
    let input = V::owned_from_fn(x.len(), |i| x[i]);
    let mut out = V::owned_from_fn(expected.len(), |_| f64::NAN);
    macro_rules! measure {
        ($direction:literal, $matrix:expr, $method:ident) => {{
            let label = format!("{name}_{}", $direction);
            let serial = $matrix.with_execution(Execution::serial());
            group.bench_function(format!("{label}_serial"), |b| {
                b.iter(|| {
                    serial
                        .$method(black_box(&input), black_box(&mut out))
                        .unwrap()
                });
            });
            for pool in pools {
                pool.install(|| $matrix.$method(&input, &mut out).unwrap());
                for (i, &expected) in expected.iter().enumerate() {
                    approx::assert_abs_diff_eq!(out.get(i), expected, epsilon = 1e-10);
                }
                group.bench_function(BenchmarkId::new(&label, pool.current_num_threads()), |b| {
                    pool.install(|| {
                        b.iter(|| {
                            $matrix
                                .$method(black_box(&input), black_box(&mut out))
                                .unwrap()
                        })
                    });
                });
            }
        }};
    }
    measure!("csc", csc, matvec_into);
    measure!("csr", csr, mat_transpose_vec_into);
}

fn bench(c: &mut Criterion) {
    let pools: Vec<_> = [2, 4, 8]
        .into_iter()
        .map(|n| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
        })
        .collect();
    for (rows, cols, density) in [(4096, 256, 48), (32768, 2048, 384), (262144, 4096, 768)] {
        for (name, skewed) in [("uniform", false), ("skewed", true)] {
            let matrix = fixture(rows, cols, density, skewed);
            let x: Vec<_> = (0..cols).map(|j| (j % 7) as f64 / 8.0 - 0.25).collect();
            let mut out = vec![0.0; rows];
            let mut expected = out.clone();
            let csc = (&matrix).with_execution(Execution::serial());
            let csr = matrix.transpose_view().with_execution(Execution::serial());
            csc.matvec_into(&x, &mut expected).unwrap();
            csr.mat_transpose_vec_into(&x, &mut out).unwrap();
            assert_eq!(out, expected);

            let mut group = c.benchmark_group(format!("scatter/{rows}x{cols}/{name}"));
            group.throughput(Throughput::Elements(matrix.nnz() as u64));
            measure_backend::<_, _, Vec<f64>>(
                &mut group,
                "sprs",
                &pools,
                &matrix,
                &matrix.transpose_view(),
                &x,
                &expected,
            );
            #[cfg(feature = "faer_all")]
            {
                use backend_aliases::faer::sparse::{SparseColMat, SymbolicSparseColMat};
                let symbolic = SymbolicSparseColMat::new_checked(
                    rows,
                    cols,
                    matrix.indptr().raw_storage().to_vec(),
                    None,
                    matrix.indices().to_vec(),
                );
                let native = SparseColMat::new(symbolic, matrix.data().to_vec());
                measure_backend::<_, _, backend_aliases::faer::Col<f64>>(
                    &mut group,
                    "faer",
                    &pools,
                    &native,
                    &native.as_ref().transpose(),
                    &x,
                    &expected,
                );
            }
            #[cfg(feature = "nalgebra_all")]
            {
                let native = backend_aliases::nalgebra_sparse::CscMatrix::try_from_csc_data(
                    rows,
                    cols,
                    matrix.indptr().raw_storage().to_vec(),
                    matrix.indices().to_vec(),
                    matrix.data().to_vec(),
                )
                .unwrap();
                let transpose = native.clone().transpose_as_csr();
                measure_backend::<_, _, backend_aliases::nalgebra::DVector<f64>>(
                    &mut group, "nalgebra", &pools, &native, &transpose, &x, &expected,
                );
            }
            for pool in &pools {
                let requested = pool.current_num_threads();
                let workers = requested.min(MAX_SCRATCH / (rows * size_of::<f64>()));
                for (strategy, balance) in [("equal_outer", false), ("balanced_nnz", true)] {
                    pool.install(|| partials(&matrix, &x, &mut out, workers, balance));
                    for (&actual, &expected) in out.iter().zip(&expected) {
                        approx::assert_abs_diff_eq!(actual, expected, epsilon = 1e-10);
                    }
                    group.bench_function(BenchmarkId::new(strategy, requested), |b| {
                        pool.install(|| {
                            b.iter(|| {
                                partials(
                                    &matrix,
                                    black_box(&x),
                                    black_box(&mut out),
                                    workers,
                                    balance,
                                );
                            })
                        });
                    });
                }
                pool.install(|| output_ranges(&matrix, &x, &mut out, requested));
                assert_eq!(out, expected);
                group.bench_function(BenchmarkId::new("output_ranges", requested), |b| {
                    pool.install(|| {
                        b.iter(|| {
                            output_ranges(&matrix, black_box(&x), black_box(&mut out), requested);
                        })
                    });
                });
            }
            group.finish();
        }
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(Duration::from_millis(150))
        .measurement_time(Duration::from_millis(400))
        .sample_size(15);
    targets = bench
}
criterion_main!(benches);
