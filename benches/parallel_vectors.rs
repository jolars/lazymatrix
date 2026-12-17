//! Measure vector products with the caller's Rayon pool and reusable outputs.

use std::{hint::black_box, time::Duration};

use criterion::measurement::WallTime;
use criterion::{
    BenchmarkGroup, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main,
};
use lazymatrix::{
    DotSlice, ElemDivAssign, LazyMatrix, MatTransposeVecInto, MatVecInto, ScaledSubSlice,
    SubScalarAssign, SumEntries,
};
use rayon::{ThreadPool, ThreadPoolBuilder};

#[path = "parallel_vectors/borrowed.rs"]
mod borrowed;
#[path = "parallel_vectors/dense_layouts.rs"]
mod dense_layouts;

#[path = "../tests/common/backend_aliases.rs"]
mod backend_aliases;
use backend_aliases::{ndarray, sprs};

const CSR_FIXTURES: [(usize, usize, bool); 2] = [(4096, 256, false), (32768, 1024, true)];

fn bench(c: &mut Criterion) {
    let pools: Vec<_> = [1, 2, 4, 8]
        .into_iter()
        .map(|n| ThreadPoolBuilder::new().num_threads(n).build().unwrap())
        .collect();
    dense(c, &pools);
    sparse(c, &pools);
    borrowed::bench(c, &pools);
    dense_layouts::bench(c, &pools);
    #[cfg(feature = "nalgebra_all")]
    nalgebra_products(c, &pools);
    #[cfg(feature = "faer_all")]
    faer_products(c, &pools);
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
        let (offsets, indices, values) = sparse_data(n, p, skewed);
        let x = sprs::CsMat::new_csc((n, p), offsets, indices, values);
        measure_product::<true, _, _>(&mut group, pools, &x, x.nnz(), |n, f| {
            (0..n).map(f).collect::<Vec<_>>()
        });
    }
    group.finish();

    let mut group = c.benchmark_group("sprs_csr_forward");
    for (n, p, skewed) in CSR_FIXTURES {
        let (offsets, indices, values) = sparse_data(p, n, skewed);
        let x = sprs::CsMat::new((n, p), offsets, indices, values);
        measure_product::<false, _, _>(&mut group, pools, &x, x.nnz(), |n, f| {
            (0..n).map(f).collect::<Vec<_>>()
        });
    }
    group.finish();
}

fn sparse_data(inner: usize, outer: usize, skewed: bool) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let mut offsets = vec![0];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for j in 0..outer {
        // The first quarter holds most stored entries in the skewed case.
        let step = if skewed && j >= outer / 4 { 64 } else { 2 };
        for i in ((j % 2)..inner).step_by(step) {
            indices.push(i);
            values.push(((i + j) % 17) as f64 / 8.0);
        }
        offsets.push(indices.len());
    }
    (offsets, indices, values)
}

fn measure_product<const TRANSPOSE: bool, M, V>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    pools: &[ThreadPool],
    x: &M,
    work: usize,
    vector: impl Fn(usize, fn(usize) -> f64) -> V,
) where
    M: MatVecInto<V> + MatTransposeVecInto<V> + Sync,
    V: Clone
        + DotSlice<f64>
        + ElemDivAssign<f64>
        + SubScalarAssign<f64>
        + SumEntries<f64>
        + ScaledSubSlice<f64>
        + Send
        + Sync,
{
    let (n, p) = (x.nrows(), x.ncols());
    let (input_len, output_len) = if TRANSPOSE { (n, p) } else { (p, n) };
    let input = vector(input_len, |i| (i % 7) as f64 - 2.0);
    let mut out = vector(output_len, |_| 0.0);
    group.throughput(Throughput::Elements(work as u64));
    for (case, centers) in [("raw", None), ("centered", Some(vec![1.0; p]))] {
        let matrix = LazyMatrix::from_column_parts(x, centers, None);
        for pool in pools {
            group.bench_function(
                BenchmarkId::new(format!("{n}x{p}/{case}"), pool.current_num_threads()),
                |b| {
                    pool.install(|| {
                        b.iter(|| {
                            if TRANSPOSE {
                                matrix
                                    .mat_transpose_vec_into(black_box(&input), black_box(&mut out))
                                    .unwrap();
                            } else {
                                matrix
                                    .matvec_into(black_box(&input), black_box(&mut out))
                                    .unwrap();
                            }
                        });
                    });
                },
            );
        }
    }
}

#[cfg(feature = "nalgebra_all")]
fn nalgebra_products(c: &mut Criterion, pools: &[ThreadPool]) {
    use backend_aliases::nalgebra::{DMatrix, DVector};
    use backend_aliases::nalgebra_sparse::{CscMatrix, CsrMatrix};

    let vector = |n, f: fn(usize) -> f64| DVector::from_fn(n, |i, _| f(i));
    let mut group = c.benchmark_group("nalgebra_dense_transpose");
    for (n, p) in [(4096, 64), (32768, 512)] {
        let matrix = DMatrix::from_fn(n, p, |i, j| ((i + j) % 17) as f64 / 8.0);
        measure_product::<true, _, _>(&mut group, pools, &matrix, n * p, vector);
    }
    group.finish();

    let mut group = c.benchmark_group("nalgebra_csc_transpose");
    for (n, p, skewed) in [(4096, 256, false), (32768, 1024, true)] {
        let (offsets, indices, values) = sparse_data(n, p, skewed);
        let matrix = CscMatrix::try_from_csc_data(n, p, offsets, indices, values).unwrap();
        measure_product::<true, _, _>(&mut group, pools, &matrix, matrix.nnz(), vector);
    }
    group.finish();

    let mut group = c.benchmark_group("nalgebra_csr_forward");
    for (n, p, skewed) in CSR_FIXTURES {
        let (offsets, indices, values) = sparse_data(p, n, skewed);
        let matrix = CsrMatrix::try_from_csr_data(n, p, offsets, indices, values).unwrap();
        measure_product::<false, _, _>(&mut group, pools, &matrix, matrix.nnz(), vector);
    }
    group.finish();
}

#[cfg(feature = "faer_all")]
fn faer_products(c: &mut Criterion, pools: &[ThreadPool]) {
    use backend_aliases::faer::sparse::{
        SparseColMat, SparseRowMat, SymbolicSparseColMat, SymbolicSparseRowMat,
    };
    use backend_aliases::faer::{Col, Mat};

    let mut group = c.benchmark_group("faer_dense_transpose");
    for (n, p) in [(4096, 64), (32768, 512)] {
        let matrix = Mat::from_fn(n, p, |i, j| ((i + j) % 17) as f64 / 8.0);
        measure_product::<true, _, _>(&mut group, pools, &matrix, n * p, Col::from_fn);
    }
    group.finish();

    let mut group = c.benchmark_group("faer_csc_transpose");
    for (n, p, skewed) in [(4096, 256, false), (32768, 1024, true)] {
        let (offsets, indices, values) = sparse_data(n, p, skewed);
        let work = values.len();
        let symbolic = SymbolicSparseColMat::new_checked(n, p, offsets, None, indices);
        let matrix = SparseColMat::new(symbolic, values);
        measure_product::<true, _, _>(&mut group, pools, &matrix, work, Col::from_fn);
    }
    group.finish();

    let mut group = c.benchmark_group("faer_csr_forward");
    for (n, p, skewed) in CSR_FIXTURES {
        let (offsets, indices, values) = sparse_data(p, n, skewed);
        let work = values.len();
        let symbolic = SymbolicSparseRowMat::new_checked(n, p, offsets, None, indices);
        let matrix = SparseRowMat::new(symbolic, values);
        measure_product::<false, _, _>(&mut group, pools, &matrix, work, Col::from_fn);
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
