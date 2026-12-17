use std::hint::black_box;

use criterion::{BenchmarkId, Criterion};
#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
use lazymatrix::{DotSlice, ElemDivAssign, MatVecInto, SubScalarAssign, VectorView};
use lazymatrix::{Execution, LazyMatrix, MatTransposeVecInto, MatrixShape};
use rayon::ThreadPool;

use super::ndarray;

pub(super) fn bench(c: &mut Criterion, pools: &[ThreadPool]) {
    for (n, p) in [(2048, 64), (4096, 128), (16384, 512)] {
        #[cfg(feature = "faer_all")]
        {
            use super::backend_aliases::faer;
            let data = faer::Mat::from_fn(n, p, |i, j| ((i + j) % 17) as f64 / 8.0);
            forward(c, "faer_forward", pools, &data, faer::Col::from_fn);
        }
        #[cfg(feature = "nalgebra_all")]
        {
            use super::backend_aliases::nalgebra::{DMatrix, DVector};
            let data = DMatrix::from_fn(n, p, |i, j| ((i + j) % 17) as f64 / 8.0);
            forward(c, "nalgebra_forward", pools, &data, |len, f| {
                DVector::from_fn(len, |i, _| f(i))
            });
        }
        ndarray_transpose(c, pools, n, p);
    }
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
fn forward<M, V>(
    c: &mut Criterion,
    name: &str,
    pools: &[ThreadPool],
    data: &M,
    vector: impl Fn(usize, fn(usize) -> f64) -> V,
) where
    M: MatVecInto<V, V> + Sync,
    V: Clone
        + DotSlice<f64>
        + ElemDivAssign<f64>
        + SubScalarAssign<f64>
        + VectorView<f64>
        + Send
        + Sync,
{
    let (n, p) = (data.nrows(), data.ncols());
    let x = vector(p, |j| (j % 7) as f64 / 8.0 - 0.25);
    let mut out = vector(n, |_| 0.0);
    let mut group = c.benchmark_group(format!("dense_layout/{name}/{n}x{p}"));
    for (case, centers, scales) in [
        ("raw", None, None),
        ("centered", Some(vec![0.25; p]), None),
        ("standardized", Some(vec![0.25; p]), Some(vec![1.5; p])),
    ] {
        let data = LazyMatrix::from_column_parts(data, centers, scales);
        let mut expected = out.clone();
        (&data)
            .with_execution(Execution::serial())
            .matvec_into(&x, &mut expected)
            .unwrap();
        for pool in pools {
            pool.install(|| data.matvec_into(&x, &mut out).unwrap());
            for i in 0..n {
                approx::assert_abs_diff_eq!(out.get(i), expected.get(i), epsilon = 1e-10);
            }
            group.bench_function(BenchmarkId::new(case, pool.current_num_threads()), |b| {
                pool.install(|| {
                    b.iter(|| {
                        data.matvec_into(black_box(&x), black_box(&mut out))
                            .unwrap()
                    });
                });
            });
        }
    }
}

fn ndarray_transpose(c: &mut Criterion, pools: &[ThreadPool], n: usize, p: usize) {
    use ndarray::{Array1, Array2, ShapeBuilder, s};

    enum Operands {
        Contiguous,
        Strided,
        PackReuse,
        PackAllocate,
    }

    let mut group = c.benchmark_group(format!("dense_layout/ndarray_transpose/{n}x{p}"));
    for (layout, column_major) in [("row_major", false), ("column_major", true)] {
        let data = Array2::from_shape_fn((n, p).set_f(column_major), |(i, j)| {
            ((i + j) % 17) as f64 / 8.0
        });
        let matrix =
            LazyMatrix::from_column_parts(data.view(), Some(vec![0.25; p]), Some(vec![1.5; p]));
        let backing = Array1::from_shape_fn(2 * n, |i| (i % 7) as f64 / 8.0 - 0.25);
        let strided = backing.slice(s![..;-2]);
        let mut input = strided.to_owned();
        let mut output = Array1::zeros(p);
        let mut backing = Array1::from_elem(2 * p, f64::NAN);
        let mut out = backing.slice_mut(s![1..;2]);
        let mut expected = Array1::zeros(p);
        (&matrix)
            .with_execution(Execution::serial())
            .mat_transpose_vec_into(&input, &mut expected)
            .unwrap();
        for pool in pools {
            pool.install(|| matrix.mat_transpose_vec_into(&strided, &mut out).unwrap());
            for (&actual, &expected) in out.iter().zip(&expected) {
                approx::assert_abs_diff_eq!(actual, expected, epsilon = 1e-10);
            }
            for (case, operands) in [
                ("contiguous", Operands::Contiguous),
                ("strided", Operands::Strided),
                ("pack_vectors", Operands::PackReuse),
                ("pack_allocate", Operands::PackAllocate),
            ] {
                group.bench_function(
                    BenchmarkId::new(format!("{layout}/{case}"), pool.current_num_threads()),
                    |b| {
                        pool.install(|| {
                            b.iter(|| match operands {
                                Operands::Strided => {
                                    matrix
                                        .mat_transpose_vec_into(
                                            black_box(&strided),
                                            black_box(&mut out),
                                        )
                                        .unwrap();
                                }
                                Operands::Contiguous => {
                                    matrix
                                        .mat_transpose_vec_into(
                                            black_box(&input),
                                            black_box(&mut output),
                                        )
                                        .unwrap();
                                }
                                Operands::PackReuse => {
                                    input.assign(black_box(&strided));
                                    matrix.mat_transpose_vec_into(&input, &mut output).unwrap();
                                    out.assign(black_box(&output));
                                }
                                Operands::PackAllocate => {
                                    let input =
                                        Array1::from_iter(black_box(&strided).iter().copied());
                                    let mut output = Array1::zeros(p);
                                    matrix.mat_transpose_vec_into(&input, &mut output).unwrap();
                                    out.assign(black_box(&output));
                                }
                            })
                        });
                    },
                );
            }
        }
    }
}
