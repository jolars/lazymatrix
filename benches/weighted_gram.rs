use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use lazymatrix::{
    ColumnNormalization, ColumnStats, LazyMatrix, MatTransposeVecInto, MatVecInto,
    RowNormalization, SprsCsc, SprsCsr, WeightedColumnSumsInto, WeightedGramInto, WithIntercept,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

#[path = "../tests/common/backend_aliases.rs"]
mod backend_aliases;
#[cfg(feature = "faer_all")]
use backend_aliases::faer;
use backend_aliases::{ndarray, sprs};
use ndarray::{Array1, Array2, ShapeBuilder, linalg::general_mat_mul};

fn benchmark_gram(c: &mut Criterion) {
    let mut group = c.benchmark_group("weighted_gram");
    for (n, p) in [(2_000, 32), (10_000, 128)] {
        for density in [0.001, 0.01, 0.1, 1.0] {
            let mut rng = ChaCha8Rng::seed_from_u64(517);
            let matrix = Array2::from_shape_fn((n, p), |_| {
                if rng.random::<f64>() < density {
                    rng.random_range(-2.0..2.0)
                } else {
                    0.0
                }
            });
            let mut triplets = sprs::TriMat::new((n, p));
            for ((i, j), &value) in matrix.indexed_iter() {
                if value != 0.0 {
                    triplets.add_triplet(i, j, value);
                }
            }
            let csc = triplets.to_csc::<usize>();
            let weights = Array1::from_shape_fn(n, |i| 0.5 + (i % 11) as f64 / 11.0);
            #[cfg(feature = "faer_all")]
            let faer_matrix = faer::Mat::from_fn(n, p, |i, j| matrix[(i, j)]);
            #[cfg(feature = "faer_all")]
            let faer_weights = faer::Col::from_fn(n, |i| weights[i]);
            for centered in [false, true] {
                let centers = centered.then(|| matrix.col_means().unwrap());
                let dense = LazyMatrix::from_column_parts(matrix.view(), centers.clone(), None);
                let sparse = LazyMatrix::from_column_parts(
                    SprsCsc::try_new(csc.view()).unwrap(),
                    centers.clone(),
                    None,
                );
                let case = format!("{n}x{p}/density_{density}/centered_{centered}");
                let mut out = Array2::zeros((p, p));
                group.bench_function(BenchmarkId::new("dense", &case), |b| {
                    b.iter(|| {
                        dense
                            .weighted_gram_into(black_box(&weights), black_box(&mut out))
                            .unwrap()
                    });
                });
                group.bench_function(BenchmarkId::new("csc", &case), |b| {
                    b.iter(|| {
                        sparse
                            .weighted_gram_into(black_box(&weights), black_box(&mut out))
                            .unwrap()
                    });
                });
                let mut sums = Array1::zeros(p);
                group.bench_function(BenchmarkId::new("dense_column_sums", &case), |b| {
                    b.iter(|| {
                        dense
                            .weighted_column_sums_into(black_box(&weights), black_box(&mut sums))
                            .unwrap()
                    });
                });
                #[cfg(feature = "faer_all")]
                {
                    let dense =
                        LazyMatrix::from_column_parts(faer_matrix.as_ref(), centers.clone(), None);
                    let mut out = faer::Mat::zeros(p, p);
                    group.bench_function(BenchmarkId::new("faer_dense", &case), |b| {
                        b.iter(|| {
                            dense
                                .weighted_gram_into(black_box(&faer_weights), black_box(&mut out))
                                .unwrap()
                        });
                    });
                    let mut sums = faer::Col::zeros(p);
                    group.bench_function(BenchmarkId::new("faer_column_sums", &case), |b| {
                        b.iter(|| {
                            dense
                                .weighted_column_sums_into(
                                    black_box(&faer_weights),
                                    black_box(&mut sums),
                                )
                                .unwrap()
                        });
                    });
                    let augmented = WithIntercept::new(&dense);
                    let mut out = faer::Mat::zeros(p + 1, p + 1);
                    group.bench_function(BenchmarkId::new("faer_dense_intercept", &case), |b| {
                        b.iter(|| {
                            augmented
                                .weighted_gram_into(black_box(&faer_weights), black_box(&mut out))
                                .unwrap()
                        });
                    });
                }

                let dense_intercept = WithIntercept::new(&dense);
                let sparse_intercept = WithIntercept::new(&sparse);
                let mut augmented_out = Array2::zeros((p + 1, p + 1));
                group.bench_function(BenchmarkId::new("dense_intercept", &case), |b| {
                    b.iter(|| {
                        dense_intercept
                            .weighted_gram_into(black_box(&weights), black_box(&mut augmented_out))
                            .unwrap()
                    });
                });
                group.bench_function(BenchmarkId::new("csc_intercept", &case), |b| {
                    b.iter(|| {
                        sparse_intercept
                            .weighted_gram_into(black_box(&weights), black_box(&mut augmented_out))
                            .unwrap()
                    });
                });
                let augmented = Array2::from_shape_fn((n, p + 1), |(i, j)| {
                    if j == 0 {
                        1.0
                    } else {
                        matrix[(i, j - 1)] - centers.as_ref().map_or(0.0, |c| c[j - 1])
                    }
                });
                let weighted_augmented =
                    Array2::from_shape_fn((n, p + 1), |(i, j)| augmented[(i, j)] * weights[i]);
                group.bench_function(BenchmarkId::new("gemm_intercept", &case), |b| {
                    b.iter(|| {
                        general_mat_mul(
                            1.0,
                            &black_box(&augmented).t(),
                            black_box(&weighted_augmented),
                            0.0,
                            black_box(&mut augmented_out),
                        )
                    });
                });

                let mut basis = Array1::zeros(p);
                let mut column = Array1::zeros(n);
                let mut product = Array1::zeros(p);
                group.bench_function(BenchmarkId::new("dense_operators", &case), |b| {
                    b.iter(|| {
                        for j in 0..p {
                            basis[j] = 1.0;
                            dense.matvec_into(&basis, &mut column).unwrap();
                            column *= &weights;
                            dense.mat_transpose_vec_into(&column, &mut product).unwrap();
                            out.column_mut(j).assign(&product);
                            basis[j] = 0.0;
                        }
                        black_box(&out);
                    });
                });
                let mut basis = vec![0.0; p];
                let mut column = vec![0.0; n];
                let mut product = vec![0.0; p];
                group.bench_function(BenchmarkId::new("csc_operators", &case), |b| {
                    b.iter(|| {
                        for j in 0..p {
                            basis[j] = 1.0;
                            sparse.matvec_into(&basis, &mut column).unwrap();
                            for (x, &w) in column.iter_mut().zip(&weights) {
                                *x *= w;
                            }
                            sparse
                                .mat_transpose_vec_into(&column, &mut product)
                                .unwrap();
                            for k in 0..p {
                                out[(k, j)] = product[k];
                            }
                            basis[j] = 0.0;
                        }
                        black_box(&out);
                    });
                });
                let prepare = || {
                    let normalized = Array2::from_shape_fn((n, p), |(i, j)| {
                        matrix[(i, j)] - centers.as_ref().map_or(0.0, |c| c[j])
                    });
                    let weighted =
                        Array2::from_shape_fn((n, p), |(i, j)| normalized[(i, j)] * weights[i]);
                    (normalized, weighted)
                };
                let (normalized, weighted) = prepare();
                group.bench_function(BenchmarkId::new("gemm_prepared", &case), |b| {
                    b.iter(|| {
                        general_mat_mul(
                            1.0,
                            &black_box(&normalized).t(),
                            black_box(&weighted),
                            0.0,
                            black_box(&mut out),
                        )
                    });
                });
                group.bench_function(BenchmarkId::new("gemm_with_preparation", &case), |b| {
                    b.iter(|| {
                        let (normalized, weighted) = prepare();
                        general_mat_mul(1.0, &normalized.t(), &weighted, 0.0, black_box(&mut out));
                    });
                });
            }
        }
    }
    group.finish();
}

fn benchmark_normalized_weighted(c: &mut Criterion) {
    let mut group = c.benchmark_group("normalized_weighted");
    for p in [32, 65] {
        let n = 1_024;
        let mut rng = ChaCha8Rng::seed_from_u64(517);
        let matrix = Array2::from_shape_fn((n, p), |_| {
            if rng.random::<f64>() < 0.1 {
                rng.random_range(-2.0..2.0)
            } else {
                0.0
            }
        });
        let mut triplets = sprs::TriMat::new((n, p));
        for ((i, j), &value) in matrix.indexed_iter() {
            if value != 0. {
                triplets.add_triplet(i, j, value);
            }
        }
        let csc = SprsCsc::try_new(triplets.to_csc::<usize>()).unwrap();
        let csr = SprsCsr::try_new(triplets.to_csr::<usize>()).unwrap();
        let weights = Array1::from_shape_fn(n, |i| (i % 11) as f64 / 11. - 0.5);
        let rows = RowNormalization::standardize().fit(&matrix).unwrap();
        let row_logical = Array2::from_shape_fn((n, p), |(i, j)| {
            (matrix[(i, j)] - rows.centers().unwrap()[i]) / rows.scales().unwrap()[i]
        });
        let columns = ColumnNormalization::standardize()
            .then(ColumnNormalization::min_max())
            .fit(&matrix)
            .unwrap();
        let column_logical = Array2::from_shape_fn((n, p), |(i, j)| {
            let value = (matrix[(i, j)] - columns.first().centers().unwrap()[j])
                / columns.first().scales().unwrap()[j];
            (value - columns.next().centers().unwrap()[j]) / columns.next().scales().unwrap()[j]
        });
        let mixed = RowNormalization::standardize()
            .then(ColumnNormalization::standardize())
            .fit(&matrix)
            .unwrap();
        let mixed_logical = Array2::from_shape_fn((n, p), |(i, j)| {
            (row_logical[(i, j)] - mixed.next().centers().unwrap()[j])
                / mixed.next().scales().unwrap()[j]
        });
        macro_rules! measure {
            ($name:literal, $op:expr, $logical:expr) => {{
                let op = $op;
                let logical = &$logical;
                let mut out = Array2::zeros((p, p));
                let mut sums = Array1::zeros(p);
                let mut expected = Array2::zeros((p, p));
                let mut expected_sums = Array1::zeros(p);
                logical.weighted_gram_into(&weights, &mut expected).unwrap();
                logical
                    .weighted_column_sums_into(&weights, &mut expected_sums)
                    .unwrap();
                op.weighted_gram_into(&weights, &mut out).unwrap();
                op.weighted_column_sums_into(&weights, &mut sums).unwrap();
                for (actual, expected) in out
                    .iter()
                    .zip(&expected)
                    .chain(sums.iter().zip(&expected_sums))
                {
                    assert!((actual - expected).abs() < 1e-8);
                }
                group.bench_function(BenchmarkId::new(concat!($name, "_gram"), p), |b| {
                    b.iter(|| {
                        op.weighted_gram_into(black_box(&weights), black_box(&mut out))
                            .unwrap()
                    });
                });
                group.bench_function(BenchmarkId::new(concat!($name, "_sums"), p), |b| {
                    b.iter(|| {
                        op.weighted_column_sums_into(black_box(&weights), black_box(&mut sums))
                            .unwrap()
                    });
                });
            }};
        }
        measure!(
            "row_dense",
            rows.view().apply_frozen(matrix.view()),
            row_logical
        );
        measure!("row_csc", rows.view().apply_frozen(&csc), row_logical);
        measure!("row_csr", rows.view().apply_frozen(&csr), row_logical);
        measure!("row_eager", &row_logical, row_logical);
        measure!(
            "column_chain_csc",
            columns.view().apply_frozen(&csc),
            column_logical
        );
        measure!(
            "mixed_dense",
            mixed.view().apply_frozen(matrix.view()),
            mixed_logical
        );
    }
    group.finish();
}

fn benchmark_indexed_gram(c: &mut Criterion) {
    let mut group = c.benchmark_group("indexed_weighted_gram");
    let (n, p) = (4096, 128);
    let mut rng = ChaCha8Rng::seed_from_u64(517);
    let dense = Array2::from_shape_fn((n, p).f(), |_| rng.random_range(-2.0..2.0));
    let mut triplets = sprs::TriMat::new((n, p));
    for ((i, j), &value) in dense.indexed_iter() {
        if rng.random::<f64>() < 0.01 {
            triplets.add_triplet(i, j, value);
        }
    }
    let csc = SprsCsc::try_new(triplets.to_csc::<usize>()).unwrap();
    let weights = (0..n).map(|i| [-0.5, 1., 2.][i % 3]).collect::<Vec<_>>();
    for k in [8, 32, 96] {
        let selected = (0..k).map(|j| (127 - 3 * j % p) % p).collect::<Vec<_>>();
        indexed_gram_case(&mut group, "dense", &dense, &selected, &weights);
        indexed_gram_case(&mut group, "csc", &csc, &selected, &weights);
    }
}

fn indexed_gram_case<M: lazymatrix::RawColumns<f64> + lazymatrix::MatrixErrorType>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    storage: &str,
    matrix: &M,
    selected: &[usize],
    weights: &[f64],
) {
    use lazymatrix::{RawColumn, WeightedGramWorkspace};
    let centers: Vec<_> = (0..matrix.ncols()).map(|j| (j % 5) as f64 / 8.0).collect();
    let scales: Vec<_> = (0..matrix.ncols()).map(|j| [0.75, -1.5][j % 2]).collect();
    let lazy = LazyMatrix::from_column_parts(matrix, Some(centers.clone()), Some(scales.clone()));
    let view = lazy.select_columns(selected);
    let (n, k) = (matrix.nrows(), selected.len());
    let mut panels = WeightedGramWorkspace::new();
    let mut panel_out = Array2::zeros((k, k));
    let mut packed = Array2::zeros((n, k).f());
    let mut weighted = Array2::zeros((n, k).f());
    let mut packed_out = Array2::zeros((k, k));
    let mut pack_and_multiply = |out: &mut Array2<f64>| {
        for (j, &source) in selected.iter().enumerate() {
            let normalize = |value| (value - centers[source]) / scales[source];
            let mut column = packed.column_mut(j);
            column.fill(normalize(0.0));
            // Fixture CSC columns are canonical, with unique stored cells.
            matrix
                .raw_column(source)
                .for_each_stored(|i, value| column[i] = normalize(value));
            for ((value, &x), &weight) in
                weighted.column_mut(j).iter_mut().zip(&column).zip(weights)
            {
                *value = x * weight;
            }
        }
        general_mat_mul(1.0, &weighted.t(), &packed, 0.0, out);
    };
    assert!(
        view.weighted_gram_with_workspace(weights, &mut panel_out, &mut panels)
            .is_ok()
    );
    pack_and_multiply(&mut packed_out);
    for (&left, &right) in panel_out.iter().zip(&packed_out) {
        approx::assert_abs_diff_eq!(left, right, epsilon = 1e-10);
    }

    let case = format!("{storage}/{k}");
    group.bench_function(BenchmarkId::new("panels", &case), |b| {
        b.iter(|| {
            assert!(
                view.weighted_gram_with_workspace(
                    black_box(weights),
                    black_box(&mut panel_out),
                    &mut panels
                )
                .is_ok()
            );
        });
    });
    group.bench_function(BenchmarkId::new("pack_and_multiply", &case), |b| {
        b.iter(|| pack_and_multiply(black_box(&mut packed_out)));
    });
}

criterion_group!(
    benches,
    benchmark_gram,
    benchmark_normalized_weighted,
    benchmark_indexed_gram
);
criterion_main!(benches);
