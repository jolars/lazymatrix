//! Shared test helpers: a dense oracle and a backend-generic verification suite.
//!
//! The oracle materializes `X̃ = (X − 1cᵀ)S⁻¹` densely and runs naive
//! matrix–vector products; every backend's lazy operator is checked against it.
#![allow(dead_code)]

#[path = "batched.rs"]
pub mod batched;

#[path = "pipeline.rs"]
mod pipeline;
#[allow(unused_imports)]
pub use pipeline::{run_column_pipeline_suite, run_dense_pipeline_suite};

use lazymatrix::VectorView;
use lazymatrix::{
    Centering, ColumnNormalization, ColumnStats, DotProduct, DotSlice, ElemDivAssign, L2Norm,
    LazyMatrix, LazySparseColumn, MatTransposeVec, MatTransposeVecInto, MatVec, MatVecInto,
    MatrixShape, QuantileRange, RawColumn, RawColumns, ScaleAssign, ScaledAddAssign,
    ScaledSubSlice, Scaling, SparseColumns, SparseRows, SubScalarAssign, SumEntries, Transpose,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::cell::Cell;

/// A randomly-generated sparse matrix in both dense and triplet form.
pub struct TestMatrix {
    pub nrows: usize,
    pub ncols: usize,
    pub dense: Vec<Vec<f64>>,               // n×p, row-major
    pub triplets: Vec<(usize, usize, f64)>, // stored nonzeros (row, col, val)
}

pub fn matrix_from_dense(dense: Vec<Vec<f64>>) -> TestMatrix {
    let nrows = dense.len();
    let ncols = dense.first().map_or(0, Vec::len);
    let triplets = dense
        .iter()
        .enumerate()
        .flat_map(|(i, row)| {
            row.iter()
                .enumerate()
                .filter(|&(_, &value)| value != 0.0)
                .map(move |(j, &value)| (i, j, value))
        })
        .collect();
    TestMatrix {
        nrows,
        ncols,
        dense,
        triplets,
    }
}

/// A backend-independent destination for coefficient-space products.
pub struct GramOutput(pub Vec<Vec<f64>>);

impl MatrixShape for GramOutput {
    fn nrows(&self) -> usize {
        self.0.len()
    }
    fn ncols(&self) -> usize {
        self.0.first().map_or(0, Vec::len)
    }
}

impl lazymatrix::MatrixWrite<f64> for GramOutput {
    fn set(&mut self, row: usize, column: usize, value: f64) {
        self.0[row][column] = value;
    }
}

#[cfg(feature = "parallel")]
pub fn check_parallel_weighted_columns<M>(matrix: &M)
where
    M: RawColumns<f64> + lazymatrix::MatrixErrorType + Sync,
{
    use lazymatrix::{Execution, WeightedColumnWorkspace};

    let (n, p) = (matrix.nrows(), matrix.ncols());
    let indices: Vec<_> = (0..p).rev().chain((0..p).step_by(2)).collect();
    let centers: Vec<_> = (0..p)
        .map(|j| if j % 3 == 0 { 0.0 } else { 0.25 })
        .collect();
    let scales: Vec<_> = (0..p)
        .map(|j| if j % 3 == 0 { -2.0 } else { 1.5 })
        .collect();
    let assert_same = |actual: &[f64], expected: &[f64]| {
        assert_eq!(actual.len(), expected.len());
        for (&actual, &expected) in actual.iter().zip(expected) {
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    pool.install(|| {
        let serial = matrix.with_execution(Execution::serial());
        let reference =
            LazyMatrix::from_column_parts(serial, Some(centers.clone()), Some(scales.clone()));
        let parallel = LazyMatrix::from_column_parts(matrix, Some(centers), Some(scales));
        let mut workspace = WeightedColumnWorkspace::new();
        let mut weights = vec![0.0; n];
        let mut sums = vec![f64::NAN; p];
        let mut squares = sums.clone();
        let mut expected_sums = sums.clone();
        let mut expected_squares = sums.clone();
        for (mixed, nonfinite) in [(false, false), (true, false), (false, true), (false, false)] {
            for (i, weight) in weights.iter_mut().enumerate() {
                *weight = if mixed {
                    (i % 7) as f64 - 2.0
                } else {
                    (1 + i % 7) as f64 / 8.0
                };
            }
            if nonfinite {
                weights[n / 2] = f64::INFINITY;
            }
            reference
                .weighted_column_sums_and_squared_norms_into(
                    &weights,
                    &mut expected_sums,
                    &mut expected_squares,
                )
                .unwrap();
            parallel
                .weighted_column_sums_and_squared_norms_with_workspace(
                    &weights,
                    &mut sums,
                    &mut squares,
                    &mut workspace,
                )
                .unwrap();
            assert_same(&sums, &expected_sums);
            assert_same(&squares, &expected_squares);
            let mut selected_sums = vec![f64::NAN; indices.len()];
            let mut selected_squares = selected_sums.clone();
            let selection = parallel.select_columns(&indices);
            selection
                .weighted_column_sums_and_squared_norms_with_workspace(
                    &weights,
                    &mut selected_sums,
                    &mut selected_squares,
                    &mut workspace,
                )
                .unwrap();
            let expected_selected_sums: Vec<_> = indices.iter().map(|&j| sums[j]).collect();
            let expected_selected_squares: Vec<_> = indices.iter().map(|&j| squares[j]).collect();
            assert_same(&selected_sums, &expected_selected_sums);
            assert_same(&selected_squares, &expected_selected_squares);
            selected_sums.fill(f64::NAN);
            selection
                .weighted_column_sums_with_workspace(&weights, &mut selected_sums, &mut workspace)
                .unwrap();
            assert_same(&selected_sums, &expected_selected_sums);
        }
    });
}

#[cfg(feature = "parallel")]
pub fn check_parallel_weighted_sums<M>(matrix: &M)
where
    M: lazymatrix::WeightedColumnSumsKernel<f64> + Sync,
{
    use lazymatrix::{Execution, WeightedColumnSumsInto};
    let (n, p) = (matrix.nrows(), matrix.ncols());
    let weights: Vec<_> = (0..n).map(|i| (1 + i % 7) as f64 / 8.0).collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    pool.install(|| {
        let op = LazyMatrix::from_column_parts(matrix, Some(vec![0.25; p]), Some(vec![2.0; p]));
        let serial = (&op).with_execution(Execution::serial());
        let mut actual = vec![f64::NAN; p];
        let mut expected = actual.clone();
        op.weighted_column_sums_into(&weights, &mut actual).unwrap();
        serial
            .weighted_column_sums_into(&weights, &mut expected)
            .unwrap();
        assert_eq!(actual, expected);
    });
}

#[cfg(feature = "parallel")]
pub fn parallel_csr_data() -> (usize, usize, Vec<usize>, Vec<usize>, Vec<f64>) {
    let (n, p) = (1027, 1024);
    let mut offsets = vec![0];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for i in 0..n {
        let count = if i < n / 2 { p } else { i % 7 };
        indices.extend(0..count);
        values.extend((0..count).map(|j| ((i + j) % 17) as f64 / 8.0));
        offsets.push(indices.len());
    }
    (n, p, offsets, indices, values)
}

#[cfg(feature = "parallel")]
pub fn check_parallel_row_storage_stats<M: ColumnStats<f64> + MatrixShape + Sync>(matrix: &M) {
    use lazymatrix::{ColumnNormalizationOverrides, Execution};

    let serial = matrix.with_execution(Execution::serial());
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            let check = |actual: Vec<f64>, expected: Vec<f64>| {
                assert_eq!(actual.len(), expected.len());
                for (a, b) in actual.into_iter().zip(expected) {
                    if b.is_nan() {
                        assert!(a.is_nan());
                    } else if b.is_infinite() {
                        assert_eq!(a, b);
                    } else {
                        approx::assert_relative_eq!(a, b, max_relative = 1e-10, epsilon = 1e-10);
                    }
                }
            };
            check(matrix.col_means().unwrap(), serial.col_means().unwrap());
            check(matrix.col_sds(1).unwrap(), serial.col_sds(1).unwrap());
            check(matrix.col_mins().unwrap(), serial.col_mins().unwrap());
            check(matrix.col_ranges().unwrap(), serial.col_ranges().unwrap());
            check(matrix.col_l2().unwrap(), serial.col_l2().unwrap());
            check(matrix.col_maxabs().unwrap(), serial.col_maxabs().unwrap());

            let recipe = ColumnNormalization::standardize();
            let got = recipe.fit(matrix).unwrap();
            let expected = recipe.fit(&serial).unwrap();
            check(
                got.centers().unwrap().to_vec(),
                expected.centers().unwrap().to_vec(),
            );
            check(
                got.scales().unwrap().to_vec(),
                expected.scales().unwrap().to_vec(),
            );

            let centers: Vec<_> = (0..matrix.ncols()).map(|j| (j % 7) as f64 / 8.0).collect();
            let overrides = ColumnNormalizationOverrides {
                centers: Some(&centers),
                scales: None,
            };
            for scale in [Scaling::L1, Scaling::L2, Scaling::MaxAbs] {
                let recipe = ColumnNormalization::new(Centering::None, scale);
                let got = recipe.fit_with_overrides(matrix, overrides).unwrap();
                let expected = recipe.fit_with_overrides(&serial, overrides).unwrap();
                check(
                    got.scales().unwrap().to_vec(),
                    expected.scales().unwrap().to_vec(),
                );
            }
        });
}

#[cfg(feature = "parallel")]
pub fn parallel_scatter_data() -> (usize, usize, Vec<usize>, Vec<usize>, Vec<f64>) {
    let (n, p) = (2049, 512);
    let mut offsets = vec![0];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for j in 0..p {
        let count = if j < p / 4 { n } else { (j % 7) * 192 };
        indices.extend((0..count).map(|i| i * n / count));
        values.extend((0..count).map(|i| ((i + j) % 17) as f64 / 8.0 - 1.0));
        offsets.push(indices.len());
    }
    (n, p, offsets, indices, values)
}

#[cfg(feature = "parallel")]
pub fn check_parallel_scatter<C, R, V>(csc: &C, csr: &R)
where
    C: MatVecInto<V> + lazymatrix::MatVecScaledInto<V, V, f64> + Sync,
    R: MatTransposeVecInto<V> + lazymatrix::MatTransposeVecScaledInto<V, V, f64> + Sync,
    V: Clone
        + DotSlice<f64>
        + ElemDivAssign<f64>
        + SubScalarAssign<f64>
        + SumEntries<f64>
        + ScaledSubSlice<f64>
        + lazymatrix::VectorOwned<f64, Owned = V>
        + lazymatrix::VectorViewMut<f64>
        + Send
        + Sync,
{
    use lazymatrix::{Execution, MatTransposeVecScaledInto, MatVecScaledInto};

    let input = V::owned_from_fn(csc.ncols(), |i| (i % 7) as f64 / 8.0 - 0.25);
    let csc_serial = csc.with_execution(Execution::serial());
    let csr_serial = csr.with_execution(Execution::serial());
    rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap()
        .install(|| {
            for (alpha, beta) in [(0.0, -0.5), (1.0, 0.0), (-2.0, 0.5)] {
                let initial = if beta == 0.0 { f64::NAN } else { -2.0 };
                let mut out = V::owned_from_fn(csc.nrows(), |_| initial);
                let mut expected = out.clone();
                csc_serial
                    .matvec_scaled_into(alpha, &input, beta, &mut expected)
                    .unwrap();
                csc.matvec_scaled_into(alpha, &input, beta, &mut out)
                    .unwrap();
                assert_close(
                    out.contiguous_values().unwrap(),
                    expected.contiguous_values().unwrap(),
                    1e-10,
                );

                let mut out = V::owned_from_fn(csr.ncols(), |_| initial);
                let mut expected = out.clone();
                csr_serial
                    .mat_transpose_vec_scaled_into(alpha, &input, beta, &mut expected)
                    .unwrap();
                csr.mat_transpose_vec_scaled_into(alpha, &input, beta, &mut out)
                    .unwrap();
                assert_close(
                    out.contiguous_values().unwrap(),
                    expected.contiguous_values().unwrap(),
                    1e-10,
                );
            }

            let csc = LazyMatrix::from_column_parts(
                csc,
                Some(vec![0.25; csc.ncols()]),
                Some(vec![2.0; csc.ncols()]),
            );
            let csr = LazyMatrix::from_column_parts(
                csr,
                Some(vec![0.25; csr.ncols()]),
                Some(vec![2.0; csr.ncols()]),
            );
            let mut out = V::owned_from_fn(csc.nrows(), |_| f64::NAN);
            let mut expected = out.clone();
            (&csc)
                .with_execution(Execution::serial())
                .matvec_into(&input, &mut expected)
                .unwrap();
            csc.matvec_into(&input, &mut out).unwrap();
            assert_close(
                out.contiguous_values().unwrap(),
                expected.contiguous_values().unwrap(),
                1e-10,
            );
            (&csr)
                .with_execution(Execution::serial())
                .mat_transpose_vec_into(&input, &mut expected)
                .unwrap();
            csr.mat_transpose_vec_into(&input, &mut out).unwrap();
            assert_close(
                out.contiguous_values().unwrap(),
                expected.contiguous_values().unwrap(),
                1e-10,
            );
        });
}

#[cfg(feature = "parallel")]
pub fn check_parallel_forward<M, V>(matrix: &M)
where
    M: MatVec<V> + MatVecInto<V> + lazymatrix::MatVecScaledInto<V, V, f64> + Sync,
    V: Clone
        + DotSlice<f64>
        + ElemDivAssign<f64>
        + SubScalarAssign<f64>
        + lazymatrix::VectorOwned<f64, Owned = V>
        + lazymatrix::VectorViewMut<f64>
        + Send
        + Sync,
{
    use lazymatrix::{Execution, MatVecScaledInto};

    let (n, p) = (matrix.nrows(), matrix.ncols());
    let input = V::owned_from_fn(p, |j| (j % 7) as f64 - 2.0);
    let assert_result = |actual: &V, expected: &V| {
        assert_close(
            actual.contiguous_values().unwrap(),
            expected.contiguous_values().unwrap(),
            1e-10,
        );
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap()
        .install(|| {
            for (centers, scales) in [
                (None, None),
                (Some(vec![0.25; p]), None),
                (None, Some(vec![-2.0; p])),
                (Some(vec![0.25; p]), Some(vec![-2.0; p])),
            ] {
                let parallel = LazyMatrix::from_column_parts(matrix, centers, scales);
                let serial = (&parallel).with_execution(Execution::serial());
                let expected = serial.matvec(&input).unwrap();
                assert_result(&parallel.matvec(&input).unwrap(), &expected);
                let mut out = V::owned_from_fn(n, |_| f64::NAN);
                parallel.matvec_into(&input, &mut out).unwrap();
                assert_result(&out, &expected);

                let mut scratch = V::owned_from_fn(p, |_| f64::NAN);
                for (alpha, beta) in [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (2.0, -0.5)] {
                    let initial = if beta == 0.0 { f64::NAN } else { 2.0 };
                    let mut out = V::owned_from_fn(n, |_| initial);
                    let mut expected = out.clone();
                    serial
                        .matvec_scaled_into(alpha, &input, beta, &mut expected)
                        .unwrap();
                    parallel
                        .matvec_scaled_into(alpha, &input, beta, &mut out)
                        .unwrap();
                    assert_result(&out, &expected);
                    let mut out = V::owned_from_fn(n, |_| initial);
                    parallel
                        .matvec_scaled_with_workspace(alpha, &input, beta, &mut out, &mut scratch)
                        .unwrap();
                    assert_result(&out, &expected);
                }
            }
        });
}

#[cfg(feature = "parallel")]
pub fn check_parallel_gram<M>(matrix: M, centered: bool)
where
    M: lazymatrix::WeightedGramKernel<f64> + Sync,
{
    use lazymatrix::WeightedGramInto;

    let (n, p) = (matrix.nrows(), matrix.ncols());
    let centers = centered.then(|| (0..p).map(|j| (j % 5) as f64).collect());
    let scales = (0..p).map(|j| 1.0 + (j % 3) as f64).collect();
    let lazy = LazyMatrix::from_column_parts(matrix, centers, Some(scales));
    let weights: Vec<_> = (0..n).map(|i| (i % 7) as f64 - 2.5).collect();

    let gram = |execution| {
        let mut out = GramOutput(vec![vec![f64::NAN; p]; p]);
        (&lazy)
            .with_execution(execution)
            .weighted_gram_into(&weights, &mut out)
            .unwrap();
        out.0
    };
    let pool = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    };
    let reference = pool(1).install(|| gram(lazymatrix::Execution::default()));
    // Share a matrix and worker budget, as concurrent folds can do.
    let (serial, automatic) = pool(4).install(|| {
        rayon::join(
            || gram(lazymatrix::Execution::serial()),
            || gram(lazymatrix::Execution::default()),
        )
    });
    for actual in [serial, automatic] {
        for (i, (expected, actual)) in reference.iter().zip(actual).enumerate() {
            for (j, (&expected, actual)) in expected.iter().zip(actual).enumerate() {
                if expected.is_nan() {
                    assert!(actual.is_nan(), "Gram entry ({i}, {j}) should be NaN");
                } else {
                    assert_eq!(
                        expected.to_bits(),
                        actual.to_bits(),
                        "Gram entry ({i}, {j})"
                    );
                }
            }
        }
    }
}

pub fn assert_gram(actual: &GramOutput, normalized: &[Vec<f64>], weights: &[f64]) {
    for j in 0..actual.ncols() {
        for k in 0..actual.ncols() {
            // Kernels mirror the upper triangle, including when finite values overflow.
            let (left, right) = (j.min(k), j.max(k));
            let expected: f64 = normalized
                .iter()
                .zip(weights)
                .map(|(row, w)| (row[left] * w) * row[right])
                .sum();
            let value = actual.0[j][k];
            if expected.is_nan() {
                assert!(value.is_nan(), "({j}, {k}): {value} should be NaN");
            } else if expected.is_infinite() {
                assert_eq!(value, expected);
            } else {
                assert!(
                    value.is_finite(),
                    "({j}, {k}): {value} should be {expected}"
                );
                approx::assert_relative_eq!(value, expected, epsilon = 1e-10, max_relative = 1e-10);
            }
            if !value.is_nan() {
                assert_eq!(value, actual.0[k][j]);
            }
        }
    }
}

/// Check weighted sums and both Gram triangles against logical dense entries.
pub fn check_normalized_weighted<M>(matrix: &M, normalized: &[Vec<f64>])
where
    M: lazymatrix::WeightedGramInto<f64> + lazymatrix::WeightedColumnSumsInto<f64>,
{
    let n = matrix.nrows();
    let p = matrix.ncols();
    for kind in 0..5 {
        let weights: Vec<_> = (0..n)
            .map(|i| match kind {
                0 => 1.,
                1 => [0., -0.5, 2.][i % 3],
                2 => [1e16, 1., -1e16, 2.][i % 4],
                3 => [f64::INFINITY, 0., f64::NEG_INFINITY][i % 3],
                _ => [1., f64::NAN][i % 2],
            })
            .collect();
        let mut out = GramOutput(vec![vec![f64::NAN; p]; p]);
        let mut sums = vec![f64::NAN; p];
        // Slice inputs and outputs exercise the unsized vector contracts.
        matrix
            .weighted_gram_into(weights.as_slice(), &mut out)
            .unwrap();
        matrix
            .weighted_column_sums_into(weights.as_slice(), sums.as_mut_slice())
            .unwrap();
        assert_gram(&out, normalized, &weights);
        for (j, &value) in sums.iter().enumerate() {
            let expected: f64 = normalized.iter().zip(&weights).map(|(r, w)| r[j] * w).sum();
            if expected.is_nan() {
                assert!(value.is_nan(), "column {j}: {value} should be NaN");
            } else if expected.is_infinite() {
                assert_eq!(value, expected);
            } else {
                approx::assert_relative_eq!(value, expected, epsilon = 1e-10, max_relative = 1e-10);
            }
        }
    }
}

pub fn run_gram_suite<M>(build: impl Fn(&TestMatrix) -> M)
where
    M: lazymatrix::WeightedGramInto<f64>
        + lazymatrix::WeightedGramKernel<f64>
        + lazymatrix::WeightedColumnSumsInto<f64>
        + lazymatrix::WeightedColumnSumsKernel<f64>
        + ColumnStats<f64>,
{
    use lazymatrix::{WeightedColumnSumsInto, WeightedGramInto};
    run_intercept_gram_suite(&build);

    for (n, p, density) in [
        (19, 5, 0.2),
        (7, 3, 1.0),
        (0, 3, 0.0),
        (5, 0, 0.0),
        (5, 3, 0.0),
    ] {
        let tm = random_matrix(789, n, p, density);
        let matrix = build(&tm);
        let weights: Vec<_> = (0..n).map(|i| (i % 5) as f64 - 2.0).collect();
        let mut out = GramOutput(vec![vec![f64::NAN; p]; p]);
        matrix.weighted_gram_into(&weights, &mut out).unwrap();
        assert_gram(&out, &tm.dense, &weights);
        let mut sums = vec![f64::NAN; p];
        matrix
            .weighted_column_sums_into(&weights, &mut sums)
            .unwrap();
        for (j, &sum) in sums.iter().enumerate() {
            let expected: f64 = (0..n).map(|i| tm.dense[i][j] * weights[i]).sum();
            approx::assert_abs_diff_eq!(sum, expected, epsilon = 1e-10);
        }
        for center in [
            Centering::None,
            Centering::Mean,
            Centering::Min,
            Centering::Median,
        ] {
            for scale in [
                Scaling::None,
                Scaling::Sd { df: 0 },
                Scaling::Sd { df: 1 },
                Scaling::L1,
                Scaling::L2,
                Scaling::MaxAbs,
                Scaling::Range,
                Scaling::QuantileRange {
                    range: QuantileRange::default(),
                    unit_variance: false,
                },
                Scaling::QuantileRange {
                    range: QuantileRange::default(),
                    unit_variance: true,
                },
                Scaling::QuantileRange {
                    range: QuantileRange::new(0.1, 0.9),
                    unit_variance: true,
                },
            ] {
                let lazy =
                    LazyMatrix::new(&matrix, ColumnNormalization::new(center, scale)).unwrap();
                lazy.weighted_gram_into(&weights, &mut out).unwrap();
                let shared = lazy.normalization().view().apply(&matrix);
                shared.weighted_gram_into(&weights, &mut out).unwrap();
                let mut expected_sums = vec![f64::NAN; p];
                lazy.weighted_column_sums_into(&weights, &mut expected_sums)
                    .unwrap();
                shared
                    .weighted_column_sums_into(&weights, &mut sums)
                    .unwrap();
                assert_parameter_bits(Some(&sums), Some(&expected_sums));
                assert_gram(
                    &out,
                    &materialize(
                        &tm.dense,
                        lazy.normalization().centers(),
                        lazy.normalization().scales(),
                    ),
                    &weights,
                );
            }
        }
        let lazy = LazyMatrix::from_column_parts(&matrix, Some(vec![1.25; p]), Some(vec![-2.0; p]));
        lazy.weighted_gram_into(&weights, &mut out).unwrap();
        assert_gram(
            &out,
            &materialize(
                &tm.dense,
                lazy.normalization().centers(),
                lazy.normalization().scales(),
            ),
            &weights,
        );
        for scale in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let nonfinite = LazyMatrix::from_column_parts(&matrix, None, Some(vec![scale; p]));
            nonfinite.weighted_gram_into(&weights, &mut out).unwrap();
            assert_gram(
                &out,
                &materialize(&tm.dense, None, nonfinite.normalization().scales()),
                &weights,
            );
        }
        let bad_weights = vec![1.0; n + 1];
        out.0.iter_mut().for_each(|row| row.fill(42.0));
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                lazy.weighted_gram_into(&bad_weights, &mut out).unwrap();
            }))
            .is_err()
        );
        assert!(out.0.iter().flatten().all(|&v| v == 42.0));
        let mut wrong_out = GramOutput(vec![vec![42.0; p + 1]; p + 1]);
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                lazy.weighted_gram_into(&weights, &mut wrong_out).unwrap();
            }))
            .is_err()
        );
        assert!(wrong_out.0.iter().flatten().all(|&v| v == 42.0));
        for (c, s) in [
            (Some(vec![0.0; p + 1]), None),
            (None, Some(vec![1.0; p + 1])),
            (None, Some(vec![-0.0; p])),
        ] {
            if p == 0 && s.as_ref().is_some_and(Vec::is_empty) {
                continue;
            }
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    matrix
                        .weighted_gram_normalized_into(
                            &weights,
                            c.as_deref(),
                            s.as_deref(),
                            &mut out,
                        )
                        .unwrap();
                }))
                .is_err()
            );
            assert!(out.0.iter().flatten().all(|&v| v == 42.0));
        }
    }

    let tm = random_matrix(518, 300, 37, 0.1);
    let tiled =
        LazyMatrix::from_column_parts(build(&tm), Some(vec![0.5; 37]), Some(vec![-2.0; 37]));
    let weights = random_vec(519, 300);
    let mut out = GramOutput(vec![vec![f64::NAN; 37]; 37]);
    tiled.weighted_gram_into(&weights, &mut out).unwrap();
    assert_gram(
        &out,
        &materialize(
            &tm.dense,
            tiled.normalization().centers(),
            tiled.normalization().scales(),
        ),
        &weights,
    );
    let mut nonfinite_weights = weights;
    nonfinite_weights[0] = f64::NAN;
    tiled
        .weighted_gram_into(&nonfinite_weights, &mut out)
        .unwrap();
    assert!(out.0.iter().flatten().all(|x| x.is_nan()));

    let dense: Vec<Vec<_>> = (0..35)
        .map(|i| {
            (0..17)
                .map(|j| 1e12 + (i % 5) as f64 - (j % 3) as f64)
                .collect()
        })
        .collect();
    let triplets = dense
        .iter()
        .enumerate()
        .flat_map(|(i, row)| row.iter().enumerate().map(move |(j, &v)| (i, j, v)))
        .collect();
    let tm = TestMatrix {
        nrows: 35,
        ncols: 17,
        dense,
        triplets,
    };
    let tiled = LazyMatrix::from_column_parts(build(&tm), Some(vec![1e12; 17]), None);
    let mut out = GramOutput(vec![vec![f64::NAN; 17]; 17]);
    tiled.weighted_gram_into(&[1.0; 35], &mut out).unwrap();
    assert_gram(
        &out,
        &materialize(&tm.dense, tiled.normalization().centers(), None),
        &[1.0; 35],
    );

    let cases = [
        (vec![vec![1e12, -1e12]; 4], vec![1e12, -1e12], vec![1.0; 4]),
        (
            vec![
                vec![1e12 - 2.0, 1e12 + 1.0],
                vec![1e12 - 1.0, 1e12 - 2.0],
                vec![1e12 + 1.0, 1e12 + 2.0],
                vec![1e12 + 2.0, 1e12 - 1.0],
            ],
            vec![1e12; 2],
            vec![1.0; 4],
        ),
        (
            vec![vec![1e12, 1e12], vec![0.0, 0.0]],
            vec![1e12; 2],
            vec![1e16, 1.0],
        ),
        (
            vec![vec![0.0, 2.0], vec![3.0, 0.0]],
            vec![0.0; 2],
            vec![f64::INFINITY, 1.0],
        ),
        (
            vec![vec![f64::INFINITY, 0.0], vec![0.0, 1.0]],
            vec![0.0; 2],
            vec![0.0, 1.0],
        ),
        (
            vec![vec![0.0, 2.0], vec![3.0, 0.0]],
            vec![f64::NAN, f64::INFINITY],
            vec![1.0; 2],
        ),
        (
            vec![vec![f64::MAX, 0.0], vec![0.0, 1.0]],
            vec![0.0; 2],
            vec![2.0, 1.0],
        ),
    ];
    for (dense, centers, weights) in cases {
        let triplets = dense
            .iter()
            .enumerate()
            .flat_map(|(i, row)| {
                row.iter()
                    .enumerate()
                    .filter_map(move |(j, &v)| (v != 0.0).then_some((i, j, v)))
            })
            .collect();
        let tm = TestMatrix {
            nrows: dense.len(),
            ncols: 2,
            dense,
            triplets,
        };
        let lazy = LazyMatrix::from_column_parts(build(&tm), Some(centers), None);
        let mut out = GramOutput(vec![vec![f64::NAN; 2]; 2]);
        lazy.weighted_gram_into(&weights, &mut out).unwrap();
        assert_gram(
            &out,
            &materialize(
                &tm.dense,
                lazy.normalization().centers(),
                lazy.normalization().scales(),
            ),
            &weights,
        );
    }
}

/// Generate a reproducible sparse matrix with the given nonzero `density`.
pub fn random_matrix(seed: u64, nrows: usize, ncols: usize, density: f64) -> TestMatrix {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut dense = vec![vec![0.0; ncols]; nrows];
    let mut triplets = Vec::new();
    for (i, row) in dense.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            if rng.random::<f64>() < density {
                let v: f64 = rng.random_range(-2.0..2.0);
                if v != 0.0 {
                    *cell = v;
                    triplets.push((i, j, v));
                }
            }
        }
    }
    TestMatrix {
        nrows,
        ncols,
        dense,
        triplets,
    }
}

/// A reproducible random vector with entries in `[-1.5, 1.5)`.
pub fn random_vec(seed: u64, n: usize) -> Vec<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..n).map(|_| rng.random_range(-1.5..1.5)).collect()
}

/// Materialize `X̃ = (X − 1cᵀ)S⁻¹` densely.
pub fn materialize(
    dense: &[Vec<f64>],
    centers: Option<&[f64]>,
    scales: Option<&[f64]>,
) -> Vec<Vec<f64>> {
    dense
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .map(|(j, &x)| {
                    let mut x = x;
                    if let Some(c) = centers {
                        x -= c[j];
                    }
                    if let Some(s) = scales {
                        x /= s[j];
                    }
                    x
                })
                .collect()
        })
        .collect()
}

pub fn dense_matvec(m: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    m.iter()
        .map(|row| row.iter().zip(v).map(|(a, b)| a * b).sum())
        .collect()
}

pub fn dense_tmatvec(m: &[Vec<f64>], u: &[f64]) -> Vec<f64> {
    let ncols = m.first().map_or(0, Vec::len);
    (0..ncols)
        .map(|j| m.iter().zip(u).map(|(row, &uu)| row[j] * uu).sum())
        .collect()
}

pub fn dense_transpose(m: &[Vec<f64>], ncols: usize) -> Vec<Vec<f64>> {
    (0..ncols)
        .map(|j| m.iter().map(|row| row[j]).collect())
        .collect()
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn assert_close(a: &[f64], b: &[f64], eps: f64) {
    assert_eq!(
        a.len(),
        b.len(),
        "length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    for (x, y) in a.iter().zip(b) {
        approx::assert_abs_diff_eq!(x, y, epsilon = eps);
    }
}

const EPS: f64 = 1e-10;

/// Check row fitting independently of storage layout and vector backend.
pub fn run_row_normalization_suite<M, V>(
    build: impl Fn(&TestMatrix) -> M,
    to_v: impl Fn(&[f64]) -> V,
) where
    M: lazymatrix::RowStats<f64>
        + lazymatrix::RowNormalizationKernel<f64>
        + lazymatrix::MatrixTraversal<f64>,
    V: lazymatrix::VectorOwned<f64, Owned = V> + lazymatrix::VectorViewMut<f64>,
{
    use lazymatrix::RowNormalization;
    let mut cases: Vec<_> = [
        (7, 3, 0.4),
        (3, 7, 1.0),
        (0, 3, 0.0),
        (4, 0, 0.0),
        (0, 0, 0.0),
        (4, 1, 1.0),
        (3, 5, 0.0),
    ]
    .into_iter()
    .map(|(n, p, density)| random_matrix(423, n, p, density))
    .collect();
    cases.push(matrix_from_dense(vec![
        vec![0.0; 3],
        vec![3.0; 3],
        vec![-2.0, 0.0, 2.0],
    ]));
    cases.push(matrix_from_dense(vec![
        vec![f64::NAN, 1.0, 0.0],
        vec![f64::INFINITY, 1.0, 0.0],
        vec![f64::NEG_INFINITY, 0.0, f64::INFINITY],
        vec![f64::INFINITY; 3],
    ]));
    for tm in cases {
        let data = build(&tm);
        check_row_normalization(&data, &tm.dense, &to_v);
        check_row_submatrices(&data, &tm.dense, &to_v);
    }
    let constants: Vec<_> = (0..33).map(|i| [0.1, f64::MAX, 0.0][i % 3]).collect();
    let tm = matrix_from_dense(constants.iter().map(|&value| vec![value; 17]).collect());
    check_constant_row_stats(&build(&tm), &constants);
    let tm = matrix_from_dense(vec![
        vec![f64::NAN, 1.0, 2.0, f64::INFINITY],
        vec![f64::INFINITY, 3.0, 5.0, f64::NAN],
        vec![f64::NAN; 4],
    ]);
    let data = build(&tm);
    let explicit = LazyMatrix::from_row_parts(&data, Some(vec![0.5; 3]), Some(vec![-2.0; 3]));
    check_normalized_weighted(
        &explicit,
        &materialize_rows(&tm.dense, Some(&[0.5; 3]), Some(&[-2.0; 3])),
    );
    check_frozen_submatrices(
        &explicit,
        &materialize_rows(&tm.dense, Some(&[0.5; 3]), Some(&[-2.0; 3])),
        &to_v,
    );
    let tm = matrix_from_dense(vec![vec![1e16, 1e16 + 2.0, 1e16 + 4.0, 1e16 + 6.0]]);
    let robust = LazyMatrix::new(build(&tm), RowNormalization::robust()).unwrap();
    assert_eq!(robust.normalization().centers().unwrap(), &[1e16 + 4.0]);
    assert_eq!(robust.normalization().scales().unwrap(), &[3.0]);
    check_row_normalized_products(
        &robust,
        &[vec![-4.0 / 3.0, -2.0 / 3.0, 0.0, 2.0 / 3.0]],
        &to_v,
    );
    let tm = matrix_from_dense(vec![vec![-f64::MAX, f64::MAX]]);
    let robust = LazyMatrix::new(build(&tm), RowNormalization::robust()).unwrap();
    assert_eq!(robust.normalization().centers().unwrap(), &[0.0]);
    assert_eq!(robust.normalization().scales().unwrap(), &[f64::MAX]);
    check_row_normalized_products(&robust, &[vec![-1.0, 1.0]], &to_v);
}

/// Check selections against the full fitted row transformation, without refitting.
pub fn check_row_submatrices<M, V>(matrix: &M, raw: &[Vec<f64>], to_v: impl Fn(&[f64]) -> V)
where
    M: lazymatrix::RowStats<f64> + lazymatrix::MatrixTraversal<f64>,
    V: lazymatrix::VectorOwned<f64, Owned = V> + lazymatrix::VectorViewMut<f64>,
{
    for spec in [
        lazymatrix::RowNormalization::standardize(),
        lazymatrix::RowNormalization::robust(),
        lazymatrix::RowNormalization::new(Centering::Min, Scaling::L2),
        lazymatrix::RowNormalization::default(),
    ] {
        let (centers, scales) = row_normalization_oracle(raw, spec);
        let normalized = materialize_rows(raw, centers.as_deref(), scales.as_deref());
        let fitted = spec.fit(matrix).unwrap();
        let parent = fitted.view().apply_frozen(matrix);
        check_normalized_weighted(&parent, &normalized);
        check_frozen_submatrices(&parent, &normalized, &to_v);
        let parent = fitted.apply_frozen(matrix);
        check_normalized_weighted(&parent, &normalized);
        check_frozen_submatrices(&parent, &normalized, &to_v);
    }
}

/// Verify rectangular products of a frozen logical operator against selected entries.
pub fn check_frozen_submatrices<O, V>(
    operator: &O,
    normalized: &[Vec<f64>],
    to_v: impl Fn(&[f64]) -> V,
) where
    O: lazymatrix::RectangularProducts<Scalar = f64> + ?Sized,
    V: lazymatrix::VectorOwned<f64, Owned = V> + lazymatrix::VectorViewMut<f64>,
{
    use lazymatrix::{MatTransposeVecScaledInto, MatVecScaledInto, Submatrix};
    let (n, p) = (operator.nrows(), operator.ncols());
    for (rows, cols) in [
        (0..n, 0..p),
        (n.min(1)..n, p.min(1)..p),
        (0..n.min(2), p.min(1)..p.min(3)),
        (n..n, 0..p),
        (0..n, p..p),
        (n..n, p..p),
    ] {
        let view = Submatrix::new(operator, rows.clone(), cols.clone());
        let nested = {
            let outer = Submatrix::new(operator, rows.start..n, cols.start..p);
            outer.submatrix(0..rows.len(), 0..cols.len())
        };
        assert!(std::ptr::eq(view.as_inner(), operator));
        assert!(std::ptr::eq(nested.as_inner(), operator));
        assert_eq!(nested.row_range(), rows);
        assert_eq!(nested.column_range(), cols);
        let x: Vec<_> = (0..cols.len()).map(|j| 0.5 - j as f64 / 3.0).collect();
        let u: Vec<_> = (0..rows.len()).map(|i| i as f64 / 4.0 - 0.75).collect();
        let expected: Vec<f64> = rows
            .clone()
            .map(|i| {
                cols.clone()
                    .enumerate()
                    .map(|(j, col)| normalized[i][col] * x[j])
                    .sum()
            })
            .collect();
        let expected_t: Vec<f64> = cols
            .clone()
            .map(|j| {
                rows.clone()
                    .enumerate()
                    .map(|(i, row)| normalized[row][j] * u[i])
                    .sum()
            })
            .collect();
        let (x, u) = (to_v(&x), to_v(&u));
        let actual = view.matvec(&x).unwrap();
        let actual_t = view.mat_transpose_vec(&u).unwrap();
        let assert_values = |actual: &V, expected: &[f64]| {
            let values: Vec<_> = (0..actual.len()).map(|i| actual.get(i)).collect();
            assert_quantile_values(&values, expected, 1e-9);
        };
        assert_values(&actual, &expected);
        assert_values(&actual_t, &expected_t);
        assert_values(&nested.matvec(&x).unwrap(), &expected);
        assert_values(&nested.mat_transpose_vec(&u).unwrap(), &expected_t);
        let transpose = Transpose::new(&view);
        assert_values(&transpose.matvec(&u).unwrap(), &expected_t);
        assert_values(&transpose.mat_transpose_vec(&x).unwrap(), &expected);
        let mut out = to_v(&vec![f64::NAN; rows.len()]);
        let mut out_t = to_v(&vec![f64::NAN; cols.len()]);
        view.matvec_into(&x, &mut out).unwrap();
        view.mat_transpose_vec_into(&u, &mut out_t).unwrap();
        assert_values(&out, &expected);
        assert_values(&out_t, &expected_t);
        for (alpha, beta) in [(1.0, 0.0), (-0.5, 2.0), (0.0, 0.0), (0.0, -2.0)] {
            let old = if beta == 0.0 { f64::NAN } else { 3.0 };
            let mut out = to_v(&vec![old; rows.len()]);
            let mut out_t = to_v(&vec![old; cols.len()]);
            view.matvec_scaled_into(alpha, &x, beta, &mut out).unwrap();
            view.mat_transpose_vec_scaled_into(alpha, &u, beta, &mut out_t)
                .unwrap();
            let scaled = |values: &[f64]| {
                values
                    .iter()
                    .map(|&value| {
                        let product = if alpha == 0.0 { 0.0 } else { alpha * value };
                        product + if beta == 0.0 { 0.0 } else { beta * old }
                    })
                    .collect::<Vec<_>>()
            };
            assert_values(&out, &scaled(&expected));
            assert_values(&out_t, &scaled(&expected_t));
        }
        if expected.iter().chain(&expected_t).all(|v| v.is_finite()) {
            let lhs: f64 = (0..u.len()).map(|i| actual.get(i) * u.get(i)).sum();
            let rhs: f64 = (0..x.len()).map(|j| actual_t.get(j) * x.get(j)).sum();
            approx::assert_abs_diff_eq!(lhs, rhs, epsilon = 1e-9);
        }
    }
}

/// Compare row statistics and products with a dense oracle, including borrowed storage.
pub fn check_row_normalization<M, V>(matrix: &M, raw: &[Vec<f64>], to_v: impl Fn(&[f64]) -> V)
where
    M: lazymatrix::RowStats<f64> + lazymatrix::RowNormalizationKernel<f64>,
    V: lazymatrix::VectorOwned<f64, Owned = V> + lazymatrix::VectorViewMut<f64>,
{
    use lazymatrix::RowNormalization;
    for center in [
        Centering::None,
        Centering::Mean,
        Centering::Min,
        Centering::Median,
    ] {
        for scale in [
            Scaling::None,
            Scaling::Sd { df: 0 },
            Scaling::Sd { df: 1 },
            Scaling::Sd { df: matrix.ncols() },
            Scaling::L1,
            Scaling::L2,
            Scaling::MaxAbs,
            Scaling::Range,
            Scaling::QuantileRange {
                range: QuantileRange::default(),
                unit_variance: false,
            },
            Scaling::QuantileRange {
                range: QuantileRange::new(0.1, 0.9),
                unit_variance: false,
            },
            Scaling::QuantileRange {
                range: QuantileRange::new(0.0, 1.0),
                unit_variance: false,
            },
            Scaling::QuantileRange {
                range: QuantileRange::default(),
                unit_variance: true,
            },
            Scaling::QuantileRange {
                range: QuantileRange::new(0.1, 0.9),
                unit_variance: true,
            },
        ] {
            let spec = RowNormalization::new(center, scale);
            let params = spec.fit(&matrix).unwrap();
            assert_eq!(params.nrows(), matrix.nrows());
            let lazy = LazyMatrix::from_parts(&matrix, params);
            let (centers, scales) = row_normalization_oracle(raw, spec);
            assert_eq!(lazy.normalization().centers().is_some(), centers.is_some());
            assert_eq!(lazy.normalization().scales().is_some(), scales.is_some());
            if let Some(expected) = &centers {
                assert_quantile_values(lazy.normalization().centers().unwrap(), expected, EPS);
            }
            if let Some(expected) = &scales {
                assert_quantile_values(lazy.normalization().scales().unwrap(), expected, EPS);
            }
            check_row_normalized_products(
                &lazy,
                &materialize_rows(raw, centers.as_deref(), scales.as_deref()),
                &to_v,
            );
            let shared = lazy.normalization().view().apply_frozen(&matrix);
            check_row_normalized_products(
                &shared,
                &materialize_rows(raw, centers.as_deref(), scales.as_deref()),
                &to_v,
            );
        }
    }
    for centers in [None, Some(vec![0.75; matrix.nrows()])] {
        for scales in [
            None,
            Some(vec![-2.0; matrix.nrows()]),
            Some(vec![f64::INFINITY; matrix.nrows()]),
            Some(vec![f64::NAN; matrix.nrows()]),
        ] {
            let lazy = LazyMatrix::from_row_parts(&matrix, centers.clone(), scales.clone());
            check_row_normalized_products(
                &lazy,
                &materialize_rows(raw, centers.as_deref(), scales.as_deref()),
                &to_v,
            );
            let shared = lazy.normalization().view().apply_frozen(&matrix);
            check_row_normalized_products(
                &shared,
                &materialize_rows(raw, centers.as_deref(), scales.as_deref()),
                &to_v,
            );
        }
    }
}

/// Fit dense views and preserve variation around large row offsets.
pub fn check_row_normalization_view<M, V>(matrix: &M, to_v: impl Fn(&[f64]) -> V)
where
    M: lazymatrix::MatrixRead<f64>
        + lazymatrix::RowStats<f64>
        + lazymatrix::RowNormalizationKernel<f64>,
    V: lazymatrix::VectorOwned<f64, Owned = V> + lazymatrix::VectorViewMut<f64>,
{
    pipeline::check_dense_pipeline_view(matrix, &to_v);
    use lazymatrix::RowNormalization;
    let raw: Vec<Vec<_>> = (0..matrix.nrows())
        .map(|i| (0..matrix.ncols()).map(|j| matrix.get(i, j)).collect())
        .collect();
    for spec in [
        RowNormalization::standardize(),
        RowNormalization::min_max(),
        RowNormalization::robust(),
    ] {
        let (centers, scales) = row_normalization_oracle(&raw, spec);
        let lazy = LazyMatrix::new(matrix, spec).unwrap();
        assert_quantile_values(
            lazy.normalization().centers().unwrap(),
            centers.as_ref().unwrap(),
            EPS,
        );
        assert_quantile_values(
            lazy.normalization().scales().unwrap(),
            scales.as_ref().unwrap(),
            EPS,
        );
        check_row_normalized_products(
            &lazy,
            &materialize_rows(&raw, centers.as_deref(), scales.as_deref()),
            &to_v,
        );
    }
    let centers = vec![1e12; matrix.nrows()];
    let scales: Vec<_> = (0..matrix.nrows())
        .map(|i| if i % 2 == 0 { 1.3 } else { -2.7 })
        .collect();
    let normalized = materialize_rows(&raw, Some(&centers), Some(&scales));
    let lazy = LazyMatrix::from_row_parts(matrix, Some(centers), Some(scales));
    check_row_normalized_products(&lazy, &normalized, to_v);
}

fn row_normalization_oracle(
    raw: &[Vec<f64>],
    spec: lazymatrix::RowNormalization,
) -> lazymatrix::RowNormalizationStats<f64> {
    let mean = |row: &[f64]| {
        if let Some(first) = row
            .first()
            .copied()
            .filter(|first| first.is_finite() && row.iter().all(|value| *value == *first))
        {
            0.0 + first
        } else {
            row.iter().sum::<f64>() / row.len() as f64
        }
    };
    let min = |row: &[f64]| {
        if row.is_empty() || row.iter().any(|v| v.is_nan()) {
            f64::NAN
        } else {
            row.iter().copied().fold(f64::INFINITY, f64::min)
        }
    };
    let max = |row: &[f64]| {
        if row.is_empty() || row.iter().any(|v| v.is_nan()) {
            f64::NAN
        } else {
            row.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        }
    };
    let centers: Option<Vec<_>> = (spec.center != Centering::None).then(|| {
        raw.iter()
            .map(|row| match spec.center {
                Centering::Mean => mean(row),
                Centering::Min => min(row),
                Centering::Median => sorted_quantile(row, 0.5),
                Centering::None => unreachable!(),
            })
            .collect()
    });
    let scales = (spec.scale != Scaling::None).then(|| {
        raw.iter()
            .enumerate()
            .map(|(i, row)| {
                let centered: Vec<_> = row
                    .iter()
                    .map(|&v| centers.as_ref().map_or(v, |c| v - c[i]))
                    .collect();
                let scale = match spec.scale {
                    Scaling::Sd { df } => {
                        let center = mean(row);
                        let variance = row.iter().map(|v| (v - center).powi(2)).sum::<f64>();
                        if row.len() <= df {
                            f64::NAN
                        } else {
                            (variance / (row.len() - df) as f64).sqrt()
                        }
                    }
                    Scaling::Range => max(row) - min(row),
                    Scaling::QuantileRange {
                        range: q,
                        unit_variance,
                    } => {
                        let range =
                            sorted_quantile(row, q.upper()) - sorted_quantile(row, q.lower());
                        if unit_variance {
                            range / normal_range_reference(q)
                        } else {
                            range
                        }
                    }
                    Scaling::L1 => centered.iter().map(|v| v.abs()).sum(),
                    Scaling::L2 => centered.iter().map(|v| v * v).sum::<f64>().sqrt(),
                    Scaling::MaxAbs => {
                        if centered.iter().any(|v| v.is_nan()) {
                            f64::NAN
                        } else {
                            centered.iter().map(|v| v.abs()).fold(0.0, f64::max)
                        }
                    }
                    Scaling::None => unreachable!(),
                };
                if scale == 0.0 { 1.0 } else { scale }
            })
            .collect()
    });
    (centers, scales)
}

pub fn materialize_rows<F: lazymatrix::Scalar>(
    raw: &[Vec<F>],
    centers: Option<&[F]>,
    scales: Option<&[F]>,
) -> Vec<Vec<F>> {
    raw.iter()
        .enumerate()
        .map(|(i, row)| {
            row.iter()
                .map(|&value| {
                    let centered = centers.map_or(value, |c| value - c[i]);
                    scales.map_or(centered, |s| centered / s[i])
                })
                .collect()
        })
        .collect()
}

/// Compare row-normalized vector products against a materialized dense oracle.
pub fn check_row_normalized_products<M, V, F, S: AsRef<[F]>>(
    operator: &lazymatrix::LazyMatrix<M, lazymatrix::RowNormalizationParams<F, S>>,
    normalized: &[Vec<F>],
    to_v: impl Fn(&[F]) -> V,
) where
    M: lazymatrix::RowNormalizationKernel<F>,
    F: lazymatrix::Scalar + approx::RelativeEq<Epsilon = F>,
    V: lazymatrix::VectorOwned<F, Owned = V> + lazymatrix::VectorViewMut<F>,
{
    let tolerance = F::from_f64(EPS)
        .unwrap()
        .max(F::epsilon() * F::from_u32(64).unwrap());
    let coefficients: Vec<_> = (0..operator.ncols())
        .map(|j| F::from_f64((j % 3) as f64 - 1.0).unwrap())
        .collect();
    let observations: Vec<_> = (0..operator.nrows())
        .map(|i| F::from_f64((i % 4) as f64 - 1.5).unwrap())
        .collect();
    let forward: Vec<F> = normalized
        .iter()
        .map(|row| row.iter().zip(&coefficients).map(|(&v, &x)| v * x).sum())
        .collect();
    let transpose: Vec<F> = (0..operator.ncols())
        .map(|j| {
            normalized
                .iter()
                .zip(&observations)
                .map(|(row, &u)| row[j] * u)
                .sum()
        })
        .collect();
    let assert_values = |actual: &V, expected: &[F]| {
        assert_eq!(actual.len(), expected.len());
        for (i, &expected) in expected.iter().enumerate() {
            let actual = actual.get(i);
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else if expected.is_infinite() {
                assert_eq!(actual, expected);
            } else {
                approx::assert_relative_eq!(
                    actual,
                    expected,
                    epsilon = tolerance,
                    max_relative = tolerance
                );
            }
        }
    };
    let x = to_v(&coefficients);
    let u = to_v(&observations);
    let allocating_forward = operator.matvec(&x).unwrap();
    let allocating_transpose = operator.mat_transpose_vec(&u).unwrap();
    assert_values(&allocating_forward, &forward);
    assert_values(&allocating_transpose, &transpose);
    let transposed = Transpose::new(operator);
    assert_values(&transposed.matvec(&u).unwrap(), &transpose);
    assert_values(&transposed.mat_transpose_vec(&x).unwrap(), &forward);
    let mut out = to_v(&vec![F::nan(); operator.nrows()]);
    operator.matvec_into(&x, &mut out).unwrap();
    assert_values(&out, &forward);
    let mut out = to_v(&vec![F::nan(); operator.ncols()]);
    operator.mat_transpose_vec_into(&u, &mut out).unwrap();
    assert_values(&out, &transpose);
    use lazymatrix::{MatTransposeVecScaledInto, MatVecScaledInto};
    let mut scratch = to_v(&vec![F::nan(); operator.nrows()]);
    let mut scratch_t = to_v(&vec![F::nan(); operator.ncols()]);
    for alpha in [
        F::zero(),
        F::one(),
        F::from_f64(-0.75).unwrap(),
        F::infinity(),
    ] {
        for beta in [F::zero(), F::from_f64(0.5).unwrap()] {
            let old = if beta == F::zero() {
                F::nan()
            } else {
                F::from_f64(1.75).unwrap()
            };
            let mut out = to_v(&vec![old; operator.nrows()]);
            let mut out_t = to_v(&vec![old; operator.ncols()]);
            operator
                .matvec_scaled_into(alpha, &x, beta, &mut out)
                .unwrap();
            operator
                .mat_transpose_vec_scaled_into(alpha, &u, beta, &mut out_t)
                .unwrap();
            let mut workspace_out = to_v(&vec![old; operator.nrows()]);
            let mut workspace_out_t = to_v(&vec![old; operator.ncols()]);
            operator
                .matvec_scaled_with_workspace(alpha, &x, beta, &mut workspace_out, &mut scratch)
                .unwrap();
            operator
                .mat_transpose_vec_scaled_with_workspace(
                    alpha,
                    &u,
                    beta,
                    &mut workspace_out_t,
                    &mut scratch_t,
                )
                .unwrap();
            for (actual, expected, rounded) in [
                (&out, &forward, &allocating_forward),
                (&out_t, &transpose, &allocating_transpose),
                (&workspace_out, &forward, &allocating_forward),
                (&workspace_out_t, &transpose, &allocating_transpose),
            ] {
                let expected: Vec<_> = expected
                    .iter()
                    .enumerate()
                    .map(|(i, &product)| {
                        let product = if alpha.is_infinite() {
                            rounded.get(i)
                        } else {
                            product
                        };
                        let value = if alpha == F::zero() {
                            F::zero()
                        } else {
                            alpha * product
                        };
                        if beta == F::zero() {
                            value
                        } else {
                            value + beta * old
                        }
                    })
                    .collect();
                assert_values(actual, &expected);
            }
        }
    }
    if forward.iter().chain(&transpose).all(|v| v.is_finite()) {
        let lhs: F = forward
            .iter()
            .zip(&observations)
            .map(|(&a, &b)| a * b)
            .sum();
        let rhs: F = transpose
            .iter()
            .zip(&coefficients)
            .map(|(&a, &b)| a * b)
            .sum();
        approx::assert_relative_eq!(
            lhs,
            rhs,
            epsilon =
                tolerance * F::from_usize(10 * (operator.nrows() + operator.ncols() + 1)).unwrap(),
            max_relative = tolerance
        );
    }
}

/// Row norms, quantiles, large offsets, and entry-wise scaling work for f32.
pub fn run_row_normalization_f32_suite<M, V>(
    build: impl Fn(&[Vec<f32>]) -> M,
    to_v: impl Fn(&[f32]) -> V,
) where
    M: lazymatrix::RowStats<f32>
        + lazymatrix::RowNormalizationKernel<f32>
        + lazymatrix::MatrixTraversal<f32>,
    V: lazymatrix::VectorOwned<f32, Owned = V> + lazymatrix::VectorViewMut<f32>,
{
    use lazymatrix::RowNormalization;
    let raw = vec![vec![1e8_f32, 1e8 + 8.0, 1e8 + 16.0, 1e8 + 24.0]];
    for unit_variance in [false, true] {
        let spec = RowNormalization::new(
            Centering::Median,
            Scaling::QuantileRange {
                range: QuantileRange::new(0.125, 0.875),
                unit_variance,
            },
        );
        let lazy = LazyMatrix::new(build(&raw), spec).unwrap();
        let expected = if unit_variance {
            (18.0 / normal_range_reference(QuantileRange::new(0.125, 0.875))) as f32
        } else {
            18.0
        };
        approx::assert_relative_eq!(
            lazy.normalization().scales().unwrap()[0],
            expected,
            epsilon = 1e-6
        );
        check_row_normalized_products(
            &lazy,
            &materialize_rows(
                &raw,
                lazy.normalization().centers(),
                lazy.normalization().scales(),
            ),
            &to_v,
        );
    }
    let raw = vec![vec![1e38_f32, 1e38], vec![0.0, 0.0]];
    let lazy = LazyMatrix::from_row_parts(build(&raw), None, Some(vec![1e38, 1.0]));
    check_row_normalized_products(&lazy, &[vec![1.0, 1.0], vec![0.0, 0.0]], &to_v);
    check_normalized_weighted_f32(&lazy, &[vec![1.0, 1.0], vec![0.0, 0.0]]);
    let raw = vec![vec![100_001.0, 100_003.0], vec![3.0, 3.0]];
    let lazy = LazyMatrix::new(build(&raw), RowNormalization::standardize()).unwrap();
    assert_eq!(lazy.normalization().centers().unwrap(), &[100_002.0, 3.0]);
    assert_eq!(lazy.normalization().scales().unwrap(), &[1.0, 1.0]);
    check_row_normalized_products(&lazy, &[vec![-1.0, 1.0], vec![0.0, 0.0]], &to_v);
    check_normalized_weighted_f32(&lazy, &[vec![-1.0, 1.0], vec![0.0, 0.0]]);
    let constants: Vec<_> = (0..33).map(|i| [0.1_f32, f32::MAX, 0.0][i % 3]).collect();
    let raw: Vec<_> = constants.iter().map(|&value| vec![value; 17]).collect();
    check_constant_row_stats(&build(&raw), &constants);
}

fn check_constant_row_stats<F: lazymatrix::Scalar, M: lazymatrix::RowStats<F>>(
    matrix: &M,
    constants: &[F],
) {
    use lazymatrix::RowNormalization;
    let means = RowNormalization::new(Centering::Mean, Scaling::None);
    let (centers, scales) = matrix.row_normalization_stats(means).unwrap();
    assert_eq!(centers.unwrap(), constants);
    assert!(scales.is_none());
    for center in [Centering::None, Centering::Mean] {
        for df in [0, 1] {
            let recipe = RowNormalization::new(center, Scaling::Sd { df });
            let (centers, scales) = matrix.row_normalization_stats(recipe).unwrap();
            assert_eq!(
                centers.as_deref(),
                (center == Centering::Mean).then_some(constants)
            );
            assert_eq!(scales.unwrap(), vec![F::zero(); constants.len()]);
            let fitted = recipe.fit(matrix).unwrap();
            assert_eq!(fitted.scales().unwrap(), vec![F::one(); constants.len()]);
        }
    }
    let invalid_df = RowNormalization::new(Centering::Mean, Scaling::Sd { df: matrix.ncols() });
    assert!(
        matrix
            .row_normalization_stats(invalid_df)
            .unwrap()
            .1
            .unwrap()
            .iter()
            .all(|value| value.is_nan())
    );
}

fn check_normalized_weighted_f32<M>(matrix: &M, normalized: &[Vec<f32>])
where
    M: lazymatrix::WeightedGramInto<f32> + lazymatrix::WeightedColumnSumsInto<f32>,
{
    use lazymatrix::MatrixOwned;
    let weights: Vec<_> = (0..matrix.nrows())
        .map(|i| if i % 2 == 0 { 0.5_f32 } else { -2. })
        .collect();
    let p = matrix.ncols();
    let mut gram = MaterializeOutput::<f32>::zeros(p, p);
    let mut sums = vec![f32::NAN; p];
    matrix.weighted_gram_into(&weights, &mut gram).unwrap();
    matrix
        .weighted_column_sums_into(&weights, &mut sums)
        .unwrap();
    for j in 0..p {
        let sum: f32 = normalized
            .iter()
            .zip(&weights)
            .map(|(row, w)| row[j] * w)
            .sum();
        approx::assert_abs_diff_eq!(sums[j], sum, epsilon = 1e-6);
        for k in 0..p {
            let product: f32 = normalized
                .iter()
                .zip(&weights)
                .map(|(row, w)| (row[j] * w) * row[k])
                .sum();
            approx::assert_abs_diff_eq!(gram.values[j * p + k], product, epsilon = 1e-6);
        }
    }
}

/// Compare every dense product interface with entries normalized before summation.
pub fn run_dense_centered_product_suite<M, V>(
    build: impl Fn(&TestMatrix) -> M,
    to_v: impl Fn(&[f64]) -> V,
) where
    M: MatVec<V>
        + MatTransposeVec<V>
        + MatVecInto<V>
        + MatTransposeVecInto<V>
        + lazymatrix::MatVecScaledInto<V, V, f64>
        + lazymatrix::MatTransposeVecScaledInto<V, V, f64>,
    V: Clone
        + ElemDivAssign<f64>
        + DotSlice<f64>
        + SubScalarAssign<f64>
        + SumEntries<f64>
        + ScaledSubSlice<f64>
        + lazymatrix::VectorOwned<f64, Owned = V>
        + lazymatrix::VectorViewMut<f64>,
{
    for (rows, columns) in [
        (7, 3),
        (31, 33),
        (32, 32),
        (33, 31),
        (127, 129),
        (128, 128),
        (129, 127),
        (513, 37),
        (0, 3),
        (5, 0),
    ] {
        let centers: Vec<_> = (0..columns).map(|j| 1e12 + j as f64 / 8.0).collect();
        let dense: Vec<Vec<_>> = (0..rows)
            .map(|i| {
                (0..columns)
                    .map(|j| centers[j] + ((i * 7 + j * 3) % 13) as f64 / 4.0 - 1.5)
                    .collect()
            })
            .collect();
        let tm = TestMatrix {
            nrows: rows,
            ncols: columns,
            triplets: dense
                .iter()
                .enumerate()
                .flat_map(|(i, row)| row.iter().enumerate().map(move |(j, &v)| (i, j, v)))
                .collect(),
            dense,
        };
        let matrix = build(&tm);
        for scales in [
            None,
            Some((0..columns).map(|j| [1.3, -2.7, 0.75][j % 3]).collect()),
        ] {
            check_dense_centered_products(
                &matrix,
                &tm.dense,
                centers.clone(),
                scales,
                &(0..columns)
                    .map(|j| (j % 7) as f64 / 7.0 - 0.3)
                    .collect::<Vec<_>>(),
                &(0..rows)
                    .map(|i| (i % 11) as f64 / 7.0 - 0.4)
                    .collect::<Vec<_>>(),
                &to_v,
            );
        }
    }
    for (raw, center, scale, coefficient) in [
        (1.0, 1.0, 1.0, -1.0),
        (1e300, 0.0, 1e-300, 1e-300),
        (1e300, 0.0, 1e-300, 0.0),
        (1e300, 0.0, 1e300, 1e-300),
        (1e-300, 0.0, 1e300, 1e300),
        (1e-300, 0.0, 1e-300, 1e300),
        (f64::INFINITY, f64::INFINITY, 1.0, 1.0),
        (1.0, f64::NAN, 1.0, 1.0),
        (1.0, 0.0, f64::INFINITY, f64::INFINITY),
        (1.0, 0.0, f64::NAN, 1.0),
    ] {
        let tm = TestMatrix {
            nrows: 129,
            ncols: 33,
            dense: vec![vec![raw; 33]; 129],
            triplets: (0..129)
                .flat_map(|i| (0..33).map(move |j| (i, j, raw)))
                .collect(),
        };
        check_dense_centered_products(
            &build(&tm),
            &tm.dense,
            vec![center; 33],
            Some(vec![scale; 33]),
            &[coefficient; 33],
            &[coefficient; 129],
            &to_v,
        );
    }
    let tm = TestMatrix {
        nrows: 2,
        ncols: 2,
        dense: vec![vec![1e308; 2]; 2],
        triplets: vec![(0, 0, 1e308), (0, 1, 1e308), (1, 0, 1e308), (1, 1, 1e308)],
    };
    check_dense_centered_products(
        &build(&tm),
        &tm.dense,
        vec![0.0; 2],
        Some(vec![1e308; 2]),
        &[1.0; 2],
        &[1.0; 2],
        &to_v,
    );

    // Independent lane accumulators would overflow before the alternating
    // large terms cancel in the ordered product.
    let value = |i, j| match (i + j) % 16 {
        0 => f64::MAX,
        8 => -f64::MAX,
        _ => 0.0,
    };
    let tm = TestMatrix {
        nrows: 32,
        ncols: 32,
        dense: (0..32)
            .map(|i| (0..32).map(|j| value(i, j)).collect())
            .collect(),
        triplets: (0..32)
            .flat_map(|i| (0..32).map(move |j| (i, j, value(i, j))))
            .collect(),
    };
    check_dense_centered_products(
        &build(&tm),
        &tm.dense,
        vec![0.0; 32],
        Some(vec![1.0; 32]),
        &[1.0; 32],
        &[1.0; 32],
        &to_v,
    );
}

pub fn run_dense_centered_f32_suite<M, V>(
    build: impl Fn(&[Vec<f32>]) -> M,
    to_v: impl Fn(&[f32]) -> V,
) where
    M: MatVec<V>
        + MatTransposeVec<V>
        + MatVecInto<V>
        + MatTransposeVecInto<V>
        + lazymatrix::MatVecScaledInto<V, V, f32>
        + lazymatrix::MatTransposeVecScaledInto<V, V, f32>
        + lazymatrix::SubmatrixKernel<f32>,
    V: Clone
        + ElemDivAssign<f32>
        + DotSlice<f32>
        + SubScalarAssign<f32>
        + SumEntries<f32>
        + ScaledSubSlice<f32>
        + lazymatrix::VectorOwned<f32, Owned = V>
        + lazymatrix::VectorViewMut<f32>,
{
    let dense = vec![
        vec![1e6 + 1.0, -1e6 - 1.0],
        vec![1e6 + 3.0, -1e6 + 3.0],
        vec![1e6 - 1.0, -1e6 + 1.0],
    ];
    let raw = build(&dense);
    let lazy = LazyMatrix::from_column_parts(&raw, Some(vec![1e6, -1e6]), Some(vec![2.0, -2.0]));
    let rectangle = lazy.submatrix(1..3, 0..2);
    assert_eq!(
        rectangle.matvec(&vec![1.0_f32, 2.0]).unwrap(),
        vec![-1.5, -1.5]
    );
    assert_eq!(
        rectangle.mat_transpose_vec(&vec![1.0_f32, 2.0]).unwrap(),
        vec![0.5, -2.5]
    );
    check_dense_centered_products(
        &build(&dense),
        &dense,
        vec![1e6, -1e6],
        Some(vec![1.3, -2.7]),
        &[0.25, -0.75],
        &[0.3, -0.1, 0.7],
        &to_v,
    );
    for (raw, center, scale, coefficient) in [
        (1e6 + 1.0, 1e6, -1.3, 0.25),
        (1.0, 1.0, 1.0, -1.0),
        (1e30, 0.0, 1e-30, 0.0),
        (1e30, 0.0, 1e30, 1e-30),
        (1e-30, 0.0, 1e30, 1e30),
        (f32::INFINITY, f32::INFINITY, 1.0, 1.0),
        (1.0, 0.0, f32::NAN, 1.0),
    ] {
        let dense = vec![vec![raw; 133]; 129];
        check_dense_centered_products(
            &build(&dense),
            &dense,
            vec![center; 133],
            Some(vec![scale; 133]),
            &[coefficient; 133],
            &[coefficient; 129],
            &to_v,
        );
    }
    let dense: Vec<Vec<f32>> = (0..32)
        .map(|i| {
            (0..32)
                .map(|j| match (i + j) % 16 {
                    0 => f32::MAX,
                    8 => -f32::MAX,
                    _ => 0.0,
                })
                .collect()
        })
        .collect();
    check_dense_centered_products(
        &build(&dense),
        &dense,
        vec![0.0; 32],
        Some(vec![1.0; 32]),
        &[1.0; 32],
        &[1.0; 32],
        &to_v,
    );
}

pub fn check_dense_centered_products<M, V, F>(
    matrix: &M,
    dense: &[Vec<F>],
    centers: Vec<F>,
    scales: Option<Vec<F>>,
    coefficients: &[F],
    observations: &[F],
    to_v: impl Fn(&[F]) -> V,
) where
    F: lazymatrix::Scalar + approx::RelativeEq<Epsilon = F>,
    M: MatVec<V>
        + MatTransposeVec<V>
        + MatVecInto<V>
        + MatTransposeVecInto<V>
        + lazymatrix::MatVecScaledInto<V, V, F>
        + lazymatrix::MatTransposeVecScaledInto<V, V, F>,
    V: Clone
        + ElemDivAssign<F>
        + DotSlice<F>
        + SubScalarAssign<F>
        + SumEntries<F>
        + ScaledSubSlice<F>
        + lazymatrix::VectorOwned<F, Owned = V>
        + lazymatrix::VectorViewMut<F>,
{
    use lazymatrix::{MatTransposeVecScaledInto, MatVecScaledInto};
    let tolerance = F::from_f64(1e-10)
        .unwrap()
        .max(F::epsilon() * F::from_u32(64).unwrap());
    let assert_values = |actual: &V, expected: &[F]| {
        assert_eq!(actual.len(), expected.len());
        for (i, &value) in expected.iter().enumerate() {
            let actual = actual.get(i);
            if value.is_nan() {
                assert!(actual.is_nan(), "entry {i}: {actual:?} should be NaN");
            } else if value.is_infinite() {
                assert_eq!(actual, value);
            } else if value == F::zero() {
                assert_eq!(actual, value);
                assert_eq!(
                    actual.is_sign_negative(),
                    value.is_sign_negative(),
                    "entry {i}: zero sign"
                );
            } else {
                approx::assert_relative_eq!(
                    actual,
                    value,
                    epsilon = if value.abs() < F::min_positive_value().sqrt() {
                        F::zero()
                    } else {
                        tolerance
                    },
                    max_relative = tolerance
                );
            }
        }
    };
    let normalized: Vec<Vec<_>> = dense
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .map(|(j, &raw)| {
                    let centered = raw - centers[j];
                    scales
                        .as_ref()
                        .map_or(centered, |scales| centered / scales[j])
                })
                .collect()
        })
        .collect();
    let forward: Vec<F> = normalized
        .iter()
        .map(|row| row.iter().zip(coefficients).map(|(&a, &b)| a * b).sum())
        .collect();
    let transpose: Vec<F> = (0..matrix.ncols())
        .map(|j| {
            normalized
                .iter()
                .zip(observations)
                .map(|(row, &u)| row[j] * u)
                .sum()
        })
        .collect();
    let x = to_v(coefficients);
    let u = to_v(observations);
    let lazy = LazyMatrix::from_column_parts(matrix, Some(centers), scales);
    assert_values(&lazy.matvec(&x).unwrap(), &forward);
    assert_values(&lazy.mat_transpose_vec(&u).unwrap(), &transpose);
    let transposed = Transpose::new(&lazy);
    assert_values(&transposed.matvec(&u).unwrap(), &transpose);
    assert_values(&transposed.mat_transpose_vec(&x).unwrap(), &forward);
    let mut out = to_v(&vec![F::nan(); matrix.nrows()]);
    lazy.matvec_into(&x, &mut out).unwrap();
    assert_values(&out, &forward);
    let mut out = to_v(&vec![F::nan(); matrix.ncols()]);
    lazy.mat_transpose_vec_into(&u, &mut out).unwrap();
    assert_values(&out, &transpose);
    for alpha in [F::zero(), F::one(), F::from_f64(-1.25).unwrap()] {
        for beta in [F::zero(), F::one(), F::from_f64(-0.5).unwrap()] {
            let expected = |product: &[F]| {
                product
                    .iter()
                    .map(|&value| {
                        let product = if alpha == F::zero() {
                            F::zero()
                        } else {
                            alpha * value
                        };
                        if beta == F::zero() {
                            product
                        } else {
                            product + beta * F::from_u32(3).unwrap()
                        }
                    })
                    .collect::<Vec<_>>()
            };
            let initial = if beta == F::zero() {
                F::nan()
            } else {
                F::from_u32(3).unwrap()
            };
            let mut out = to_v(&vec![initial; matrix.nrows()]);
            lazy.matvec_scaled_into(alpha, &x, beta, &mut out).unwrap();
            assert_values(&out, &expected(&forward));
            let mut scratch = to_v(&vec![F::nan(); matrix.ncols()]);
            let mut out = to_v(&vec![initial; matrix.nrows()]);
            lazy.matvec_scaled_with_workspace(alpha, &x, beta, &mut out, &mut scratch)
                .unwrap();
            assert_values(&out, &expected(&forward));
            let mut out = to_v(&vec![initial; matrix.ncols()]);
            lazy.mat_transpose_vec_scaled_into(alpha, &u, beta, &mut out)
                .unwrap();
            assert_values(&out, &expected(&transpose));
            let mut out = to_v(&vec![initial; matrix.ncols()]);
            lazy.mat_transpose_vec_scaled_with_workspace(alpha, &u, beta, &mut out, &mut scratch)
                .unwrap();
            assert_values(&out, &expected(&transpose));
        }
    }
}

/// Exercise fused products independently of each backend's storage representation.
pub fn run_row_scaled_suite<M, F, V>(build: impl Fn(&TestMatrix) -> M, epsilon: f64)
where
    F: lazymatrix::Scalar,
    M: MatVecInto<V> + MatTransposeVecInto<V> + lazymatrix::MatTransposeVecScaledInto<V, V, F>,
    V: lazymatrix::VectorOwned<F, Owned = V>
        + lazymatrix::VectorViewMut<F>
        + Clone
        + ElemDivAssign<F>
        + DotSlice<F>
        + ScaledSubSlice<F>
        + SubScalarAssign<F>
        + SumEntries<F>,
{
    use lazymatrix::{MatTransposeVecScaledInto, MatVecScaledInto, RowScaled};

    let cast = |value| F::from_f64(value).unwrap();
    let vector = |values: &[f64]| V::owned_from_fn(values.len(), |i| cast(values[i]));
    let values = |v: &V| {
        (0..v.len())
            .map(|i| v.get(i).to_f64().unwrap())
            .collect::<Vec<_>>()
    };
    let check = |v: &V, expected: &[f64]| assert_close(&values(v), expected, epsilon);

    for (rows, cols, density) in [(4, 3, 0.4), (0, 3, 0.0), (4, 0, 0.0), (0, 0, 0.0)] {
        let tm = random_matrix(395, rows, cols, density);
        let raw = build(&tm);
        let centers = &[0.5, -1.0, 2.0][..cols];
        let scales = &[2.0, -4.0, 0.5][..cols];
        let multipliers = &[0.0, -2.0, 1.5, 0.25][..rows];
        let fitted = LazyMatrix::from_column_parts(
            &raw,
            Some(centers.iter().copied().map(cast).collect()),
            Some(scales.iter().copied().map(cast).collect()),
        );
        let d: Vec<_> = multipliers.iter().copied().map(cast).collect();
        let op = RowScaled::new(&fitted, &d);
        assert_eq!((op.nrows(), op.ncols()), (rows, cols));

        let mut dense = materialize(&tm.dense, Some(centers), Some(scales));
        for (row, multiplier) in dense.iter_mut().zip(multipliers) {
            for value in row {
                *value *= multiplier;
            }
        }
        let dense_transposed = dense_transpose(&dense, cols);
        let coefficients = &[1.0, -2.0, 0.5][..cols];
        let input = &[2.0, 3.0, -1.0, 4.0][..rows];
        let x = vector(coefficients);
        let u = vector(input);
        let expected_forward = dense_matvec(&dense, coefficients);
        let expected_transpose = dense_matvec(&dense_transposed, input);
        let mut forward = op.matvec(&x).unwrap();
        let mut transpose = op.mat_transpose_vec(&u).unwrap();
        check(&forward, &expected_forward);
        check(&transpose, &expected_transpose);
        approx::assert_abs_diff_eq!(
            dot(&values(&forward), input),
            dot(coefficients, &values(&transpose)),
            epsilon = epsilon
        );

        let mut scratch = V::owned_from_fn(rows, |_| F::nan());
        for (alpha, beta, initial) in [(1.5, -0.5, 3.0), (-2.0, -0.0, f64::NAN)] {
            let combine = |product: &[f64]| {
                product
                    .iter()
                    .map(|value| alpha * value + if beta == 0.0 { 0.0 } else { beta * initial })
                    .collect::<Vec<_>>()
            };
            let expected_forward = combine(&expected_forward);
            let expected_transpose = combine(&expected_transpose);
            let mut forward = V::owned_from_fn(rows, |_| cast(initial));
            let mut transpose = V::owned_from_fn(cols, |_| cast(initial));
            op.matvec_scaled_into(cast(alpha), &x, cast(beta), &mut forward)
                .unwrap();
            op.mat_transpose_vec_scaled_into(cast(alpha), &u, cast(beta), &mut transpose)
                .unwrap();
            check(&forward, &expected_forward);
            check(&transpose, &expected_transpose);

            for i in 0..rows {
                forward.set(i, cast(initial));
            }
            for j in 0..cols {
                transpose.set(j, cast(initial));
            }
            op.matvec_scaled_with_workspace(
                cast(alpha),
                &x,
                cast(beta),
                &mut forward,
                &mut scratch,
            )
            .unwrap();
            op.mat_transpose_vec_scaled_with_workspace(
                cast(alpha),
                &u,
                cast(beta),
                &mut transpose,
                &mut scratch,
            )
            .unwrap();
            check(&forward, &expected_forward);
            check(&transpose, &expected_transpose);
        }

        // Gradient of one half the squared residual norm for the weighted design.
        let response = &[1.0, -0.25, 2.0, -1.0][..rows];
        op.matvec_into(&x, &mut forward).unwrap();
        let mut residual = expected_forward;
        for (i, value) in residual.iter_mut().enumerate() {
            let weighted_response = multipliers[i] * response[i];
            forward.set(i, forward.get(i) - cast(weighted_response));
            *value -= weighted_response;
        }
        op.mat_transpose_vec_with_workspace(&forward, &mut transpose, &mut scratch)
            .unwrap();
        check(&transpose, &dense_matvec(&dense_transposed, &residual));
    }
}

pub fn run_fused_suite<M, V>(build: impl Fn(&TestMatrix) -> M, to_v: impl Fn(&[f64]) -> V)
where
    M: lazymatrix::MatVecScaledInto<V, V, f64> + lazymatrix::MatTransposeVecScaledInto<V, V, f64>,
    V: lazymatrix::VectorOwned<f64, Owned = V> + lazymatrix::VectorViewMut<f64>,
{
    use lazymatrix::{MatTransposeVecScaledInto, MatVecScaledInto, WithIntercept};
    for (rows, cols, density) in [
        (7, 3, 0.4),
        (3, 7, 1.0),
        (0, 3, 0.0),
        (5, 0, 0.0),
        (0, 0, 0.0),
        (4, 3, 0.0),
    ] {
        let tm = random_matrix(219, rows, cols, density);
        let matrix = build(&tm);
        check_fused_operator(&matrix, &tm.dense, cols, &to_v);
        for centering in [false, true] {
            for scaling in [false, true] {
                let centers = centering.then(|| vec![0.75; cols]);
                let scales = scaling.then(|| {
                    (0..cols)
                        .map(|j| if j % 2 == 0 { 2.0 } else { -2.0 })
                        .collect()
                });
                let normalized = materialize(&tm.dense, centers.as_deref(), scales.as_deref());
                let lazy = LazyMatrix::from_column_parts(&matrix, centers, scales);
                check_fused_operator(&lazy, &normalized, cols, &to_v);
                let shared = lazy.normalization().view().apply(&matrix);
                check_fused_operator(&shared, &normalized, cols, &to_v);
                let design = WithIntercept::new(&shared);
                let augmented: Vec<Vec<f64>> = normalized
                    .iter()
                    .map(|row| std::iter::once(1.0).chain(row.iter().copied()).collect())
                    .collect();
                check_fused_operator(&design, &augmented, cols + 1, &to_v);

                let x = to_v(&vec![2.0; cols]);
                let u = to_v(&vec![1.0; rows]);
                let mut scratch = to_v(&vec![f64::NAN; cols]);
                let mut forward = to_v(&vec![3.0; rows]);
                let mut transpose = to_v(&vec![3.0; cols]);
                shared
                    .matvec_scaled_with_workspace(2.0, &x, -1.0, &mut forward, &mut scratch)
                    .unwrap();
                shared
                    .mat_transpose_vec_scaled_with_workspace(
                        2.0,
                        &u,
                        -1.0,
                        &mut transpose,
                        &mut scratch,
                    )
                    .unwrap();
                let mut expected = to_v(&vec![3.0; rows]);
                lazy.matvec_scaled_into(2.0, &x, -1.0, &mut expected)
                    .unwrap();
                assert_vector_values(&forward, &expected);
                let mut expected = to_v(&vec![3.0; cols]);
                lazy.mat_transpose_vec_scaled_into(2.0, &u, -1.0, &mut expected)
                    .unwrap();
                assert_vector_values(&transpose, &expected);

                let x = to_v(&vec![2.0; cols + 1]);
                let mut forward = to_v(&vec![3.0; rows]);
                let mut transpose = to_v(&vec![3.0; cols + 1]);
                design
                    .matvec_scaled_with_workspace(2.0, &x, -1.0, &mut forward, &mut scratch)
                    .unwrap();
                design
                    .mat_transpose_vec_scaled_with_workspace(
                        2.0,
                        &u,
                        -1.0,
                        &mut transpose,
                        &mut scratch,
                    )
                    .unwrap();
                let mut expected = to_v(&vec![3.0; rows]);
                design
                    .matvec_scaled_into(2.0, &x, -1.0, &mut expected)
                    .unwrap();
                assert_vector_values(&forward, &expected);
                let mut expected = to_v(&vec![3.0; cols + 1]);
                design
                    .mat_transpose_vec_scaled_into(2.0, &u, -1.0, &mut expected)
                    .unwrap();
                assert_vector_values(&transpose, &expected);

                let mut wrong_scratch = to_v(&vec![0.0; cols + 1]);
                assert!(
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        design
                            .matvec_scaled_with_workspace(
                                0.0,
                                &x,
                                0.0,
                                &mut forward,
                                &mut wrong_scratch,
                            )
                            .unwrap();
                    }))
                    .is_err()
                );
                assert!(
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        design
                            .mat_transpose_vec_scaled_with_workspace(
                                0.0,
                                &u,
                                0.0,
                                &mut transpose,
                                &mut wrong_scratch,
                            )
                            .unwrap();
                    }))
                    .is_err()
                );
            }
        }
    }
    let matrix = build(&TestMatrix {
        nrows: 1,
        ncols: 1,
        dense: vec![vec![2.0]],
        triplets: vec![(0, 0, 2.0)],
    });
    for (alpha, beta, expected) in [
        (f64::INFINITY, 0.0, f64::INFINITY),
        (f64::NAN, 0.0, f64::NAN),
        (1.0, f64::NAN, f64::NAN),
        (1.0, f64::INFINITY, f64::INFINITY),
    ] {
        let mut out = to_v(&[3.0]);
        matrix
            .matvec_scaled_into(alpha, &to_v(&[1.0]), beta, &mut out)
            .unwrap();
        assert_vector_values(&out, &to_v(&[expected]));
        matrix
            .mat_transpose_vec_scaled_into(alpha, &to_v(&[1.0]), beta, &mut out)
            .unwrap();
        assert_vector_values(&out, &to_v(&[expected]));
    }
}

/// Check the scalar contract on a two-row, one-column matrix containing [1, 3].
pub fn check_fused_f32<M, V>(matrix: &M, to_v: impl Fn(&[f32]) -> V)
where
    M: lazymatrix::MatVecScaledInto<V, V, f32> + lazymatrix::MatTransposeVecScaledInto<V, V, f32>,
    V: lazymatrix::VectorOwned<f32, Owned = V> + lazymatrix::VectorViewMut<f32>,
{
    use lazymatrix::WithIntercept;
    let mut out = to_v(&[3.0; 2]);
    matrix
        .matvec_scaled_into(2.0, &to_v(&[2.0]), -1.0, &mut out)
        .unwrap();
    assert_eq!([out.get(0), out.get(1)], [1.0, 9.0]);
    let mut transpose = to_v(&[3.0]);
    matrix
        .mat_transpose_vec_scaled_into(2.0, &to_v(&[1.0; 2]), -1.0, &mut transpose)
        .unwrap();
    assert_eq!(transpose.get(0), 5.0);
    let design = WithIntercept::new(LazyMatrix::from_column_parts(
        matrix,
        Some(vec![1.0_f32]),
        Some(vec![-2.0_f32]),
    ));
    out = to_v(&[3.0; 2]);
    let mut scratch = to_v(&[f32::NAN]);
    design
        .matvec_scaled_with_workspace(2.0, &to_v(&[3.0, 2.0]), -1.0, &mut out, &mut scratch)
        .unwrap();
    assert_eq!([out.get(0), out.get(1)], [3.0, -1.0]);
    let mut transpose = to_v(&[3.0; 2]);
    design
        .mat_transpose_vec_scaled_with_workspace(
            2.0,
            &to_v(&[1.0; 2]),
            -1.0,
            &mut transpose,
            &mut scratch,
        )
        .unwrap();
    assert_eq!([transpose.get(0), transpose.get(1)], [1.0, -5.0]);
}

fn assert_vector_values(a: &impl VectorView<f64>, b: &impl VectorView<f64>) {
    assert_eq!(a.len(), b.len());
    for j in 0..a.len() {
        let (actual, expected) = (a.get(j), b.get(j));
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else if expected.is_infinite() {
            assert_eq!(actual, expected);
        } else {
            approx::assert_abs_diff_eq!(actual, expected, epsilon = EPS);
        }
    }
}

pub fn check_fused_operator<O, V>(
    op: &O,
    dense: &[Vec<f64>],
    cols: usize,
    to_v: &impl Fn(&[f64]) -> V,
) where
    O: lazymatrix::MatVecScaledInto<V, V, f64> + lazymatrix::MatTransposeVecScaledInto<V, V, f64>,
    V: lazymatrix::VectorViewMut<f64>,
{
    check_fused_products(op, dense, cols, to_v);
    check_fused_products(
        &Transpose::new(op),
        &dense_transpose(dense, cols),
        op.nrows(),
        to_v,
    );
}

fn check_fused_products<O, V>(op: &O, dense: &[Vec<f64>], cols: usize, to_v: &impl Fn(&[f64]) -> V)
where
    O: lazymatrix::MatVecScaledInto<V, V, f64> + lazymatrix::MatTransposeVecScaledInto<V, V, f64>,
    V: lazymatrix::VectorViewMut<f64>,
{
    let rows = op.nrows();
    let coefficients = random_vec(220, cols);
    let input = random_vec(221, rows);
    let forward = dense_matvec(dense, &coefficients);
    let transpose: Vec<f64> = (0..cols)
        .map(|j| (0..rows).map(|i| dense[i][j] * input[i]).sum())
        .collect();
    for alpha in [0.0, -0.0, 1.0, -1.0, 2.0] {
        for beta in [0.0, -0.0, 1.0, -1.0, 0.5] {
            let old = if beta == 0.0 { f64::NAN } else { 3.0 };
            let mut out = to_v(&vec![old; rows]);
            let mut trans = to_v(&vec![old; cols]);
            let x = to_v(&if alpha == 0.0 {
                vec![f64::NAN; cols]
            } else {
                coefficients.clone()
            });
            let u = to_v(&if alpha == 0.0 {
                vec![f64::NAN; rows]
            } else {
                input.clone()
            });
            op.matvec_scaled_into(alpha, &x, beta, &mut out).unwrap();
            op.mat_transpose_vec_scaled_into(alpha, &u, beta, &mut trans)
                .unwrap();
            let combine = |value| {
                if beta == 0.0 {
                    alpha * value
                } else {
                    alpha * value + beta * old
                }
            };
            assert_vector_values(
                &out,
                &to_v(&forward.iter().map(|&p| combine(p)).collect::<Vec<_>>()),
            );
            assert_vector_values(
                &trans,
                &to_v(&transpose.iter().map(|&p| combine(p)).collect::<Vec<_>>()),
            );
        }
    }
    for (x_len, out_len) in [(cols + 1, rows), (cols, rows + 1)] {
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                op.matvec_scaled_into(
                    0.0,
                    &to_v(&vec![0.0; x_len]),
                    0.0,
                    &mut to_v(&vec![0.0; out_len]),
                )
                .unwrap();
            }))
            .is_err()
        );
    }
    for (x_len, out_len) in [(rows + 1, cols), (rows, cols + 1)] {
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                op.mat_transpose_vec_scaled_into(
                    0.0,
                    &to_v(&vec![0.0; x_len]),
                    0.0,
                    &mut to_v(&vec![0.0; out_len]),
                )
                .unwrap();
            }))
            .is_err()
        );
    }
}

/// Run the full verification suite against a backend, given closures that build
/// the backend matrix `M` from a [`TestMatrix`] and convert between `Vec<f64>`
/// and the backend vector `V`.
pub fn run_backend_suite<M, V>(
    build: impl Fn(&TestMatrix) -> M,
    to_v: impl Fn(&[f64]) -> V,
    from_v: impl Fn(&V) -> Vec<f64>,
) where
    M: MatVec<V> + MatVecInto<V> + MatTransposeVec<V> + MatTransposeVecInto<V> + ColumnStats<f64>,
    V: Clone
        + lazymatrix::VectorOwned<f64, Owned = V>
        + lazymatrix::VectorViewMut<f64>
        + DotProduct<f64>
        + L2Norm<f64>
        + ScaledAddAssign<f64>
        + ScaleAssign<f64>
        + ElemDivAssign<f64>
        + DotSlice<f64>
        + SubScalarAssign<f64>
        + SumEntries<f64>
        + ScaledSubSlice<f64>,
{
    let training = build(&matrix_from_dense(vec![
        vec![0.0, 2.0],
        vec![2.0, 2.0],
        vec![4.0, 2.0],
    ]));
    let recipe = lazymatrix::MinMaxNormalization::new(-2.0, 2.0).unwrap();
    let fitted = LazyMatrix::new(&training, recipe).unwrap();
    let x = to_v(&[1.0, 0.5]);
    let y = to_v(&[2.0, 1.0, 4.0]);
    let forward = from_v(&fitted.matvec(&x).unwrap());
    let transpose = from_v(&fitted.mat_transpose_vec(&y).unwrap());
    assert_eq!(forward, [-3.0, -1.0, 1.0]);
    assert_eq!(transpose, [4.0, -14.0]);
    assert_eq!(
        2.0 * forward[0] + forward[1] + 4.0 * forward[2],
        transpose[0] + 0.5 * transpose[1]
    );

    let validation = build(&matrix_from_dense(vec![vec![8.0, 3.0]]));
    let validation = fitted.normalization().view().apply(&validation);
    assert_eq!(from_v(&validation.matvec(&x).unwrap()), [7.0]);

    column_parameter_application(&build, &to_v, &from_v);
    custom_recipe_products(&build, &to_v, &from_v);
    intercept_products(&build, &to_v, &from_v);
    vector_algebra(&to_v, &from_v);
    oracle_parity(&build, &to_v, &from_v);
    reusable_output_parity(&build, &to_v, &from_v);
    transpose_products(&build, &to_v, &from_v);
    adjoint_identity(&build, &to_v, &from_v);
    explicit_normalization_passthrough(&build, &to_v, &from_v);
    explicit_scales_reject_zero(&build);
    explicit_normalization_preserves_parameters(&build);
    new_matches_oracle(&build, &to_v, &from_v);
    column_stats_fixed(&build);
    column_stats_respect_sparse_storage(&build);
    quantile_statistics(&build);
    normalization_statistic_dispatch(&build);
    column_sds_large_offset(&build);
    column_sds_degrees_of_freedom(&build);
    let constants = build(&matrix_from_dense(vec![
        vec![0.1, f64::MAX, 0.0, 0.1],
        vec![0.1, f64::MAX, 0.0, 0.0],
        vec![0.1, f64::MAX, 0.0, 0.1],
    ]));
    check_constant_column_stats(&constants, &[0.1, f64::MAX, 0.0]);
    assert!(constants.col_sds(0).unwrap()[3] > 0.0);
    zero_scale_guard(&build, &to_v, &from_v);
    empty_and_nonfinite_stats(&build);
    shape_is_inferred(&build);
}

pub fn check_constant_column_stats<F: lazymatrix::Scalar, M: ColumnStats<F> + MatrixShape>(
    matrix: &M,
    constant_columns: &[F],
) {
    let ncols = constant_columns.len();
    assert_eq!(&matrix.col_means().unwrap()[..ncols], constant_columns);
    for df in [0, 1] {
        assert_eq!(
            &matrix.col_sds(df).unwrap()[..ncols],
            vec![F::zero(); ncols]
        );
    }
    let recipe = ColumnNormalization::standardize();
    let (centers, scales) = matrix.normalization_stats(recipe).unwrap();
    assert_eq!(&centers.unwrap()[..ncols], constant_columns);
    assert_eq!(&scales.unwrap()[..ncols], vec![F::zero(); ncols]);
    let fitted = recipe.fit(matrix).unwrap();
    assert_eq!(&fitted.centers().unwrap()[..ncols], constant_columns);
    assert_eq!(&fitted.scales().unwrap()[..ncols], vec![F::one(); ncols]);
    assert!(
        matrix
            .col_sds(matrix.nrows())
            .unwrap()
            .iter()
            .all(|v| v.is_nan())
    );
}

struct ShrunkMean(f64);

impl<M: ColumnStats<f64> + MatrixShape>
    lazymatrix::NormalizationRecipe<M, lazymatrix::ColumnNormalizationParams> for ShrunkMean
{
    type Error = M::Error;

    fn fit(self, data: &M) -> Result<lazymatrix::ColumnNormalizationParams, Self::Error> {
        let centers = data
            .col_means()?
            .into_iter()
            .map(|mean| self.0 * mean)
            .collect();
        Ok(lazymatrix::ColumnNormalizationParams::from_parts(
            data.ncols(),
            Some(centers),
            None,
        ))
    }
}

fn custom_recipe_products<M, V>(
    build: &impl Fn(&TestMatrix) -> M,
    to_v: &impl Fn(&[f64]) -> V,
    from_v: &impl Fn(&V) -> Vec<f64>,
) where
    M: MatVec<V> + MatVecInto<V> + MatTransposeVec<V> + MatTransposeVecInto<V> + ColumnStats<f64>,
    V: Clone
        + ElemDivAssign<f64>
        + DotSlice<f64>
        + SubScalarAssign<f64>
        + SumEntries<f64>
        + ScaledSubSlice<f64>,
{
    use lazymatrix::NormalizationRecipe;

    let raw = random_matrix(0xC0570, 9, 4, 0.3);
    let centers: Vec<_> = (0..raw.ncols)
        .map(|j| 0.5 * raw.dense.iter().map(|row| row[j]).sum::<f64>() / raw.nrows as f64)
        .collect();
    let expected = materialize(&raw.dense, Some(&centers), None);
    let matrix = build(&raw);
    let fitted = ShrunkMean(0.5).fit_apply(matrix).unwrap();
    assert_close(fitted.normalization().centers().unwrap(), &centers, EPS);
    check_transpose_products(&fitted, &expected, to_v, from_v);
}

fn column_parameter_application<M, V>(
    build: &impl Fn(&TestMatrix) -> M,
    to_v: &impl Fn(&[f64]) -> V,
    from_v: &impl Fn(&V) -> Vec<f64>,
) where
    M: MatVec<V> + MatVecInto<V> + MatTransposeVec<V> + MatTransposeVecInto<V> + ColumnStats<f64>,
    V: Clone
        + ElemDivAssign<f64>
        + DotSlice<f64>
        + SubScalarAssign<f64>
        + SumEntries<f64>
        + ScaledSubSlice<f64>,
{
    let training = build(&random_matrix(1201, 9, 4, 0.5));
    let validation = random_matrix(1202, 3, 4, 0.3);
    let valid_data = build(&validation);
    let recipe = ColumnNormalization::standardize();
    let params = recipe.fit(&training).unwrap();
    let train = params.view().apply(&training);
    let valid = params.view().apply(&valid_data);
    let fitted = recipe.fit_apply(&training).unwrap();
    assert_parameter_bits(
        train.normalization().centers(),
        fitted.normalization().centers(),
    );
    assert_parameter_bits(
        train.normalization().scales(),
        fitted.normalization().scales(),
    );
    assert_eq!(
        train.normalization().centers().unwrap().as_ptr(),
        valid.normalization().centers().unwrap().as_ptr()
    );
    let normalized = materialize(&validation.dense, params.centers(), params.scales());
    check_transpose_products(&valid, &normalized, to_v, from_v);
    let centers = params.centers().unwrap().as_ptr();
    let scales = params.scales().unwrap().as_ptr();
    let owned = params.apply(valid_data);
    assert_eq!(owned.normalization().centers().unwrap().as_ptr(), centers);
    assert_eq!(owned.normalization().scales().unwrap().as_ptr(), scales);
    check_transpose_products(&owned, &normalized, to_v, from_v);
}

fn transpose_products<M, V>(
    build: &impl Fn(&TestMatrix) -> M,
    to_v: &impl Fn(&[f64]) -> V,
    from_v: &impl Fn(&V) -> Vec<f64>,
) where
    M: MatVec<V> + MatVecInto<V> + MatTransposeVec<V> + MatTransposeVecInto<V>,
    V: Clone
        + lazymatrix::VectorOwned<f64, Owned = V>
        + lazymatrix::VectorViewMut<f64>
        + ElemDivAssign<f64>
        + DotSlice<f64>
        + SubScalarAssign<f64>
        + SumEntries<f64>
        + ScaledSubSlice<f64>,
{
    for (n, p) in [(9, 5), (3, 7), (0, 3), (5, 0), (0, 0)] {
        let tm = random_matrix(0x7A, n, p, 0.4);
        let matrix = build(&tm);
        check_transpose_products(&matrix, &tm.dense, to_v, from_v);
        for centering in [false, true] {
            for scaling in [false, true] {
                let centers = centering.then(|| vec![0.75; p]);
                let scales = scaling.then(|| {
                    (0..p)
                        .map(|j| if j % 2 == 0 { 2.0 } else { -3.0 })
                        .collect()
                });
                let lazy = LazyMatrix::from_column_parts(&matrix, centers, scales);
                let normalized = materialize(
                    &tm.dense,
                    lazy.normalization().centers(),
                    lazy.normalization().scales(),
                );
                check_transpose_products(&lazy, &normalized, to_v, from_v);
                check_transpose_products(
                    &lazymatrix::WithIntercept::new(&lazy),
                    &with_intercept(&normalized),
                    to_v,
                    from_v,
                );
            }
        }
    }
}

pub fn check_transpose_products<M, V>(
    operator: &M,
    dense: &[Vec<f64>],
    to_v: &impl Fn(&[f64]) -> V,
    from_v: &impl Fn(&V) -> Vec<f64>,
) where
    M: MatVec<V> + MatVecInto<V> + MatTransposeVec<V> + MatTransposeVecInto<V>,
{
    let view = Transpose::new(operator);
    let (n, p) = (operator.nrows(), operator.ncols());
    assert_eq!((view.nrows(), view.ncols()), (p, n));
    assert!(std::ptr::eq(view.as_inner(), operator));
    let input = random_vec(0x7B, n);
    let coefficients = random_vec(0x7C, p);
    let u = to_v(&input);
    let v = to_v(&coefficients);
    let want = dense_matvec(&dense_transpose(dense, p), &input);
    let want_t = dense_matvec(dense, &coefficients);
    assert_close(&from_v(&view.matvec(&u).unwrap()), &want, 1e-9);
    assert_close(&from_v(&view.mat_transpose_vec(&v).unwrap()), &want_t, 1e-9);
    let mut out = to_v(&vec![f64::NAN; p]);
    let mut out_t = to_v(&vec![f64::NAN; n]);
    view.matvec_into(&u, &mut out).unwrap();
    view.mat_transpose_vec_into(&v, &mut out_t).unwrap();
    assert_close(&from_v(&out), &want, 1e-9);
    assert_close(&from_v(&out_t), &want_t, 1e-9);
    approx::assert_abs_diff_eq!(
        dot(&from_v(&out), &coefficients),
        dot(&input, &from_v(&out_t)),
        epsilon = 1e-9,
    );
    let double = Transpose::new(&view);
    assert_eq!((double.nrows(), double.ncols()), (n, p));
    assert_eq!(
        from_v(&double.matvec(&v).unwrap()),
        from_v(&operator.matvec(&v).unwrap()),
    );
    assert_eq!(
        from_v(&double.mat_transpose_vec(&u).unwrap()),
        from_v(&operator.mat_transpose_vec(&u).unwrap()),
    );
    assert_eq!(from_v(&u), input);
    assert_eq!(from_v(&v), coefficients);
}

fn reusable_output_parity<M, V>(
    build: &impl Fn(&TestMatrix) -> M,
    to_v: &impl Fn(&[f64]) -> V,
    from_v: &impl Fn(&V) -> Vec<f64>,
) where
    M: MatVecInto<V> + MatTransposeVecInto<V>,
    V: Clone
        + ElemDivAssign<f64>
        + DotSlice<f64>
        + SubScalarAssign<f64>
        + SumEntries<f64>
        + ScaledSubSlice<f64>,
{
    let tm = random_matrix(101, 11, 7, 0.35);
    let centers = random_vec(102, tm.ncols);
    let scales: Vec<f64> = random_vec(103, tm.ncols)
        .iter()
        .map(|x| (x.abs() + 0.5).copysign(*x))
        .collect();
    let v = to_v(&random_vec(104, tm.ncols));
    let u = to_v(&random_vec(105, tm.nrows));

    for &use_c in &[false, true] {
        for &use_s in &[false, true] {
            let c = use_c.then(|| centers.clone());
            let s = use_s.then(|| scales.clone());
            let lazy = LazyMatrix::from_column_parts(build(&tm), c.clone(), s.clone());
            let xtilde = materialize(&tm.dense, c.as_deref(), s.as_deref());

            let mut y = to_v(&vec![123.0; tm.nrows]);
            lazy.matvec_into(&v, &mut y).unwrap();
            assert_close(&from_v(&y), &dense_matvec(&xtilde, &from_v(&v)), EPS);

            let mut z = to_v(&vec![123.0; tm.ncols]);
            lazy.mat_transpose_vec_into(&u, &mut z).unwrap();
            assert_close(&from_v(&z), &dense_tmatvec(&xtilde, &from_v(&u)), EPS);
        }
    }

    let matrix = build(&tm);
    let short_v = to_v(&vec![0.0; tm.ncols - 1]);
    let mut y = to_v(&vec![0.0; tm.nrows]);
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            matrix.matvec_into(&short_v, &mut y).unwrap();
        }))
        .is_err()
    );

    let mut short_y = to_v(&vec![0.0; tm.nrows - 1]);
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            matrix.matvec_into(&v, &mut short_y).unwrap();
        }))
        .is_err()
    );

    let short_u = to_v(&vec![0.0; tm.nrows - 1]);
    let mut z = to_v(&vec![0.0; tm.ncols]);
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            matrix.mat_transpose_vec_into(&short_u, &mut z).unwrap();
        }))
        .is_err()
    );

    let mut short_z = to_v(&vec![0.0; tm.ncols - 1]);
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            matrix.mat_transpose_vec_into(&u, &mut short_z).unwrap();
        }))
        .is_err()
    );

    let no_rows = TestMatrix {
        nrows: 0,
        ncols: 3,
        dense: Vec::new(),
        triplets: Vec::new(),
    };
    let no_rows = LazyMatrix::<_>::from_column_parts(build(&no_rows), None, None);
    let mut empty = to_v(&[]);
    no_rows
        .matvec_into(&to_v(&[1.0, 2.0, 3.0]), &mut empty)
        .unwrap();
    assert!(from_v(&empty).is_empty());
    let mut zeros = to_v(&[123.0, 123.0, 123.0]);
    no_rows
        .mat_transpose_vec_into(&to_v(&[]), &mut zeros)
        .unwrap();
    assert_eq!(from_v(&zeros), vec![0.0; 3]);

    let no_columns = random_matrix(106, 3, 0, 0.5);
    let no_columns = LazyMatrix::<_>::from_column_parts(build(&no_columns), None, None);
    let mut zeros = to_v(&[123.0, 123.0, 123.0]);
    no_columns.matvec_into(&to_v(&[]), &mut zeros).unwrap();
    assert_eq!(from_v(&zeros), vec![0.0; 3]);
    let mut empty = to_v(&[]);
    no_columns
        .mat_transpose_vec_into(&to_v(&[1.0, 2.0, 3.0]), &mut empty)
        .unwrap();
    assert!(from_v(&empty).is_empty());
}

/// Check vector reductions against indexed arithmetic for both scalar types.
pub fn run_vector_reductions_suite<F, V>(to_vector: impl Fn(&[F]) -> V)
where
    F: lazymatrix::Scalar + approx::RelativeEq<Epsilon = F>,
    V: DotProduct<F> + DotSlice<F> + L2Norm<F> + SumEntries<F> + VectorView<F>,
{
    let epsilon = F::epsilon() * F::from_u32(128).unwrap();
    let check = |actual: F, expected: F| {
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else if expected.is_infinite() {
            assert_eq!(actual, expected);
        } else {
            approx::assert_relative_eq!(
                actual,
                expected,
                epsilon = epsilon,
                max_relative = epsilon
            );
        }
    };
    let mut rng = ChaCha8Rng::seed_from_u64(8421);
    for len in (0..=33).chain([65, 129, 257, 5000]) {
        let values: Vec<F> = (0..len)
            .map(|_| F::from_i32(rng.random_range(-16..=16)).unwrap() / F::from_u32(8).unwrap())
            .collect();
        let coefficients: Vec<F> = (0..len)
            .map(|_| F::from_i32(rng.random_range(-16..=16)).unwrap() / F::from_u32(16).unwrap())
            .collect();
        let vector = to_vector(&values);
        let other = to_vector(&coefficients);
        let expected_dot = values.iter().zip(&coefficients).map(|(&a, &b)| a * b).sum();
        check(vector.dot(&other), expected_dot);
        check(vector.dot_slice(&coefficients), expected_dot);
        check(vector.sum_entries(), values.iter().copied().sum());
        check(vector.sum(), values.iter().copied().sum());
        check(
            vector.norm_l2(),
            values.iter().map(|&v| v * v).sum::<F>().sqrt(),
        );
        if len > 0 {
            let short = to_vector(&values[..len - 1]);
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| vector.dot(&short)))
                    .is_err()
            );
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                    || vector.dot_slice(&coefficients[..len - 1])
                ))
                .is_err()
            );
        }
    }
    for exceptional in [F::nan(), F::infinity(), F::neg_infinity()] {
        for index in [0, 7, 8, 16] {
            let mut values = vec![F::one(); 17];
            values[index] = exceptional;
            let vector = to_vector(&values);
            let ones = to_vector(&[F::one(); 17]);
            check(vector.sum_entries(), exceptional);
            check(vector.dot(&ones), exceptional);
            check(vector.dot_slice(&[F::one(); 17]), exceptional);
            check(vector.norm_l2(), exceptional.abs());
        }
    }
}

pub fn vector_algebra<V>(to_v: &impl Fn(&[f64]) -> V, from_v: &impl Fn(&V) -> Vec<f64>)
where
    V: DotProduct<f64> + L2Norm<f64> + ScaledAddAssign<f64> + ScaleAssign<f64>,
{
    let a = to_v(&[1.0, -2.0, 3.0]);
    let b = to_v(&[4.0, 5.0, -6.0]);
    approx::assert_abs_diff_eq!(a.dot(&b), -24.0, epsilon = EPS);
    approx::assert_abs_diff_eq!(a.norm_l2(), 14.0_f64.sqrt(), epsilon = EPS);

    let mut updated = to_v(&[1.0, -2.0, 3.0]);
    updated.scaled_add_assign(-0.5, &b);
    assert_close(&from_v(&updated), &[-1.0, -4.5, 6.0], EPS);
    updated.scale_assign(-2.0);
    assert_close(&from_v(&updated), &[2.0, 9.0, -12.0], EPS);

    let empty = to_v(&[]);
    approx::assert_abs_diff_eq!(empty.dot(&empty), 0.0, epsilon = EPS);
    approx::assert_abs_diff_eq!(empty.norm_l2(), 0.0, epsilon = EPS);

    let short = to_v(&[1.0]);
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| a.dot(&short))).is_err());
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut target = to_v(&[1.0, 2.0]);
            target.scaled_add_assign(1.0, &short);
        }))
        .is_err()
    );
}

/// Run the verification suite for backends with contiguous sparse columns.
///
/// This stays separate from [`run_backend_suite`] because future row-oriented
/// backends should still implement and test the orientation-agnostic traits.
pub fn run_sparse_columns_suite<M>(build: impl Fn(&TestMatrix) -> M)
where
    M: SparseColumns<f64>,
{
    row_and_chain_sparse_columns_match_dense(&build);
    submatrix_sparse_columns_match_storage(&build);
    sparse_columns_expose_raw_storage(&build);
    lazy_columns_match_dense_oracle(&build);
    lazy_column_operations_match_dense_oracle(&build);
    lazy_column_operations_handle_nonfinite_values(&build);
    empty_and_out_of_bounds_columns(&build);
    cached_sparse_products_touch_only_stored_rows(&build);
}

/// Run the verification suite for backends with contiguous sparse rows.
pub fn run_sparse_rows_suite<M: SparseRows<f64>>(build: impl Fn(&TestMatrix) -> M) {
    let explicit_zeros = TestMatrix {
        nrows: 4,
        ncols: 6,
        dense: vec![
            vec![0.0, 1.0, 0.0, 0.0, -2.0, 0.0],
            vec![0.0; 6],
            vec![3.0, 0.0, 4.0, 0.0, 0.0, 0.0],
            vec![0.0; 6],
        ],
        triplets: vec![
            (0, 1, 1.0),
            (0, 2, 0.0),
            (0, 4, -2.0),
            (2, 0, 3.0),
            (2, 2, 4.0),
            (3, 5, 0.0),
        ],
    };
    let matrix = build(&explicit_zeros);
    assert_eq!(
        matrix.sparse_row(0),
        (&[1, 2, 4][..], &[1.0, 0.0, -2.0][..])
    );
    assert_eq!(matrix.sparse_row(1), (&[][..], &[][..]));
    assert_eq!(matrix.sparse_row(3), (&[5][..], &[0.0][..]));

    for tm in [
        explicit_zeros,
        random_matrix(71, 8, 5, 0.4),
        random_matrix(72, 3, 9, 0.7),
        random_matrix(73, 0, 4, 0.0),
        random_matrix(74, 4, 0, 0.0),
        random_matrix(75, 0, 0, 0.0),
    ] {
        let matrix = build(&tm);
        assert_eq!(matrix.nrows(), tm.nrows);
        assert_eq!(matrix.ncols(), tm.ncols);
        for i in 0..tm.nrows {
            let (columns, values) = matrix.sparse_row(i);
            assert_eq!(columns.len(), values.len());
            let mut dense = vec![0.0; tm.ncols];
            for (&j, &value) in columns.iter().zip(values) {
                dense[j] += value;
            }
            assert_close(&dense, &tm.dense[i], EPS);
            let borrowed = &matrix;
            let (borrowed_columns, borrowed_values) =
                <&M as SparseRows<f64>>::sparse_row(&borrowed, i);
            assert_eq!(borrowed_columns.as_ptr(), columns.as_ptr());
            assert_eq!(borrowed_values.as_ptr(), values.as_ptr());
        }
        for i in [tm.nrows, usize::MAX] {
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| { matrix.sparse_row(i) }))
                    .is_err()
            );
        }
        submatrix_sparse_rows_match_storage(&matrix);
        lazy_rows_match_dense_oracle(&matrix, &tm);
        row_and_chain_rows_match_dense_oracle(&matrix, &tm);
    }
}

fn lazy_rows_match_dense_oracle<M: SparseRows<f64>>(matrix: &M, tm: &TestMatrix) {
    let centers: Vec<_> = (0..tm.ncols).map(|j| j as f64 * 0.5 - 1.25).collect();
    let scales: Vec<_> = (0..tm.ncols)
        .map(|j| if j % 2 == 0 { 0.5 } else { -2.0 })
        .collect();
    for use_center in [false, true] {
        for use_scale in [false, true] {
            let lazy = LazyMatrix::from_column_parts(
                matrix,
                use_center.then(|| centers.clone()),
                use_scale.then(|| scales.clone()),
            );
            let expected = materialize(
                &tm.dense,
                lazy.normalization().centers(),
                lazy.normalization().scales(),
            );
            let shared = lazy.normalization().view().apply(matrix);
            for (i, expected_row) in expected.iter().enumerate() {
                let row = shared.row(i);
                let (columns, values) = matrix.sparse_row(i);
                assert_eq!(row.len(), tm.ncols);
                assert_eq!(row.is_empty(), tm.ncols == 0);
                assert_eq!(row.column_indices().as_ptr(), columns.as_ptr());
                assert_eq!(row.values().as_ptr(), values.as_ptr());
                assert_eq!(
                    row.centers().map(<[f64]>::as_ptr),
                    lazy.normalization().centers().map(<[f64]>::as_ptr)
                );
                assert_eq!(
                    row.scales().map(<[f64]>::as_ptr),
                    lazy.normalization().scales().map(<[f64]>::as_ptr)
                );
                let mut raw = vec![0.0; row.len()];
                for (&j, &value) in row.column_indices().iter().zip(row.values()) {
                    raw[j] += value;
                }
                let direct: Vec<_> = raw
                    .iter()
                    .enumerate()
                    .map(|(j, &value)| (value - row.center(j)) / row.scale(j))
                    .collect();
                assert_close(&direct, expected_row, EPS);
                let mut affine: Vec<_> = (0..row.len()).map(|j| row.implicit_value(j)).collect();
                for (j, correction) in row.stored_corrections() {
                    affine[j] += correction;
                }
                assert_close(&affine, expected_row, EPS);
            }
            for i in [tm.nrows, usize::MAX] {
                assert!(
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lazy.row(i))).is_err()
                );
            }
        }
    }
}

fn row_and_chain_rows_match_dense_oracle<M: SparseRows<f64>>(matrix: &M, tm: &TestMatrix) {
    use lazymatrix::{
        ColumnNormalizationParams, FittedRowNormalization, NormalizationChainParams,
        RowNormalization, RowNormalizationParams,
    };

    let row_centers: Vec<_> = (0..tm.nrows).map(|i| 0.25 + i as f64).collect();
    let row_scales: Vec<_> = (0..tm.nrows)
        .map(|i| if i % 2 == 0 { -0.5 } else { 4.0 })
        .collect();
    let column_centers: Vec<_> = (0..tm.ncols).map(|j| -0.75 + j as f64).collect();
    let column_scales: Vec<_> = (0..tm.ncols)
        .map(|j| if j % 2 == 0 { 2.0 } else { -4.0 })
        .collect();
    for center in [false, true] {
        for scale in [false, true] {
            let rows = RowNormalizationParams::from_parts(
                tm.nrows,
                center.then(|| row_centers.clone()),
                scale.then(|| row_scales.clone()),
            );
            let columns = ColumnNormalizationParams::from_parts(
                tm.ncols,
                center.then(|| column_centers.clone()),
                scale.then(|| column_scales.clone()),
            );
            let row_op = rows.view().apply_frozen(matrix);
            let row_first = NormalizationChainParams::from_parts(
                FittedRowNormalization::from_parts(RowNormalization::standardize(), rows.view()),
                columns.view(),
            );
            let column_first = NormalizationChainParams::from_parts(
                columns.view(),
                FittedRowNormalization::from_parts(RowNormalization::standardize(), rows.view()),
            );
            let repeated =
                NormalizationChainParams::from_parts(row_first.view(), column_first.view());
            let rc_op = row_first.view().apply_frozen(matrix);
            let cr_op = column_first.view().apply_frozen(matrix);
            let repeated_op = repeated.view().apply_frozen(matrix);
            let cc_op = NormalizationChainParams::from_parts(columns.view(), columns.view())
                .apply_frozen(matrix);
            let rr_op = NormalizationChainParams::from_parts(
                FittedRowNormalization::from_parts(RowNormalization::standardize(), rows.view()),
                FittedRowNormalization::from_parts(RowNormalization::standardize(), rows.view()),
            )
            .apply_frozen(matrix);
            let row_expected = materialize_rows(&tm.dense, rows.centers(), rows.scales());
            let rc_expected = materialize(&row_expected, columns.centers(), columns.scales());
            let cr_expected = materialize_rows(
                &materialize(&tm.dense, columns.centers(), columns.scales()),
                rows.centers(),
                rows.scales(),
            );
            let repeated_expected = materialize_rows(
                &materialize(&rc_expected, columns.centers(), columns.scales()),
                rows.centers(),
                rows.scales(),
            );

            macro_rules! check {
                ($op:expr, $expected:expr) => {
                    for (i, expected) in $expected.iter().enumerate() {
                        let row = $op.row(i);
                        let (indices, values) = matrix.sparse_row(i);
                        assert!(std::ptr::eq(row.normalization(), $op.normalization()));
                        assert_eq!(row.column_indices().as_ptr(), indices.as_ptr());
                        assert_eq!(row.values().as_ptr(), values.as_ptr());
                        assert_eq!(row.len(), tm.ncols);
                        assert_eq!(row.is_empty(), tm.ncols == 0);
                        let mut affine: Vec<_> =
                            (0..row.len()).map(|j| row.implicit_value(j)).collect();
                        let corrections: Vec<_> = row.stored_corrections().collect();
                        assert_eq!(
                            corrections.iter().map(|(j, _)| *j).collect::<Vec<_>>(),
                            indices
                        );
                        for (j, correction) in corrections {
                            affine[j] += correction;
                        }
                        assert_close(&affine, expected, EPS);
                        for (j, &value) in expected.iter().enumerate() {
                            approx::assert_relative_eq!(row.get(j), value, epsilon = EPS);
                            approx::assert_relative_eq!(
                                row.normalize_value(j, tm.dense[i][j]),
                                value,
                                epsilon = EPS
                            );
                        }
                        for j in [tm.ncols, usize::MAX] {
                            assert!(
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                                    || row.get(j)
                                ))
                                .is_err()
                            );
                            assert!(
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                                    || row.normalize_value(j, 0.)
                                ))
                                .is_err()
                            );
                            assert!(
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                                    || row.implicit_value(j)
                                ))
                                .is_err()
                            );
                        }
                    }
                    for i in [tm.nrows, usize::MAX] {
                        assert!(
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| $op.row(i)))
                                .is_err()
                        );
                    }
                };
            }
            check!(row_op, row_expected);
            check!(rc_op, rc_expected);
            check!(cr_op, cr_expected);
            check!(repeated_op, repeated_expected);
            check!(
                cc_op,
                materialize(
                    &materialize(&tm.dense, columns.centers(), columns.scales()),
                    columns.centers(),
                    columns.scales()
                )
            );
            check!(
                rr_op,
                materialize_rows(&row_expected, rows.centers(), rows.scales())
            );
            assert_eq!(
                row_op.normalization().centers().map(<[f64]>::as_ptr),
                rows.centers().map(<[f64]>::as_ptr)
            );
            assert_eq!(
                row_op.normalization().scales().map(<[f64]>::as_ptr),
                rows.scales().map(<[f64]>::as_ptr)
            );
        }
    }
}

struct CountingView<'a> {
    values: &'a [f64],
    reads: Cell<usize>,
}

impl VectorView<f64> for CountingView<'_> {
    fn len(&self) -> usize {
        self.values.len()
    }

    fn get(&self, index: usize) -> f64 {
        self.reads.set(self.reads.get() + 1);
        self.values[index]
    }
}

fn cached_sparse_products_touch_only_stored_rows<M>(build: &impl Fn(&TestMatrix) -> M)
where
    M: SparseColumns<f64>,
{
    let tm = column_view_matrix();
    let lazy = LazyMatrix::<_>::from_column_parts(build(&tm), Some(vec![0.5; 4]), None);
    let column = lazy.sparse_column(0);
    let vector = CountingView {
        values: &[1.0, 2.0, 3.0, 4.0],
        reads: Cell::new(0),
    };
    column.dot_with_sum(&vector, 10.0);
    assert_eq!(vector.reads.get(), column.values().len());

    let weights = CountingView {
        values: &[0.5, 1.0, 1.5, 2.0],
        reads: Cell::new(0),
    };
    vector.reads.set(0);
    column.weighted_dot_with_sum(&vector, &weights, 15.0);
    assert_eq!(vector.reads.get(), column.values().len());
    assert_eq!(weights.reads.get(), column.values().len());
}

/// Check the dense update's arithmetic order, signed zeros, and nonfinite values.
pub fn run_dense_column_updates_suite<F, M>(build: impl Fn(&[F]) -> M)
where
    F: lazymatrix::Scalar,
    M: RawColumns<F>,
{
    let one = F::one();
    let zero = F::zero();
    let large = F::epsilon().recip() * F::from_u32(2).unwrap();
    for (raw, center, scale, alpha, initial, expected) in [
        (
            F::max_value(),
            F::max_value(),
            one,
            one,
            F::max_value(),
            F::max_value(),
        ),
        (one, one, one, one, large, large),
        (-zero, zero, one, one, -zero, -zero),
        (F::infinity(), zero, one, zero, one, F::nan()),
        (one, F::infinity(), one, one, one, F::neg_infinity()),
        (one, zero, F::infinity(), one, one, one),
        (one, zero, F::nan(), one, one, F::nan()),
    ] {
        let matrix =
            LazyMatrix::from_column_parts(build(&[raw; 65]), Some(vec![center]), Some(vec![scale]));
        let mut destination = Vec::with_capacity(80);
        destination.resize(65, initial);
        matrix.column(0).scaled_add_to(alpha, &mut destination);
        for actual in destination {
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual, expected);
                assert_eq!(actual.is_sign_negative(), expected.is_sign_negative());
            }
        }
    }

    let two = one + one;
    for len in [35, 65, 129] {
        for overflow in [None, Some(0), Some(len - 1)] {
            let mut values = vec![one; len];
            if let Some(row) = overflow {
                values[row] = F::max_value();
            }
            let matrix = build(&values);
            for offset in [zero, one, -one] {
                let mut output = vec![one; len];
                let finite = matrix
                    .raw_column(0)
                    .affine_add_to_checked(two, offset, &mut output);
                assert_eq!(finite, overflow.is_none());
                for (row, value) in output.into_iter().enumerate() {
                    let expected = if overflow == Some(row) {
                        F::infinity()
                    } else {
                        one + two + offset
                    };
                    assert_eq!(value, expected);
                }
            }
        }
        // Dense backends add the offset after adding the raw contribution.
        let matrix = build(&vec![-F::max_value(); len]);
        let mut output = vec![F::max_value(); len];
        let column = matrix.raw_column(0);
        assert!(column.affine_add_to_checked(one, F::max_value(), &mut output));
        assert!(output.iter().all(|&value| value == F::max_value()));
        column.affine_add_to(one, F::max_value(), &mut output);
        assert!(output.iter().all(|&value| value == F::max_value()));
    }
}

/// Check reduction tails, normalization, indexed inputs, and floating-point types.
pub fn run_column_reductions_suite<F, M, V>(
    build: impl Fn(&[F]) -> M,
    to_vector: impl Fn(&[F]) -> V,
) where
    F: lazymatrix::Scalar + Send + Sync + approx::RelativeEq<Epsilon = F> + 'static,
    M: RawColumns<F> + lazymatrix::MatrixErrorType,
    V: VectorView<F>,
{
    let epsilon = F::epsilon() * F::from_u32(128).unwrap();
    let check = |actual: F, expected: F| {
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else if expected.is_infinite() {
            assert_eq!(actual, expected);
        } else {
            approx::assert_relative_eq!(
                actual,
                expected,
                epsilon = epsilon,
                max_relative = epsilon
            );
        }
    };
    let mut rng = ChaCha8Rng::seed_from_u64(8421);
    for len in (0..=33).chain([65, 129, 257]) {
        let raw: Vec<F> = (0..len)
            .map(|_| F::from_i32(rng.random_range(-16..=16)).unwrap() / F::from_u32(8).unwrap())
            .collect();
        let vector: Vec<F> = (0..len)
            .map(|_| F::from_i32(rng.random_range(-16..=16)).unwrap() / F::from_u32(16).unwrap())
            .collect();
        let native = to_vector(&vector);
        let weights: Vec<F> = (0..len)
            .map(|i| F::from_i32(i % 7 - 3).unwrap() / F::from_u32(4).unwrap())
            .collect();
        let native_weights = to_vector(&weights);
        let indexed_vector = IndexedColumnVector { values: &vector };
        let indexed_weights = IndexedColumnVector { values: &weights };
        let expected_sum = vector.iter().copied().sum();
        check(VectorView::sum(&native), expected_sum);
        check(VectorView::sum(&vector), expected_sum);
        check(VectorView::sum(vector.as_slice()), expected_sum);
        check(VectorView::sum(&indexed_vector), expected_sum);
        for center in [F::zero(), F::from_f64(0.375).unwrap()] {
            for scale in [F::one(), F::from_f64(-1.75).unwrap()] {
                let matrix = LazyMatrix::from_column_parts(
                    build(&raw),
                    Some(vec![center]),
                    Some(vec![scale]),
                );
                let column = matrix.column(0);
                let logical: Vec<F> = raw.iter().map(|&x| (x - center) / scale).collect();
                if let Some(squares) = column.raw().centered_sum_squares(center) {
                    check(
                        squares,
                        raw.iter().map(|&x| (x - center) * (x - center)).sum(),
                    );
                }
                check(column.sum(), logical.iter().copied().sum());
                check(column.norm_squared(), logical.iter().map(|&x| x * x).sum());
                let expected = logical.iter().zip(&vector).map(|(&x, &y)| x * y).sum();
                check(column.dot(&vector), expected);
                check(
                    column.dot_with_sum(&vector, vector.iter().copied().sum()),
                    expected,
                );
                check(column.dot(&native), expected);
                check(
                    column.dot_with_sum(&native, vector.iter().copied().sum()),
                    expected,
                );
                let fallback = IndexedColumnVector { values: &vector };
                check(
                    column.dot_with_sum(&fallback, vector.iter().copied().sum()),
                    expected,
                );
                let expected_dot = logical
                    .iter()
                    .zip(&weights)
                    .zip(&vector)
                    .map(|((&x, &w), &v)| x * w * v)
                    .sum();
                let expected_norm = logical.iter().zip(&weights).map(|(&x, &w)| w * x * x).sum();
                let expected_sum = logical.iter().zip(&weights).map(|(&x, &w)| w * x).sum();
                for weights in [&native_weights as &dyn VectorView<F>, &indexed_weights] {
                    let mut sums = [F::nan()];
                    let mut squares = [F::nan()];
                    matrix
                        .weighted_column_sums_and_squared_norms_into(
                            weights,
                            &mut sums,
                            &mut squares,
                        )
                        .unwrap();
                    check(sums[0], expected_sum);
                    check(squares[0], expected_norm);
                }
                let weighted_sum = vector.iter().zip(&weights).map(|(&v, &w)| v * w).sum();
                for input in [&native as &dyn VectorView<F>, &indexed_vector] {
                    for weights in [&native_weights as &dyn VectorView<F>, &indexed_weights] {
                        check(column.weighted_dot(input, weights), expected_dot);
                        check(
                            column.weighted_dot_with_sum(input, weights, weighted_sum),
                            expected_dot,
                        );
                        check(column.weighted_norm_squared(weights), expected_norm);
                        check(
                            column.weighted_norm_squared_with_sum(weights, F::nan()),
                            expected_norm,
                        );
                    }
                }
            }
        }
    }

    let center = if F::epsilon() < F::from_f64(1e-10).unwrap() {
        F::from_f64(1e12).unwrap()
    } else {
        F::from_f64(1_048_576.0).unwrap()
    };
    let raw: Vec<F> = (0..33)
        .map(|i| center + F::from_i32(i % 7 - 3).unwrap() / F::from_u32(8).unwrap())
        .collect();
    let matrix = LazyMatrix::from_column_parts(build(&raw), Some(vec![center]), None);
    check(
        matrix.column(0).norm_squared(),
        raw.iter().map(|&x| (x - center) * (x - center)).sum(),
    );
    let weights = to_vector(&vec![F::one(); raw.len()]);
    check(
        matrix.column(0).weighted_norm_squared(&weights),
        raw.iter().map(|&x| (x - center) * (x - center)).sum(),
    );

    // At this offset, summing raw products loses the difference of one ULP.
    let one = F::one();
    let two = one + one;
    let center = F::epsilon().recip() * two;
    for len in [2, 65] {
        let mut raw = vec![center; len];
        raw[len / 2] = center + two;
        let op = LazyMatrix::from_column_parts(build(&raw), Some(vec![center]), None);
        let column = op.column(0);
        let ones = vec![one; len];
        let input = to_vector(&ones);
        let indexed = IndexedColumnVector { values: &ones };
        let sum = F::from_usize(len).unwrap();
        assert_eq!(column.sum(), two);
        assert_eq!(column.dot(&input), two);
        assert_eq!(column.dot_with_sum(&indexed, sum), two);
        assert_eq!(column.weighted_dot(&input, &input), two);
        assert_eq!(column.weighted_dot_with_sum(&input, &indexed, sum), two);
        let mut sums = [F::nan()];
        let mut squares = [F::nan()];
        op.weighted_column_sums_and_squared_norms_into(&input, &mut sums, &mut squares)
            .unwrap();
        assert_eq!(sums[0], two);
        assert_eq!(squares[0], two * two);
    }

    let mut sums = [F::nan()];
    let mut squares = [F::nan()];

    // Normalizing first avoids both overflow and underflow of raw squares.
    for scale in [F::max_value(), F::min_positive_value()] {
        let raw = vec![scale; 65];
        let matrix = LazyMatrix::from_column_parts(build(&raw), None, Some(vec![scale]));
        let weights = to_vector(&[F::one(); 65]);
        let expected = F::from_u32(65).unwrap();
        check(matrix.column(0).weighted_norm_squared(&weights), expected);
        matrix
            .weighted_column_sums_and_squared_norms_into(&weights, &mut sums, &mut squares)
            .unwrap();
        check(sums[0], expected);
        check(squares[0], expected);
    }

    for exceptional in [F::infinity(), F::neg_infinity(), F::nan()] {
        let mut raw = vec![F::one(); 17];
        raw[8] = exceptional;
        let matrix = LazyMatrix::<_, lazymatrix::ColumnNormalizationParams<F>>::from_column_parts(
            build(&raw),
            None,
            None,
        );
        let column = matrix.column(0);
        check(column.sum(), raw.iter().copied().sum());
        check(column.dot(&[F::one(); 17]), raw.iter().copied().sum());
        check(
            column.dot_with_sum(&to_vector(&[F::one(); 17]), F::from_u32(17).unwrap()),
            raw.iter().copied().sum(),
        );
        check(column.norm_squared(), raw.iter().map(|&x| x * x).sum());
        check(VectorView::sum(&to_vector(&raw)), raw.iter().copied().sum());
        check(
            column.weighted_dot_with_sum(
                &to_vector(&[F::one(); 17]),
                &to_vector(&[F::one(); 17]),
                F::from_u32(17).unwrap(),
            ),
            raw.iter().copied().sum(),
        );
        check(
            column.weighted_norm_squared(&to_vector(&[F::one(); 17])),
            raw.iter().map(|&x| x * x).sum(),
        );
        matrix
            .weighted_column_sums_and_squared_norms_into(
                &to_vector(&[F::one(); 17]),
                &mut sums,
                &mut squares,
            )
            .unwrap();
        check(sums[0], raw.iter().copied().sum());
        check(squares[0], raw.iter().map(|&x| x * x).sum());
        let matrix = LazyMatrix::from_column_parts(
            build(&[F::one(); 17]),
            Some(vec![exceptional]),
            Some(vec![F::from_f64(-2.0).unwrap()]),
        );
        let deviation = (F::one() - exceptional) / F::from_f64(-2.0).unwrap();
        check(
            matrix.column(0).norm_squared(),
            F::from_u32(17).unwrap() * deviation * deviation,
        );
    }
}

/// Exercise storage-order reductions while logical borrowing stays unavailable.
pub fn run_reversed_column_reductions_suite<F, M, V>(
    build: impl Fn(&[F]) -> M,
    to_vector: impl Fn(&[F]) -> V,
) where
    F: lazymatrix::Scalar + approx::RelativeEq<Epsilon = F> + Send + Sync + 'static,
    M: RawColumns<F> + lazymatrix::MatrixErrorType,
    V: VectorView<F>,
{
    run_column_reductions_suite(
        |values| {
            let matrix = build(values);
            let column = matrix.raw_column(0);
            assert!(
                column.centered_sum(F::zero()).is_some(),
                "length {}",
                values.len()
            );
            assert!(
                column.centered_sum_squares(F::zero()).is_some(),
                "length {}",
                values.len()
            );
            if values.len() > 1 {
                assert!(column.dense_values().is_none());
            }
            drop(column);
            matrix
        },
        to_vector,
    );
}

/// Check that a vector hook borrows exactly the expected storage range.
pub fn check_contiguous_vector<V: VectorView<f64>>(vector: &V, expected: &[f64], ptr: *const f64) {
    let values = vector.contiguous_values().unwrap();
    assert_eq!(values, expected);
    assert_eq!(values.len(), vector.len());
    assert_eq!(values.as_ptr(), ptr);
}

/// Check that a column hook borrows exactly the expected storage range.
pub fn check_contiguous_column<C: lazymatrix::RawColumn<f64>>(
    column: &C,
    expected: &[f64],
    ptr: *const f64,
) {
    let values = column.dense_values().unwrap();
    assert_eq!(values, expected);
    assert_eq!(values.len(), column.len());
    assert_eq!(values.as_ptr(), ptr);
}

/// Compare reductions on borrowed layouts with an independent logical oracle.
pub fn check_column_reduction_view<M: RawColumns<f64>, V: VectorView<f64>>(
    matrix: &M,
    vector: &V,
    raw: &[f64],
    input: &[f64],
) {
    let lazy = LazyMatrix::from_column_parts(matrix, Some(vec![0.375]), Some(vec![-1.75]));
    let column = lazy.column(0);
    let logical: Vec<_> = raw.iter().map(|x| (x - 0.375) / -1.75).collect();
    let expected = dot(&logical, input);
    approx::assert_relative_eq!(
        VectorView::sum(vector),
        input.iter().sum::<f64>(),
        epsilon = EPS
    );
    approx::assert_relative_eq!(column.sum(), logical.iter().sum::<f64>(), epsilon = EPS);
    approx::assert_relative_eq!(
        column.norm_squared(),
        dot(&logical, &logical),
        epsilon = EPS
    );
    approx::assert_relative_eq!(column.dot(vector), expected, epsilon = EPS);
    approx::assert_relative_eq!(
        column.dot_with_sum(vector, input.iter().sum()),
        expected,
        epsilon = EPS
    );
    let expected_dot: f64 = logical.iter().zip(input).map(|(&x, &v)| x * v * v).sum();
    approx::assert_relative_eq!(
        column.weighted_dot(vector, vector),
        expected_dot,
        epsilon = EPS
    );
    approx::assert_relative_eq!(
        column.weighted_dot_with_sum(vector, vector, dot(input, input)),
        expected_dot,
        epsilon = EPS
    );
    let expected_norm: f64 = logical.iter().zip(input).map(|(&x, &w)| w * x * x).sum();
    approx::assert_relative_eq!(
        column.weighted_norm_squared(vector),
        expected_norm,
        epsilon = EPS
    );
}

struct IndexedColumnVector<'a, F> {
    values: &'a [F],
}

impl<F: lazymatrix::Scalar> VectorView<F> for IndexedColumnVector<'_, F> {
    fn len(&self) -> usize {
        self.values.len()
    }
    fn get(&self, index: usize) -> F {
        self.values[index]
    }
}

pub fn check_normalized_column<C: lazymatrix::LogicalColumn<f64>>(column: &C, expected: &[f64]) {
    assert_eq!(column.len(), expected.len());
    assert_eq!(column.is_empty(), expected.is_empty());
    let vector: Vec<_> = (0..expected.len()).map(|i| 0.75 - i as f64 / 3.).collect();
    let weights: Vec<_> = (0..expected.len()).map(|i| (i % 5) as f64 - 2.).collect();
    let check = |actual, expected| {
        approx::assert_relative_eq!(actual, expected, epsilon = EPS, max_relative = EPS);
    };
    for (i, &value) in expected.iter().enumerate() {
        check(column.get(i), value);
    }
    check(column.sum(), expected.iter().sum());
    check(column.norm_squared(), expected.iter().map(|v| v * v).sum());
    let dot = expected.iter().zip(&vector).map(|(v, x)| v * x).sum();
    check(column.dot(&vector), dot);
    check(
        column.dot_with_sum(vector.as_slice(), vector.iter().sum()),
        dot,
    );
    let weighted_dot = expected
        .iter()
        .zip(&weights)
        .zip(&vector)
        .map(|((v, w), x)| v * w * x)
        .sum();
    check(column.weighted_dot(&vector, &weights), weighted_dot);
    check(
        column.weighted_dot_with_sum(
            vector.as_slice(),
            weights.as_slice(),
            vector.iter().zip(&weights).map(|(x, w)| x * w).sum(),
        ),
        weighted_dot,
    );
    let squared = expected.iter().zip(&weights).map(|(v, w)| w * v * v).sum();
    check(column.weighted_norm_squared(&weights), squared);
    check(
        column.weighted_norm_squared_with_sum(weights.as_slice(), weights.iter().sum()),
        squared,
    );
    for alpha in [0., -1.5, 2.] {
        let mut out = vector.clone();
        column.scaled_add_to(alpha, out.as_mut_slice());
        for ((actual, old), value) in out.into_iter().zip(&vector).zip(expected) {
            check(actual, old + alpha * value);
        }
    }
}

fn normalized_column_cases() -> Vec<TestMatrix> {
    vec![
        column_view_matrix(),
        random_matrix(178, 7, 3, 0.35),
        random_matrix(179, 3, 7, 1.),
        random_matrix(180, 0, 3, 0.),
        random_matrix(181, 3, 0, 0.),
        random_matrix(182, 4, 3, 0.),
    ]
}

/// Check row-dependent stages on borrowed, potentially strided matrix storage.
pub fn check_normalized_column_view<M: RawColumns<f64> + lazymatrix::MatrixRead<f64>>(matrix: &M) {
    use lazymatrix::{
        ColumnNormalizationParams, FittedRowNormalization, NormalizationChainParams,
        RowNormalization, RowNormalizationParams,
    };
    let raw: Vec<Vec<_>> = (0..matrix.nrows())
        .map(|i| (0..matrix.ncols()).map(|j| matrix.get(i, j)).collect())
        .collect();
    let rows = RowNormalizationParams::from_parts(
        matrix.nrows(),
        Some((0..matrix.nrows()).map(|i| i as f64 + 0.5).collect()),
        Some(
            (0..matrix.nrows())
                .map(|i| if i % 2 == 0 { -2. } else { 0.5 })
                .collect(),
        ),
    );
    let columns = ColumnNormalizationParams::from_parts(
        matrix.ncols(),
        Some((0..matrix.ncols()).map(|j| j as f64 - 0.25).collect()),
        Some(vec![-4.; matrix.ncols()]),
    );
    let row_expected = materialize_rows(&raw, rows.centers(), rows.scales());
    let expected = materialize(&row_expected, columns.centers(), columns.scales());
    let row_op = rows.view().apply_frozen(matrix);
    let op = NormalizationChainParams::from_parts(
        FittedRowNormalization::from_parts(RowNormalization::standardize(), rows.view()),
        columns.view(),
    )
    .apply_frozen(matrix);
    for j in 0..matrix.ncols() {
        check_normalized_column(
            &row_op.column(j),
            &row_expected.iter().map(|row| row[j]).collect::<Vec<_>>(),
        );
        check_normalized_column(
            &op.column(j),
            &expected.iter().map(|row| row[j]).collect::<Vec<_>>(),
        );
    }
}

fn row_and_chain_columns_match_dense<M: RawColumns<f64>>(build: &impl Fn(&TestMatrix) -> M) {
    use lazymatrix::{
        ColumnNormalizationParams, Columns, FittedRowNormalization, NormalizationChainParams,
        RowNormalization, RowNormalizationParams,
    };

    for tm in normalized_column_cases() {
        let matrix = build(&tm);
        for center in [false, true] {
            for scale in [false, true] {
                let rows = RowNormalizationParams::from_parts(
                    tm.nrows,
                    center.then(|| (0..tm.nrows).map(|i| 0.25 + i as f64).collect()),
                    scale.then(|| {
                        (0..tm.nrows)
                            .map(|i| if i % 2 == 0 { -0.5 } else { 4. })
                            .collect()
                    }),
                );
                let columns = ColumnNormalizationParams::from_parts(
                    tm.ncols,
                    center.then(|| (0..tm.ncols).map(|j| -0.75 + j as f64).collect()),
                    scale.then(|| {
                        (0..tm.ncols)
                            .map(|j| if j % 2 == 0 { 2. } else { -4. })
                            .collect()
                    }),
                );
                let fitted_rows = FittedRowNormalization::from_parts(
                    RowNormalization::standardize(),
                    rows.view(),
                );
                let rc = NormalizationChainParams::from_parts(fitted_rows, columns.view());
                let cr = NormalizationChainParams::from_parts(columns.view(), fitted_rows);
                let row_expected = materialize_rows(&tm.dense, rows.centers(), rows.scales());
                let rc_expected = materialize(&row_expected, columns.centers(), columns.scales());
                let cr_expected = materialize_rows(
                    &materialize(&tm.dense, columns.centers(), columns.scales()),
                    rows.centers(),
                    rows.scales(),
                );
                macro_rules! check {
                    ($params:expr, $expected:expr) => {{
                        let op = LazyMatrix::from_parts(&matrix, $params);
                        let expected = $expected;
                        for j in 0..tm.ncols {
                            let column = op.column(j);
                            assert!(std::ptr::eq(column.normalization(), op.normalization()));
                            let values: Vec<_> = expected.iter().map(|r| r[j]).collect();
                            check_normalized_column(&column, &values);
                            check_normalized_column(&Columns::column(&op, j), &values);
                            for (i, &value) in values.iter().enumerate() {
                                approx::assert_relative_eq!(
                                    column.normalize_value(i, tm.dense[i][j]),
                                    value,
                                    epsilon = EPS
                                );
                            }
                        }
                        for j in [tm.ncols, usize::MAX] {
                            assert!(
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                                    || op.column(j)
                                ))
                                .is_err()
                            );
                        }
                    }};
                }
                check!(rows.view(), &row_expected);
                check!(fitted_rows, &row_expected);
                check!(rc.view(), &rc_expected);
                check!(cr.view(), &cr_expected);
                check!(
                    NormalizationChainParams::from_parts(rc.view(), cr.view()),
                    &materialize_rows(
                        &materialize(&rc_expected, columns.centers(), columns.scales()),
                        rows.centers(),
                        rows.scales()
                    )
                );
                check!(
                    NormalizationChainParams::from_parts(columns.view(), columns.view()),
                    &materialize(
                        &materialize(&tm.dense, columns.centers(), columns.scales()),
                        columns.centers(),
                        columns.scales()
                    )
                );
                check!(
                    NormalizationChainParams::from_parts(fitted_rows, fitted_rows),
                    &materialize_rows(&row_expected, rows.centers(), rows.scales())
                );
                check!(rows, &row_expected);
            }
        }
    }
}

fn row_and_chain_sparse_columns_match_dense<M: SparseColumns<f64>>(
    build: &impl Fn(&TestMatrix) -> M,
) {
    use lazymatrix::{
        ColumnNormalizationParams, FittedRowNormalization, NormalizationChainParams,
        RowNormalization, RowNormalizationParams,
    };

    for tm in normalized_column_cases() {
        let matrix = build(&tm);
        let rows = RowNormalizationParams::from_parts(
            tm.nrows,
            Some((0..tm.nrows).map(|i| i as f64 - 0.5).collect()),
            Some(
                (0..tm.nrows)
                    .map(|i| if i % 2 == 0 { -2. } else { 0.5 })
                    .collect(),
            ),
        );
        let columns = ColumnNormalizationParams::from_parts(
            tm.ncols,
            Some((0..tm.ncols).map(|j| j as f64 + 0.25).collect()),
            Some(vec![-4.; tm.ncols]),
        );
        let expected_rows = materialize_rows(&tm.dense, rows.centers(), rows.scales());
        macro_rules! check {
            ($params:expr, $expected:expr) => {{
                let op = LazyMatrix::from_parts(&matrix, $params);
                let expected = $expected;
                for j in 0..tm.ncols {
                    let column = op.sparse_column(j);
                    let (indices, values) = matrix.sparse_column(j);
                    assert_eq!(column.row_indices().as_ptr(), indices.as_ptr());
                    assert_eq!(column.values().as_ptr(), values.as_ptr());
                    assert!(std::ptr::eq(column.normalization(), op.normalization()));
                    let logical: Vec<_> = expected.iter().map(|r| r[j]).collect();
                    check_normalized_column(&column, &logical);
                    let mut affine: Vec<_> =
                        (0..tm.nrows).map(|i| column.implicit_value(i)).collect();
                    for (i, correction) in column.stored_corrections() {
                        affine[i] += correction;
                    }
                    assert_close(&affine, &logical, EPS);
                }
                for j in [tm.ncols, usize::MAX] {
                    assert!(
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                            || op.sparse_column(j)
                        ))
                        .is_err()
                    );
                }
            }};
        }
        check!(rows.view(), &expected_rows);
        check!(
            NormalizationChainParams::from_parts(
                FittedRowNormalization::from_parts(RowNormalization::standardize(), rows.view()),
                columns.view()
            ),
            &materialize(&expected_rows, columns.centers(), columns.scales())
        );
    }
}

/// Run logical-column checks shared by dense and sparse storage backends.
pub fn run_logical_columns_suite<M>(build: impl Fn(&TestMatrix) -> M)
where
    M: RawColumns<f64> + ColumnStats<f64>,
{
    row_and_chain_columns_match_dense(&build);
    submatrix_columns_match_dense(&build);
    weighted_norms_preserve_implicit_contributions(&build);
    weighted_norms_ignore_rounded_total_weights(&build);
    weighted_norms_preserve_nonfinite_arithmetic(&build);
    weighted_norms_normalize_before_squaring(&build);
    let tm = column_view_matrix();
    let centers = vec![0.5, -1.0, 2.0, 3.0];
    let scales = vec![2.0, -4.0, 0.5, -1.5];
    let vector = vec![1.5, -2.0, 0.25, 3.0];
    let weights = vec![0.5, 2.0, 1.25, 3.0];

    for &use_center in &[false, true] {
        for &use_scale in &[false, true] {
            let active_centers = use_center.then(|| centers.clone());
            let active_scales = use_scale.then(|| scales.clone());
            let lazy = LazyMatrix::from_column_parts(
                build(&tm),
                active_centers.clone(),
                active_scales.clone(),
            );
            let dense = materialize(
                &tm.dense,
                active_centers.as_deref(),
                active_scales.as_deref(),
            );

            let shared = lazy.normalization().view().apply(lazy.data());
            for j in 0..tm.ncols {
                let column = shared.column(j);
                let expected: Vec<f64> = dense.iter().map(|row| row[j]).collect();
                for (i, &value) in expected.iter().enumerate() {
                    approx::assert_relative_eq!(column.get(i), value, epsilon = EPS);
                }
                let expected_dot = dot(&expected, &vector);
                let expected_weighted_dot = expected
                    .iter()
                    .zip(&vector)
                    .zip(&weights)
                    .map(|((&x, &v), &w)| x * v * w)
                    .sum::<f64>();
                let expected_weighted_norm = expected
                    .iter()
                    .zip(&weights)
                    .map(|(&x, &w)| w * x * x)
                    .sum::<f64>();

                approx::assert_abs_diff_eq!(column.sum(), expected.iter().sum(), epsilon = EPS);
                approx::assert_abs_diff_eq!(
                    column.norm_squared(),
                    expected.iter().map(|x| x * x).sum::<f64>(),
                    epsilon = EPS
                );
                approx::assert_abs_diff_eq!(column.dot(&vector), expected_dot, epsilon = EPS);
                approx::assert_abs_diff_eq!(
                    column.dot_with_sum(&vector, vector.iter().sum()),
                    expected_dot,
                    epsilon = EPS
                );
                approx::assert_abs_diff_eq!(
                    column.weighted_dot(&vector, &weights),
                    expected_weighted_dot,
                    epsilon = EPS
                );
                approx::assert_abs_diff_eq!(
                    column.weighted_dot_with_sum(
                        &vector,
                        &weights,
                        vector.iter().zip(&weights).map(|(v, w)| v * w).sum(),
                    ),
                    expected_weighted_dot,
                    epsilon = EPS
                );
                approx::assert_abs_diff_eq!(
                    column.weighted_norm_squared(&weights),
                    expected_weighted_norm,
                    epsilon = EPS
                );

                let mut destination = vec![1.0; tm.nrows];
                column.scaled_add_to(-0.75, &mut destination);
                let expected_destination: Vec<_> =
                    expected.iter().map(|&x| 1.0 - 0.75 * x).collect();
                assert_close(&destination, &expected_destination, EPS);
            }
        }
    }

    let matrix = build(&tm);
    let borrowed = LazyMatrix::new(
        &matrix,
        ColumnNormalization::new(Centering::Mean, Scaling::Sd { df: 0 }),
    )
    .unwrap();
    assert_eq!(borrowed.nrows(), tm.nrows);
    assert_eq!(borrowed.ncols(), tm.ncols);
    assert_eq!(borrowed.column(0).len(), tm.nrows);

    let lazy = LazyMatrix::<_>::from_column_parts(build(&tm), None, None);
    let short = vec![1.0; tm.nrows - 1];
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            lazy.column(0).dot(&short)
        }))
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut destination = short.clone();
            lazy.column(0).scaled_add_to(1.0, &mut destination);
        }))
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lazy.column(tm.ncols))).is_err()
    );

    let empty = TestMatrix {
        nrows: 0,
        ncols: 2,
        dense: Vec::new(),
        triplets: Vec::new(),
    };
    let empty = LazyMatrix::<_>::from_column_parts(build(&empty), None, None);
    let column = empty.column(0);
    assert!(column.is_empty());
    assert_eq!(column.sum(), 0.0);
    assert_eq!(column.norm_squared(), 0.0);
    assert_eq!(column.dot(&[]), 0.0);

    let nonfinite = TestMatrix {
        nrows: 3,
        ncols: 1,
        dense: vec![vec![f64::NAN], vec![0.0], vec![f64::INFINITY]],
        triplets: vec![(0, 0, f64::NAN), (2, 0, f64::INFINITY)],
    };
    let nonfinite = LazyMatrix::<_>::from_column_parts(build(&nonfinite), None, None);
    let column = nonfinite.column(0);
    assert!(column.sum().is_nan());
    assert!(column.dot(&[1.0, 2.0, 3.0]).is_nan());
    assert!(column.weighted_norm_squared(&[0.5, 1.0, 1.5]).is_nan());
}

fn weighted_norms_preserve_implicit_contributions<M: RawColumns<f64>>(
    build: &impl Fn(&TestMatrix) -> M,
) {
    for implicit_row in 0..3 {
        for explicit_zero in [false, true] {
            let dense: Vec<_> = (0..3)
                .map(|i| vec![if i == implicit_row { 0.0 } else { 1.0 }])
                .collect();
            let tm = TestMatrix {
                nrows: 3,
                ncols: 1,
                triplets: (0..3)
                    .filter(|&i| i != implicit_row || explicit_zero)
                    .map(|i| (i, 0, dense[i][0]))
                    .collect(),
                dense,
            };
            for scale in [1.0, -2.0] {
                let lazy =
                    LazyMatrix::from_column_parts(build(&tm), Some(vec![1.0]), Some(vec![scale]));
                for small_weight in [1.0, -1.0] {
                    let mut weights = [1e16; 3];
                    weights[implicit_row] = small_weight;
                    let column = lazy.column(0);
                    let expected = small_weight / (scale * scale);
                    approx::assert_abs_diff_eq!(
                        column.weighted_norm_squared(&weights),
                        expected,
                        epsilon = EPS
                    );
                    approx::assert_abs_diff_eq!(
                        column.weighted_norm_squared_with_sum(&weights, weights.iter().sum()),
                        expected,
                        epsilon = EPS
                    );
                }
            }
        }
    }
}

fn weighted_norms_ignore_rounded_total_weights<M: RawColumns<f64>>(
    build: &impl Fn(&TestMatrix) -> M,
) {
    let dense: Vec<_> = (0..8).map(|i| vec![1e12 + (i % 3) as f64]).collect();
    let tm = TestMatrix {
        nrows: 8,
        ncols: 1,
        triplets: (0..8).map(|i| (i, 0, dense[i][0])).collect(),
        dense,
    };
    let center = 1e12 + 1.0;
    let lazy = LazyMatrix::from_column_parts(build(&tm), Some(vec![center]), None);
    let weights: Vec<_> = (1..=8).map(|i| 0.1 * i as f64).collect();
    let expected: f64 = (0..8)
        .map(|i| weights[i] * (tm.dense[i][0] - center).powi(2))
        .sum();
    let column = lazy.column(0);
    approx::assert_abs_diff_eq!(
        column.weighted_norm_squared(&weights),
        expected,
        epsilon = EPS
    );
    for total in [weights.iter().sum(), weights.iter().rev().sum()] {
        approx::assert_abs_diff_eq!(
            column.weighted_norm_squared_with_sum(&weights, total),
            expected,
            epsilon = EPS
        );
    }
}

fn weighted_norms_preserve_nonfinite_arithmetic<M: RawColumns<f64>>(
    build: &impl Fn(&TestMatrix) -> M,
) {
    let empty = TestMatrix {
        nrows: 0,
        ncols: 1,
        dense: Vec::new(),
        triplets: Vec::new(),
    };
    let empty = LazyMatrix::from_column_parts(
        build(&empty),
        Some(vec![f64::NAN]),
        Some(vec![f64::INFINITY]),
    );
    assert_eq!(empty.column(0).weighted_norm_squared(&[]), 0.0);
    assert_eq!(
        empty.column(0).weighted_norm_squared_with_sum(&[], 0.0),
        0.0
    );
    let tm = TestMatrix {
        nrows: 3,
        ncols: 1,
        dense: vec![vec![1.0], vec![0.0], vec![2.0]],
        triplets: vec![(0, 0, 1.0), (2, 0, 2.0)],
    };
    for center in [0.0, 1.0, f64::INFINITY, f64::NAN] {
        for scale in [1.0, -2.0, f64::INFINITY, f64::NAN] {
            let lazy =
                LazyMatrix::from_column_parts(build(&tm), Some(vec![center]), Some(vec![scale]));
            for weights in [
                [1.0, 1.0, 1.0],
                [f64::INFINITY, 1.0, 1.0],
                [1.0, f64::INFINITY, 1.0],
                [1.0, f64::NAN, 1.0],
                [1.0, f64::NEG_INFINITY, 1.0],
                [0.0, 0.0, 0.0],
            ] {
                let expected: f64 = (0..3)
                    .map(|i| {
                        let value = (tm.dense[i][0] - center) / scale;
                        weights[i] * value * value
                    })
                    .sum();
                let column = lazy.column(0);
                for actual in [
                    column.weighted_norm_squared(&weights),
                    column.weighted_norm_squared_with_sum(&weights, weights.iter().sum()),
                ] {
                    if expected.is_nan() {
                        assert!(actual.is_nan(), "expected NaN, got {actual}");
                    } else if expected.is_infinite() {
                        assert_eq!(actual, expected);
                    } else {
                        approx::assert_abs_diff_eq!(actual, expected, epsilon = EPS);
                    }
                }
            }
        }
    }
}

fn weighted_norms_normalize_before_squaring<M: RawColumns<f64>>(build: &impl Fn(&TestMatrix) -> M) {
    for scale in [1e200, -1e200, 1e-200, -1e-200] {
        let tm = TestMatrix {
            nrows: 3,
            ncols: 1,
            dense: vec![vec![scale], vec![0.0], vec![2.0 * scale]],
            triplets: vec![(0, 0, scale), (2, 0, 2.0 * scale)],
        };
        let lazy = LazyMatrix::from_column_parts(build(&tm), None, Some(vec![scale]));
        let column = lazy.column(0);
        let weights = [1.0, -2.0, 3.0];
        approx::assert_abs_diff_eq!(column.weighted_norm_squared(&weights), 13.0);
        approx::assert_abs_diff_eq!(
            column.weighted_norm_squared_with_sum(&weights, weights.iter().sum()),
            13.0
        );
    }
}

fn sparse_columns_expose_raw_storage<M>(build: &impl Fn(&TestMatrix) -> M)
where
    M: SparseColumns<f64>,
{
    let tm = column_view_matrix();
    let matrix = build(&tm);

    let (rows, values) = matrix.sparse_column(0);
    assert_eq!(rows, &[0, 2, 3]);
    assert_eq!(values, &[1.0, 0.0, -2.0]);

    let (rows, values) = matrix.sparse_column(1);
    assert!(rows.is_empty());
    assert!(values.is_empty());

    let (rows, values) = matrix.sparse_column(2);
    assert_eq!(rows, &[0, 1, 2, 3]);
    assert_eq!(values, &[4.0, 5.0, 6.0, 7.0]);

    let (rows, values) = matrix.sparse_column(3);
    assert_eq!(rows, &[1]);
    assert_eq!(values, &[0.0]);

    let lazy = LazyMatrix::from_column_parts(matrix, Some(vec![0.5; 4]), Some(vec![2.0; 4]));
    let column = lazy.sparse_column(0);
    assert_eq!(column.implicit_value(), -0.25);
    assert_eq!(column.raw_sum(), -1.0);
    assert_eq!(
        column.stored_corrections().collect::<Vec<_>>(),
        vec![(0, 0.5), (2, 0.0), (3, -1.0)]
    );
}

fn lazy_columns_match_dense_oracle<M>(build: &impl Fn(&TestMatrix) -> M)
where
    M: SparseColumns<f64>,
{
    let tm = column_view_matrix();
    let centers = vec![0.5, -1.0, 2.0, 3.0];
    let scales = vec![2.0, -4.0, 0.5, -1.5];

    for &use_center in &[false, true] {
        for &use_scale in &[false, true] {
            let active_centers = use_center.then(|| centers.clone());
            let active_scales = use_scale.then(|| scales.clone());
            let lazy = LazyMatrix::from_column_parts(
                build(&tm),
                active_centers.clone(),
                active_scales.clone(),
            );
            let dense = materialize(
                &tm.dense,
                active_centers.as_deref(),
                active_scales.as_deref(),
            );

            let shared = lazy.normalization().view().apply(lazy.data());
            for j in 0..tm.ncols {
                let column = shared.sparse_column(j);
                assert_eq!(column.len(), tm.nrows);
                assert!(!column.is_empty());
                assert_eq!(
                    column.center(),
                    active_centers.as_ref().map_or(0.0, |c| c[j])
                );
                assert_eq!(column.scale(), active_scales.as_ref().map_or(1.0, |s| s[j]));

                let expected: Vec<f64> = dense.iter().map(|row| row[j]).collect();
                assert_close(&reconstruct_column(column), &expected, EPS);
            }
        }
    }
}

fn lazy_column_operations_match_dense_oracle<M>(build: &impl Fn(&TestMatrix) -> M)
where
    M: SparseColumns<f64>,
{
    let tm = column_view_matrix();
    let centers = vec![0.5, -1.0, 2.0, 3.0];
    let scales = vec![2.0, -4.0, 0.5, -1.5];
    let vector = vec![1.5, -2.0, 0.25, 3.0];
    let weights = vec![0.5, 2.0, 1.25, 3.0];
    let vector_sum = vector.iter().sum();
    let weighted_vector_sum = vector
        .iter()
        .zip(&weights)
        .map(|(&value, &weight)| value * weight)
        .sum();
    let weight_sum = weights.iter().sum();

    for &use_center in &[false, true] {
        for &use_scale in &[false, true] {
            let active_centers = use_center.then(|| centers.clone());
            let active_scales = use_scale.then(|| scales.clone());
            let lazy = LazyMatrix::from_column_parts(
                build(&tm),
                active_centers.clone(),
                active_scales.clone(),
            );
            let dense = materialize(
                &tm.dense,
                active_centers.as_deref(),
                active_scales.as_deref(),
            );

            for j in 0..tm.ncols {
                let column = lazy.sparse_column(j);
                let expected: Vec<f64> = dense.iter().map(|row| row[j]).collect();
                let expected_sum: f64 = expected.iter().sum();
                let expected_norm_squared: f64 = expected.iter().map(|value| value * value).sum();
                let expected_dot = dot(&expected, &vector);
                let expected_weighted_dot: f64 = expected
                    .iter()
                    .zip(&vector)
                    .zip(&weights)
                    .map(|((&column_value, &vector_value), &weight)| {
                        column_value * vector_value * weight
                    })
                    .sum();
                let expected_weighted_norm_squared: f64 = expected
                    .iter()
                    .zip(&weights)
                    .map(|(&column_value, &weight)| weight * column_value * column_value)
                    .sum();

                approx::assert_abs_diff_eq!(column.sum(), expected_sum, epsilon = EPS);
                approx::assert_abs_diff_eq!(
                    column.norm_squared(),
                    expected_norm_squared,
                    epsilon = EPS
                );
                approx::assert_abs_diff_eq!(column.dot(&vector), expected_dot, epsilon = EPS);
                approx::assert_abs_diff_eq!(
                    column.dot_with_sum(&vector, vector_sum),
                    expected_dot,
                    epsilon = EPS
                );
                approx::assert_abs_diff_eq!(
                    column.weighted_dot(&vector, &weights),
                    expected_weighted_dot,
                    epsilon = EPS
                );
                approx::assert_abs_diff_eq!(
                    column.weighted_dot_with_sum(&vector, &weights, weighted_vector_sum),
                    expected_weighted_dot,
                    epsilon = EPS
                );
                approx::assert_abs_diff_eq!(
                    column.weighted_norm_squared(&weights),
                    expected_weighted_norm_squared,
                    epsilon = EPS
                );
                approx::assert_abs_diff_eq!(
                    column.weighted_norm_squared_with_sum(&weights, weight_sum),
                    expected_weighted_norm_squared,
                    epsilon = EPS
                );
            }
        }
    }

    let lazy = LazyMatrix::<_>::from_column_parts(build(&tm), None, None);
    let column = lazy.sparse_column(0);
    let short = &vector[..vector.len() - 1];
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| column.dot(short))).is_err());
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            column.dot_with_sum(short, short.iter().sum())
        }))
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            column.weighted_dot(short, &weights)
        }))
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            column.weighted_dot(&vector, &weights[..weights.len() - 1])
        }))
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            column.weighted_dot_with_sum(short, &weights, 0.0)
        }))
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            column.weighted_norm_squared(&weights[..weights.len() - 1])
        }))
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            column.weighted_norm_squared_with_sum(&weights[..weights.len() - 1], 0.0)
        }))
        .is_err()
    );
}

fn lazy_column_operations_handle_nonfinite_values<M>(build: &impl Fn(&TestMatrix) -> M)
where
    M: SparseColumns<f64>,
{
    let tm = TestMatrix {
        nrows: 3,
        ncols: 1,
        dense: vec![vec![f64::NAN], vec![0.0], vec![f64::INFINITY]],
        triplets: vec![(0, 0, f64::NAN), (2, 0, f64::INFINITY)],
    };
    let lazy = LazyMatrix::<_>::from_column_parts(build(&tm), None, None);
    let column = lazy.sparse_column(0);
    let vector = [1.0, 2.0, 3.0];
    let weights = [0.5, 1.5, 2.0];
    let weighted_vector_sum = vector
        .iter()
        .zip(&weights)
        .map(|(&value, &weight)| value * weight)
        .sum();

    assert!(column.sum().is_nan());
    assert!(column.norm_squared().is_nan());
    assert!(column.dot(&vector).is_nan());
    assert!(column.dot_with_sum(&vector, vector.iter().sum()).is_nan());
    assert!(column.weighted_dot(&vector, &weights).is_nan());
    assert!(
        column
            .weighted_dot_with_sum(&vector, &weights, weighted_vector_sum)
            .is_nan()
    );
    assert!(column.weighted_norm_squared(&weights).is_nan());
    assert!(
        column
            .weighted_norm_squared_with_sum(&weights, weights.iter().sum())
            .is_nan()
    );
}

fn empty_and_out_of_bounds_columns<M>(build: &impl Fn(&TestMatrix) -> M)
where
    M: SparseColumns<f64>,
{
    let no_rows = TestMatrix {
        nrows: 0,
        ncols: 2,
        dense: Vec::new(),
        triplets: Vec::new(),
    };
    let lazy = LazyMatrix::<_>::from_column_parts(build(&no_rows), None, None);
    let column = lazy.sparse_column(0);
    assert_eq!(column.len(), 0);
    assert!(column.is_empty());
    assert!(column.row_indices().is_empty());
    assert!(column.values().is_empty());
    assert_eq!(column.center(), 0.0);
    assert_eq!(column.scale(), 1.0);
    assert_eq!(column.sum(), 0.0);
    assert_eq!(column.norm_squared(), 0.0);
    assert_eq!(column.dot(&[]), 0.0);
    assert_eq!(column.dot_with_sum(&[], 0.0), 0.0);
    assert_eq!(column.weighted_dot(&[], &[]), 0.0);
    assert_eq!(column.weighted_dot_with_sum(&[], &[], 0.0), 0.0);
    assert_eq!(column.weighted_norm_squared(&[]), 0.0);
    assert_eq!(column.weighted_norm_squared_with_sum(&[], 0.0), 0.0);

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lazy.sparse_column(2)));
    assert!(result.is_err());
}

fn reconstruct_column(column: LazySparseColumn<'_, f64>) -> Vec<f64> {
    let mut dense = vec![-column.center() / column.scale(); column.len()];
    for (&row, &value) in column.row_indices().iter().zip(column.values()) {
        dense[row] = (value - column.center()) / column.scale();
    }
    dense
}

fn column_view_matrix() -> TestMatrix {
    TestMatrix {
        nrows: 4,
        ncols: 4,
        dense: vec![
            vec![1.0, 0.0, 4.0, 0.0],
            vec![0.0, 0.0, 5.0, 0.0],
            vec![0.0, 0.0, 6.0, 0.0],
            vec![-2.0, 0.0, 7.0, 0.0],
        ],
        triplets: vec![
            (0, 0, 1.0),
            (2, 0, 0.0),
            (3, 0, -2.0),
            (0, 2, 4.0),
            (1, 2, 5.0),
            (2, 2, 6.0),
            (3, 2, 7.0),
            (1, 3, 0.0),
        ],
    }
}

/// Empty columns use IEEE results where a statistic is undefined, while
/// nonfinite stored values are never hidden by an aggregation.
fn empty_and_nonfinite_stats<M>(build: &impl Fn(&TestMatrix) -> M)
where
    M: ColumnStats<f64> + MatrixShape,
{
    let no_rows = TestMatrix {
        nrows: 0,
        ncols: 2,
        dense: Vec::new(),
        triplets: Vec::new(),
    };
    let matrix = build(&no_rows);
    assert!(
        matrix
            .col_means()
            .unwrap()
            .iter()
            .all(|value| value.is_nan())
    );
    assert!(
        matrix
            .col_sds(0)
            .unwrap()
            .iter()
            .all(|value| value.is_nan())
    );
    assert!(
        matrix
            .col_mins()
            .unwrap()
            .iter()
            .all(|value| value.is_nan())
    );
    assert!(
        matrix
            .col_ranges()
            .unwrap()
            .iter()
            .all(|value| value.is_nan())
    );
    assert_eq!(matrix.col_maxabs().unwrap(), vec![0.0, 0.0]);
    assert_eq!(matrix.col_l1().unwrap(), vec![0.0, 0.0]);
    assert_eq!(matrix.col_l2().unwrap(), vec![0.0, 0.0]);

    let params = ColumnNormalization::standardize().fit(&matrix).unwrap();
    assert_eq!(params.ncols(), no_rows.ncols);
    let lazy = LazyMatrix::from_parts(matrix, params);
    assert!(
        lazy.normalization()
            .centers()
            .unwrap()
            .iter()
            .all(|value| value.is_nan())
    );
    assert!(
        lazy.normalization()
            .scales()
            .unwrap()
            .iter()
            .all(|value| value.is_nan())
    );

    let nan_column = TestMatrix {
        nrows: 2,
        ncols: 1,
        dense: vec![vec![f64::NAN], vec![1.0]],
        triplets: vec![(0, 0, f64::NAN), (1, 0, 1.0)],
    };
    let matrix = build(&nan_column);
    assert!(matrix.col_means().unwrap()[0].is_nan());
    assert!(matrix.col_sds(0).unwrap()[0].is_nan());
    assert!(matrix.col_sds(1).unwrap()[0].is_nan());
    assert!(matrix.col_mins().unwrap()[0].is_nan());
    assert!(matrix.col_ranges().unwrap()[0].is_nan());
    assert!(matrix.col_maxabs().unwrap()[0].is_nan());
    assert!(matrix.col_l1().unwrap()[0].is_nan());
    assert!(matrix.col_l2().unwrap()[0].is_nan());
    assert!(matrix.col_l1_centered(&[0.0]).unwrap()[0].is_nan());
    assert!(matrix.col_l2_centered(&[0.0]).unwrap()[0].is_nan());
    assert!(matrix.col_maxabs_centered(&[0.0]).unwrap()[0].is_nan());
    let params = ColumnNormalization::standardize().fit(&matrix).unwrap();
    assert!(params.centers().unwrap()[0].is_nan());
    assert!(params.scales().unwrap()[0].is_nan());

    let implicit_zero = TestMatrix {
        nrows: 2,
        ncols: 1,
        dense: vec![vec![1.0], vec![0.0]],
        triplets: vec![(0, 0, 1.0)],
    };
    assert!(
        build(&implicit_zero)
            .col_maxabs_centered(&[f64::NAN])
            .unwrap()[0]
            .is_nan()
    );
}

/// Standard deviations retain small variation around a large offset.
fn column_sds_large_offset<M>(build: &impl Fn(&TestMatrix) -> M)
where
    M: ColumnStats<f64>,
{
    let offset = 1.0e12;
    let tm = TestMatrix {
        nrows: 3,
        ncols: 1,
        dense: vec![vec![offset + 1.0], vec![offset + 2.0], vec![offset + 3.0]],
        triplets: vec![
            (0, 0, offset + 1.0),
            (1, 0, offset + 2.0),
            (2, 0, offset + 3.0),
        ],
    };

    for df in [0, 1, 2] {
        assert_close(
            &build(&tm).col_sds(df).unwrap(),
            &[(2.0 / (3 - df) as f64).sqrt()],
            EPS,
        );
    }
}

fn column_sds_degrees_of_freedom<M>(build: &impl Fn(&TestMatrix) -> M)
where
    M: ColumnStats<f64> + MatrixShape,
{
    for nrows in [0, 1, 3] {
        let mut tm =
            matrix_from_dense((0..nrows).map(|i| vec![i as f64 + 1.0, 0.0, 5.0]).collect());
        tm.ncols = 3;
        let matrix = build(&tm);
        for df in [0, 1, 2, 3, usize::MAX] {
            let expected = if nrows <= df {
                vec![f64::NAN; 3]
            } else {
                let squared_deviations = if nrows == 3 { 2.0 } else { 0.0 };
                vec![(squared_deviations / (nrows - df) as f64).sqrt(), 0.0, 0.0]
            };
            let check = |actual: &[f64], expected: &[f64]| {
                assert_eq!(actual.len(), expected.len());
                if nrows <= df {
                    assert!(actual.iter().all(|value| value.is_nan()));
                } else {
                    assert_close(actual, expected, EPS);
                }
            };
            check(&matrix.col_sds(df).unwrap(), &expected);
            check(
                &<&M as ColumnStats<f64>>::col_sds(&&matrix, df).unwrap(),
                &expected,
            );
            for center in [
                Centering::None,
                Centering::Mean,
                Centering::Min,
                Centering::Median,
            ] {
                let spec = ColumnNormalization::new(center, Scaling::Sd { df });
                let (_, raw_scales) = matrix.normalization_stats(spec).unwrap();
                check(raw_scales.as_deref().unwrap(), &expected);
                let lazy = LazyMatrix::new(&matrix, spec).unwrap();
                let guarded: Vec<_> = expected
                    .iter()
                    .map(|&value| if value == 0.0 { 1.0 } else { value })
                    .collect();
                check(lazy.normalization().scales().unwrap(), &guarded);
                if center == Centering::Mean {
                    if nrows == 0 {
                        assert!(
                            lazy.normalization()
                                .centers()
                                .unwrap()
                                .iter()
                                .all(|value| value.is_nan())
                        );
                    } else {
                        assert_close(
                            lazy.normalization().centers().unwrap(),
                            &matrix.col_means().unwrap(),
                            EPS,
                        );
                    }
                }
            }
        }
    }
}

/// The wrapper obtains its dimensions from the backend matrix.
fn shape_is_inferred<M>(build: &impl Fn(&TestMatrix) -> M)
where
    M: MatrixShape,
{
    let tm = random_matrix(21, 7, 4, 0.3);
    let lazy = LazyMatrix::<_>::from_column_parts(build(&tm), None, None);
    assert_eq!(lazy.nrows(), tm.nrows);
    assert_eq!(lazy.ncols(), tm.ncols);
    assert_eq!(lazy.normalization().ncols(), tm.ncols);

    let no_columns = random_matrix(22, 3, 0, 0.3);
    let lazy = LazyMatrix::<_>::from_column_parts(build(&no_columns), None, None);
    assert_eq!(lazy.nrows(), no_columns.nrows);
    assert_eq!(lazy.ncols(), 0);
    assert_eq!(lazy.normalization().ncols(), 0);
}

/// (1) + (3): all four center×scale combinations match the dense oracle, for
/// both `matvec` and `mat_transpose_vec`.
fn oracle_parity<M, V>(
    build: &impl Fn(&TestMatrix) -> M,
    to_v: &impl Fn(&[f64]) -> V,
    from_v: &impl Fn(&V) -> Vec<f64>,
) where
    M: MatVec<V> + MatTransposeVec<V>,
    V: Clone
        + ElemDivAssign<f64>
        + DotSlice<f64>
        + SubScalarAssign<f64>
        + SumEntries<f64>
        + ScaledSubSlice<f64>,
{
    let tm = random_matrix(1, 11, 7, 0.35);
    let centers = random_vec(2, tm.ncols);
    let scales: Vec<f64> = random_vec(3, tm.ncols)
        .iter()
        .map(|x| (x.abs() + 0.5).copysign(*x))
        .collect();
    let v = to_v(&random_vec(4, tm.ncols));
    let u = to_v(&random_vec(5, tm.nrows));

    for &use_c in &[false, true] {
        for &use_s in &[false, true] {
            let c = use_c.then(|| centers.clone());
            let s = use_s.then(|| scales.clone());
            let lazy = LazyMatrix::from_column_parts(build(&tm), c.clone(), s.clone());
            let xtilde = materialize(&tm.dense, c.as_deref(), s.as_deref());

            let got = from_v(&lazy.matvec(&v).unwrap());
            let want = dense_matvec(&xtilde, &from_v(&v));
            assert_close(&got, &want, EPS);

            let got_t = from_v(&lazy.mat_transpose_vec(&u).unwrap());
            let want_t = dense_tmatvec(&xtilde, &from_v(&u));
            assert_close(&got_t, &want_t, EPS);
        }
    }
}

/// (2): the adjoint identity ⟨X̃v, u⟩ == ⟨v, X̃ᵀu⟩, independent of the oracle.
fn adjoint_identity<M, V>(
    build: &impl Fn(&TestMatrix) -> M,
    to_v: &impl Fn(&[f64]) -> V,
    from_v: &impl Fn(&V) -> Vec<f64>,
) where
    M: MatVec<V> + MatTransposeVec<V>,
    V: Clone
        + ElemDivAssign<f64>
        + DotSlice<f64>
        + SubScalarAssign<f64>
        + SumEntries<f64>
        + ScaledSubSlice<f64>,
{
    let tm = random_matrix(6, 9, 5, 0.5);
    let centers = random_vec(7, tm.ncols);
    let scales: Vec<f64> = random_vec(8, tm.ncols)
        .iter()
        .map(|x| (x.abs() + 0.3).copysign(*x))
        .collect();
    let lazy = LazyMatrix::from_column_parts(build(&tm), Some(centers), Some(scales));
    let v = to_v(&random_vec(9, tm.ncols));
    let u = to_v(&random_vec(10, tm.nrows));

    let xv = from_v(&lazy.matvec(&v).unwrap());
    let xtu = from_v(&lazy.mat_transpose_vec(&u).unwrap());
    let lhs = dot(&xv, &from_v(&u));
    let rhs = dot(&from_v(&v), &xtu);
    approx::assert_abs_diff_eq!(lhs, rhs, epsilon = 1e-9);
}

/// (3): `from_column_parts(_, None, None)` is a bit-exact backend pass-through.
fn explicit_normalization_passthrough<M, V>(
    build: &impl Fn(&TestMatrix) -> M,
    to_v: &impl Fn(&[f64]) -> V,
    from_v: &impl Fn(&V) -> Vec<f64>,
) where
    M: MatVec<V> + MatTransposeVec<V>,
    V: Clone
        + ElemDivAssign<f64>
        + DotSlice<f64>
        + SubScalarAssign<f64>
        + SumEntries<f64>
        + ScaledSubSlice<f64>,
{
    let tm = random_matrix(11, 8, 6, 0.4);
    let v = to_v(&random_vec(12, tm.ncols));
    let u = to_v(&random_vec(13, tm.nrows));

    let bare = build(&tm);
    let bare_y = from_v(&bare.matvec(&v).unwrap());
    let bare_t = from_v(&bare.mat_transpose_vec(&u).unwrap());

    let lazy = LazyMatrix::from_column_parts(build(&tm), None, None);
    assert_eq!(from_v(&lazy.matvec(&v).unwrap()), bare_y);
    assert_eq!(from_v(&lazy.mat_transpose_vec(&u).unwrap()), bare_t);
}

fn explicit_scales_reject_zero<M: MatrixShape>(build: &impl Fn(&TestMatrix) -> M) {
    let tm = random_matrix(23, 2, 3, 0.5);
    for zero in [0.0, -0.0] {
        for column in 0..tm.ncols {
            for scales_only in [false, true] {
                let mut scales = vec![2.0; tm.ncols];
                scales[column] = zero;
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if scales_only {
                        LazyMatrix::from_column_parts(build(&tm), None, Some(scales))
                    } else {
                        LazyMatrix::from_column_parts(
                            build(&tm),
                            Some(vec![0.0; tm.ncols]),
                            Some(scales),
                        )
                    }
                }));
                let panic = result.err().expect("explicit zero scales must panic");
                let message = panic
                    .downcast_ref::<String>()
                    .expect("panic must report the column");
                assert_eq!(
                    message,
                    &format!("scale at column {column} must be nonzero")
                );
            }
        }
    }
}

fn explicit_normalization_preserves_parameters<M: MatrixShape>(build: &impl Fn(&TestMatrix) -> M) {
    let centers = vec![
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -0.0,
        0.0,
        -2.0,
        2.0,
    ];
    let scales = vec![
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -2.0,
        2.0,
        f64::from_bits(1),
        -f64::from_bits(1),
    ];
    let tm = random_matrix(24, 2, scales.len(), 0.5);
    let bits = |values: &[f64]| {
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };

    let lazy =
        LazyMatrix::from_column_parts(build(&tm), Some(centers.clone()), Some(scales.clone()));
    assert_eq!(
        bits(lazy.normalization().centers().unwrap()),
        bits(&centers)
    );
    assert_eq!(bits(lazy.normalization().scales().unwrap()), bits(&scales));

    let centered = LazyMatrix::from_column_parts(build(&tm), Some(centers.clone()), None);
    assert_eq!(
        bits(centered.normalization().centers().unwrap()),
        bits(&centers)
    );
    assert!(centered.normalization().scales().is_none());

    let scaled = LazyMatrix::from_column_parts(build(&tm), None, Some(scales.clone()));
    assert_eq!(
        bits(scaled.normalization().scales().unwrap()),
        bits(&scales)
    );
    assert!(scaled.normalization().centers().is_none());

    let center_ptr = lazy.normalization().centers().unwrap().as_ptr();
    let scale_ptr = lazy.normalization().scales().unwrap().as_ptr();
    let (data, params) = lazy.into_parts();
    assert_eq!(params.centers().unwrap().as_ptr(), center_ptr);
    assert_eq!(params.scales().unwrap().as_ptr(), scale_ptr);
    let restored = LazyMatrix::from_parts(data, params);
    assert_eq!(
        bits(restored.normalization().centers().unwrap()),
        bits(&centers)
    );
    assert_eq!(
        bits(restored.normalization().scales().unwrap()),
        bits(&scales)
    );
}

/// `new()` with every strategy: read back the computed centers/scales and
/// confirm the operator equals the oracle built from those same vectors.
fn new_matches_oracle<M, V>(
    build: &impl Fn(&TestMatrix) -> M,
    to_v: &impl Fn(&[f64]) -> V,
    from_v: &impl Fn(&V) -> Vec<f64>,
) where
    M: MatVec<V> + MatTransposeVec<V> + ColumnStats<f64>,
    V: Clone
        + ElemDivAssign<f64>
        + DotSlice<f64>
        + SubScalarAssign<f64>
        + SumEntries<f64>
        + ScaledSubSlice<f64>,
{
    let tm = random_matrix(14, 13, 6, 0.45);
    let v = to_v(&random_vec(15, tm.ncols));
    let u = to_v(&random_vec(16, tm.nrows));

    let centerings = [
        Centering::None,
        Centering::Mean,
        Centering::Min,
        Centering::Median,
    ];
    let scalings = [
        Scaling::None,
        Scaling::Sd { df: 0 },
        Scaling::Sd { df: 1 },
        Scaling::L1,
        Scaling::L2,
        Scaling::MaxAbs,
        Scaling::Range,
        Scaling::QuantileRange {
            range: QuantileRange::default(),
            unit_variance: false,
        },
        Scaling::QuantileRange {
            range: QuantileRange::new(0.1, 0.9),
            unit_variance: false,
        },
        Scaling::QuantileRange {
            range: QuantileRange::default(),
            unit_variance: true,
        },
        Scaling::QuantileRange {
            range: QuantileRange::new(0.1, 0.9),
            unit_variance: true,
        },
    ];
    for center in centerings {
        for scale in scalings {
            let spec = ColumnNormalization::new(center, scale);
            let lazy: LazyMatrix<_> = LazyMatrix::new(build(&tm), spec).unwrap();
            let xtilde = materialize(
                &tm.dense,
                lazy.normalization().centers(),
                lazy.normalization().scales(),
            );

            let got = from_v(&lazy.matvec(&v).unwrap());
            assert_close(&got, &dense_matvec(&xtilde, &from_v(&v)), EPS);
            let got_t = from_v(&lazy.mat_transpose_vec(&u).unwrap());
            assert_close(&got_t, &dense_tmatvec(&xtilde, &from_v(&u)), EPS);
            approx::assert_abs_diff_eq!(
                dot(&got, &from_v(&u)),
                dot(&from_v(&v), &got_t),
                epsilon = 1e-9
            );

            if center == Centering::Median || matches!(scale, Scaling::QuantileRange { .. }) {
                let prediction = random_matrix(141, 7, tm.ncols, 0.6);
                let reused =
                    LazyMatrix::from_parts(build(&prediction), lazy.normalization().clone());
                let dense = materialize(
                    &prediction.dense,
                    lazy.normalization().centers(),
                    lazy.normalization().scales(),
                );
                assert_close(
                    &from_v(&reused.matvec(&v).unwrap()),
                    &dense_matvec(&dense, &from_v(&v)),
                    EPS,
                );
            }
        }
    }
}

fn sorted_quantile(values: &[f64], q: f64) -> f64 {
    if values.is_empty() || values.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let rank = q * (sorted.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    if lo == hi || sorted[lo] == sorted[hi] {
        sorted[lo]
    } else {
        sorted[lo] * (1.0 - (rank - lo as f64)) + sorted[hi] * (rank - lo as f64)
    }
}

fn normal_range_reference(range: QuantileRange) -> f64 {
    match (range.lower(), range.upper()) {
        (0.25, 0.75) => 1.3489795003921634,
        (0.1, 0.9) => 2.5631031310892007,
        (0.125, 0.875) => 2.300698760752016,
        _ => panic!("add an independent standard-normal reference for this range"),
    }
}

fn assert_quantile_values(actual: &[f64], expected: &[f64], epsilon: f64) {
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(expected) {
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else if expected.is_infinite() {
            assert_eq!(actual, expected);
        } else {
            approx::assert_abs_diff_eq!(actual, expected, epsilon = epsilon);
        }
    }
}

/// Exercise the automatic path above the scan threshold with uneven ranges.
#[cfg(feature = "parallel")]
pub fn check_large_column_fit<M: ColumnStats<f64> + MatrixShape + Sync>(matrix: &M) {
    use lazymatrix::{ColumnNormalizationOverrides, Execution};

    let serial = matrix.with_execution(Execution::serial());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    pool.install(|| {
        for recipe in [
            ColumnNormalization::standardize(),
            ColumnNormalization::robust(),
            ColumnNormalization::new(Centering::Median, Scaling::L2),
        ] {
            let expected = recipe.fit(&serial).unwrap();
            let fitted = recipe.fit(matrix).unwrap();
            assert_parameter_bits(fitted.centers(), expected.centers());
            assert_parameter_bits(fitted.scales(), expected.scales());
        }
        let range = QuantileRange::new(0.125, 0.875);
        for (fitted, expected) in [
            (matrix.col_means().unwrap(), serial.col_means().unwrap()),
            (matrix.col_medians().unwrap(), serial.col_medians().unwrap()),
            (
                matrix.col_quantile_ranges(range).unwrap(),
                serial.col_quantile_ranges(range).unwrap(),
            ),
        ] {
            assert_parameter_bits(Some(&fitted), Some(&expected));
        }

        let centers: Vec<_> = (0..matrix.ncols()).map(|j| (j % 7) as f64 / 8.0).collect();
        let overrides = ColumnNormalizationOverrides {
            centers: Some(&centers),
            scales: None,
        };
        for scale in [Scaling::L1, Scaling::L2, Scaling::MaxAbs] {
            let recipe = ColumnNormalization::new(Centering::Median, scale);
            let expected = recipe.fit_with_overrides(&serial, overrides).unwrap();
            let fitted = recipe.fit_with_overrides(matrix, overrides).unwrap();
            assert_parameter_bits(fitted.centers(), expected.centers());
            assert_parameter_bits(fitted.scales(), expected.scales());
        }
    });
}

#[cfg(feature = "parallel")]
pub fn check_large_row_fit<M: lazymatrix::RowStats<f64> + Sync>(matrix: &M) {
    use lazymatrix::{Execution, RowNormalization};

    let serial = matrix.with_execution(Execution::serial());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    pool.install(|| {
        for recipe in [
            RowNormalization::standardize(),
            RowNormalization::robust(),
            RowNormalization::new(Centering::Median, Scaling::L2),
        ] {
            let expected = recipe.fit(&serial).unwrap();
            let got = recipe.fit(matrix).unwrap();
            assert_parameter_bits(got.centers(), expected.centers());
            assert_parameter_bits(got.scales(), expected.scales());
        }
    });
}

#[cfg(feature = "parallel")]
pub fn check_parallel_column_fit<M: ColumnStats<f64> + MatrixShape + Sync>(matrix: &M) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    pool.install(|| {
        for center in [
            Centering::None,
            Centering::Mean,
            Centering::Min,
            Centering::Median,
        ] {
            for scale in [
                Scaling::None,
                Scaling::Sd { df: 1 },
                Scaling::MaxAbs,
                Scaling::L1,
                Scaling::L2,
                Scaling::Range,
                Scaling::QuantileRange {
                    range: QuantileRange::default(),
                    unit_variance: true,
                },
            ] {
                let recipe = ColumnNormalization::new(center, scale);
                let configured = matrix.with_execution(lazymatrix::Execution::serial());
                let serial = recipe.fit(&configured).unwrap();
                for parallel in [
                    recipe.fit(matrix).unwrap(),
                    recipe
                        .fit(&matrix.with_execution(lazymatrix::Execution::default()))
                        .unwrap(),
                ] {
                    assert_eq!(parallel.ncols(), serial.ncols());
                    for (actual, expected) in [
                        (parallel.centers(), serial.centers()),
                        (parallel.scales(), serial.scales()),
                    ] {
                        assert_eq!(actual.is_some(), expected.is_some());
                        if let Some((actual, expected)) = actual.zip(expected) {
                            assert_quantile_values(actual, expected, 1e-12);
                        }
                    }
                }
            }
        }
    });
}

fn quantile_statistics<M>(build: &impl Fn(&TestMatrix) -> M)
where
    M: ColumnStats<f64> + MatrixShape,
{
    for (nrows, ncols, density) in [
        (0, 3, 0.0),
        (5, 0, 0.0),
        (1, 4, 0.5),
        (2, 4, 0.7),
        (5, 4, 0.3),
        (8, 4, 1.0),
        (13, 3, 0.0),
    ] {
        let tm = random_matrix(370, nrows, ncols, density);
        let matrix = build(&tm);
        let medians: Vec<_> = (0..ncols)
            .map(|j| sorted_quantile(&(0..nrows).map(|i| tm.dense[i][j]).collect::<Vec<_>>(), 0.5))
            .collect();
        assert_quantile_values(&matrix.col_medians().unwrap(), &medians, EPS);
        for range in [
            QuantileRange::default(),
            QuantileRange::new(0.0, 1.0),
            QuantileRange::new(0.0, 0.1),
            QuantileRange::new(0.1, 0.9),
        ] {
            let ranges: Vec<_> = (0..ncols)
                .map(|j| {
                    let values: Vec<_> = (0..nrows).map(|i| tm.dense[i][j]).collect();
                    sorted_quantile(&values, range.upper())
                        - sorted_quantile(&values, range.lower())
                })
                .collect();
            assert_quantile_values(&matrix.col_quantile_ranges(range).unwrap(), &ranges, EPS);
            for unit_variance in [false, true] {
                if unit_variance && (range.lower() == 0.0 || range.upper() == 1.0) {
                    continue;
                }
                let divisor = if unit_variance {
                    normal_range_reference(range)
                } else {
                    1.0
                };
                let spec = ColumnNormalization::new(
                    Centering::Median,
                    Scaling::QuantileRange {
                        range,
                        unit_variance,
                    },
                );
                let (_, raw_scales) = matrix.normalization_stats(spec).unwrap();
                let expected: Vec<_> = ranges.iter().map(|&x| x / divisor).collect();
                assert_quantile_values(&raw_scales.unwrap(), &expected, EPS);
                let normalized = LazyMatrix::new(&matrix, spec).unwrap();
                assert_quantile_values(
                    normalized.normalization().centers().unwrap(),
                    &medians,
                    EPS,
                );
                let guarded: Vec<_> = expected
                    .iter()
                    .map(|&x| if x == 0.0 { 1.0 } else { x })
                    .collect();
                assert_quantile_values(normalized.normalization().scales().unwrap(), &guarded, EPS);
            }
        }
    }

    let tm = matrix_from_dense(vec![
        vec![1.0, -2.0, 2.0],
        vec![-2.0, 1.0, 3.0],
        vec![4.0, 1.0, -2.0],
    ]);
    let matrix = build(&tm);
    let params = ColumnNormalization::robust().fit(&matrix).unwrap();
    let normalized = LazyMatrix::from_parts(&matrix, params);
    assert_close(
        normalized.normalization().centers().unwrap(),
        &[1.0, 1.0, 2.0],
        EPS,
    );
    assert_close(
        normalized.normalization().scales().unwrap(),
        &[3.0, 1.5, 2.5],
        EPS,
    );
    let dense = materialize(
        &tm.dense,
        normalized.normalization().centers(),
        normalized.normalization().scales(),
    );
    for (actual, expected) in dense.iter().zip([
        vec![0.0, -2.0, 0.0],
        vec![-1.0, 0.0, 0.4],
        vec![1.0, 0.0, -1.6],
    ]) {
        assert_close(actual, &expected, EPS);
    }

    for (values, median, range) in [
        (
            vec![1e16, 1e16 + 2.0, 1e16 + 4.0, 1e16 + 6.0],
            1e16 + 4.0,
            3.0,
        ),
        (vec![-f64::MAX, f64::MAX], 0.0, f64::MAX),
        (vec![f64::NAN, 1.0], f64::NAN, f64::NAN),
        (vec![f64::INFINITY, f64::INFINITY], f64::INFINITY, f64::NAN),
        (
            vec![f64::NEG_INFINITY, 0.0, f64::INFINITY],
            0.0,
            f64::INFINITY,
        ),
        (vec![-f64::from_bits(1), 0.0, f64::from_bits(1)], 0.0, 0.0),
    ] {
        let tm = matrix_from_dense(values.into_iter().map(|x| vec![x]).collect());
        let matrix = build(&tm);
        assert_quantile_values(&matrix.col_medians().unwrap(), &[median], 0.0);
        assert_quantile_values(
            &matrix
                .col_quantile_ranges(QuantileRange::default())
                .unwrap(),
            &[range],
            0.0,
        );
    }
}

/// Compare individual statistics and the combined fitting hook with a dense backend.
pub fn check_column_stats_against<M, D>(matrix: &M, dense: &D)
where
    M: ColumnStats<f64> + MatrixShape,
    D: ColumnStats<f64> + MatrixShape,
{
    assert_eq!(matrix.nrows(), dense.nrows());
    assert_eq!(matrix.ncols(), dense.ncols());
    for (actual, expected) in [
        (matrix.col_means(), dense.col_means()),
        (matrix.col_mins(), dense.col_mins()),
        (matrix.col_ranges(), dense.col_ranges()),
        (matrix.col_maxabs(), dense.col_maxabs()),
        (matrix.col_l1(), dense.col_l1()),
        (matrix.col_l2(), dense.col_l2()),
        (matrix.col_medians(), dense.col_medians()),
    ] {
        assert_quantile_values(&actual.unwrap(), &expected.unwrap(), EPS);
    }
    for df in [0, 1, matrix.nrows(), usize::MAX] {
        assert_quantile_values(
            &matrix.col_sds(df).unwrap(),
            &dense.col_sds(df).unwrap(),
            EPS,
        );
    }
    for center in [0.0, 0.75, f64::NAN, f64::INFINITY] {
        let centers = vec![center; matrix.ncols()];
        for (actual, expected) in [
            (
                matrix.col_l1_centered(&centers),
                dense.col_l1_centered(&centers),
            ),
            (
                matrix.col_l2_centered(&centers),
                dense.col_l2_centered(&centers),
            ),
            (
                matrix.col_maxabs_centered(&centers),
                dense.col_maxabs_centered(&centers),
            ),
        ] {
            assert_quantile_values(&actual.unwrap(), &expected.unwrap(), EPS);
        }
    }
    for center in [
        Centering::None,
        Centering::Mean,
        Centering::Min,
        Centering::Median,
    ] {
        for scale in [
            Scaling::None,
            Scaling::Sd { df: 0 },
            Scaling::Sd { df: 1 },
            Scaling::L1,
            Scaling::L2,
            Scaling::MaxAbs,
            Scaling::Range,
            Scaling::QuantileRange {
                range: QuantileRange::default(),
                unit_variance: false,
            },
            Scaling::QuantileRange {
                range: QuantileRange::new(0.0, 1.0),
                unit_variance: false,
            },
            Scaling::QuantileRange {
                range: QuantileRange::default(),
                unit_variance: true,
            },
            Scaling::QuantileRange {
                range: QuantileRange::new(0.1, 0.9),
                unit_variance: true,
            },
        ] {
            let spec = ColumnNormalization::new(center, scale);
            let (centers, scales) = matrix.normalization_stats(spec).unwrap();
            let (expected_centers, expected_scales) = dense.normalization_stats(spec).unwrap();
            for (actual, expected) in [(centers, expected_centers), (scales, expected_scales)] {
                assert_eq!(actual.is_some(), expected.is_some());
                if let (Some(actual), Some(expected)) = (actual, expected) {
                    assert_quantile_values(&actual, &expected, EPS);
                }
            }
        }
    }
}

pub fn check_column_stats_f32<M: ColumnStats<f32>>(matrix: &M) {
    for (df, expected) in [(0, 1.0), (1, 2.0_f32.sqrt())] {
        approx::assert_abs_diff_eq!(matrix.col_sds(df).unwrap()[0], expected, epsilon = 1e-6);
        for center in [Centering::None, Centering::Mean, Centering::Median] {
            let (_, scales) = matrix
                .normalization_stats(ColumnNormalization::new(center, Scaling::Sd { df }))
                .unwrap();
            approx::assert_abs_diff_eq!(scales.unwrap()[0], expected, epsilon = 1e-6);
        }
    }
    for df in [2, 3, usize::MAX] {
        assert!(matrix.col_sds(df).unwrap()[0].is_nan());
    }
    assert_eq!(matrix.col_medians().unwrap(), [2.0]);
    assert_eq!(
        matrix
            .col_quantile_ranges(QuantileRange::default())
            .unwrap(),
        [1.0]
    );
    assert_eq!(
        matrix
            .col_quantile_ranges(QuantileRange::new(0.0, 1.0))
            .unwrap(),
        [2.0]
    );
    let stats = matrix
        .normalization_stats(ColumnNormalization::new(
            Centering::Median,
            Scaling::QuantileRange {
                range: QuantileRange::default(),
                unit_variance: false,
            },
        ))
        .unwrap();
    assert_eq!(stats, (Some(vec![2.0]), Some(vec![1.0])));
    let (_, scales) = matrix
        .normalization_stats(ColumnNormalization::new(
            Centering::Median,
            Scaling::QuantileRange {
                range: QuantileRange::default(),
                unit_variance: true,
            },
        ))
        .unwrap();
    approx::assert_relative_eq!(
        scales.unwrap()[0],
        (1.0 / normal_range_reference(QuantileRange::default())) as f32,
        epsilon = 1e-6
    );
}

/// (5): `ColumnStats` against hand-computed values on a fixed tiny matrix,
/// including the centered L1/L2/maxabs implicit-zero corrections.
///
/// ```text
/// X = | 1  0  5 |
///     | 3  0  5 |
///     | 0  0  5 |
/// ```
fn column_stats_fixed<M>(build: &impl Fn(&TestMatrix) -> M)
where
    M: ColumnStats<f64>,
{
    let tm = TestMatrix {
        nrows: 3,
        ncols: 3,
        dense: vec![
            vec![1.0, 0.0, 5.0],
            vec![3.0, 0.0, 5.0],
            vec![0.0, 0.0, 5.0],
        ],
        triplets: vec![
            (0, 0, 1.0),
            (1, 0, 3.0),
            (0, 2, 5.0),
            (1, 2, 5.0),
            (2, 2, 5.0),
        ],
    };
    let m = build(&tm);

    // Column 0 = [1,3,0]; column 1 = [0,0,0]; column 2 = [5,5,5].
    assert_close(&m.col_means().unwrap(), &[4.0 / 3.0, 0.0, 5.0], EPS);
    // population sd: col0 var = 10/3 − (4/3)² = 14/9; col1 = 0; col2 constant = 0
    assert_close(
        &m.col_sds(0).unwrap(),
        &[(14.0_f64 / 9.0).sqrt(), 0.0, 0.0],
        EPS,
    );
    assert_close(
        &m.col_sds(1).unwrap(),
        &[(7.0_f64 / 3.0).sqrt(), 0.0, 0.0],
        EPS,
    );
    assert_close(&m.col_mins().unwrap(), &[0.0, 0.0, 5.0], EPS);
    assert_close(&m.col_ranges().unwrap(), &[3.0, 0.0, 0.0], EPS);
    assert_close(&m.col_maxabs().unwrap(), &[3.0, 0.0, 5.0], EPS);
    assert_close(&m.col_l1().unwrap(), &[4.0, 0.0, 15.0], EPS);
    assert_close(
        &m.col_l2().unwrap(),
        &[10.0_f64.sqrt(), 0.0, (75.0_f64).sqrt()],
        EPS,
    );

    let centers = m.col_means().unwrap();
    assert_close(
        &m.col_l1_centered(&centers).unwrap(),
        &[10.0 / 3.0, 0.0, 0.0],
        EPS,
    );
    // centered l2² of col0 = n·var = 3·14/9 = 14/3; col1 = 0; col2 = 0
    assert_close(
        &m.col_l2_centered(&centers).unwrap(),
        &[(14.0_f64 / 3.0).sqrt(), 0.0, 0.0],
        EPS,
    );
    // centered maxabs col0: max(|1−4/3|, |3−4/3|, implicit |0−4/3|) = 5/3
    assert_close(
        &m.col_maxabs_centered(&centers).unwrap(),
        &[5.0 / 3.0, 0.0, 0.0],
        EPS,
    );

    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            m.col_l1_centered(&centers[..2]).unwrap()
        }))
        .is_err()
    );
}

/// Structural zeros affect extrema, while a fully stored positive column does
/// not acquire an artificial zero. Explicitly stored zeros count as values.
fn column_stats_respect_sparse_storage<M>(build: &impl Fn(&TestMatrix) -> M)
where
    M: ColumnStats<f64>,
{
    let matrix = build(&column_view_matrix());

    assert_close(&matrix.col_mins().unwrap(), &[-2.0, 0.0, 4.0, 0.0], EPS);
    assert_close(&matrix.col_ranges().unwrap(), &[3.0, 0.0, 3.0, 0.0], EPS);
    assert_close(&matrix.col_l1().unwrap(), &[3.0, 0.0, 22.0, 0.0], EPS);
    assert_close(
        &matrix.col_l1_centered(&[0.5, -1.0, 2.0, 3.0]).unwrap(),
        &[4.0, 4.0, 14.0, 12.0],
        EPS,
    );
}

/// Explicit fitting selects raw or centered statistics according to the
/// normalization specification and applies the exact-zero scale guard.
fn normalization_statistic_dispatch<M>(build: &impl Fn(&TestMatrix) -> M)
where
    M: ColumnStats<f64> + MatrixShape,
{
    use lazymatrix::ColumnNormalizationOverrides;

    let tm = TestMatrix {
        nrows: 3,
        ncols: 3,
        dense: vec![
            vec![1.0, 0.0, 5.0],
            vec![3.0, 0.0, 5.0],
            vec![0.0, 0.0, 5.0],
        ],
        triplets: vec![
            (0, 0, 1.0),
            (1, 0, 3.0),
            (0, 2, 5.0),
            (1, 2, 5.0),
            (2, 2, 5.0),
        ],
    };

    let matrix = build(&tm);
    let inactive = ColumnNormalization::default().fit(&matrix).unwrap();
    assert_eq!(inactive.ncols(), tm.ncols);
    assert!(inactive.centers().is_none());
    assert!(inactive.scales().is_none());

    let raw_l1 = ColumnNormalization::new(Centering::None, Scaling::L1)
        .fit(&matrix)
        .unwrap();
    assert_close(raw_l1.scales().unwrap(), &[4.0, 1.0, 15.0], EPS);

    let centered_l1 = ColumnNormalization::new(Centering::Mean, Scaling::L1)
        .fit(&matrix)
        .unwrap();
    assert_close(centered_l1.centers().unwrap(), &[4.0 / 3.0, 0.0, 5.0], EPS);
    assert_close(centered_l1.scales().unwrap(), &[10.0 / 3.0, 1.0, 1.0], EPS);

    let median_l1 = ColumnNormalization::new(Centering::Median, Scaling::L1)
        .fit(&matrix)
        .unwrap();
    assert_close(median_l1.centers().unwrap(), &[1.0, 0.0, 5.0], EPS);
    assert_close(median_l1.scales().unwrap(), &[3.0, 1.0, 1.0], EPS);

    let standardized = ColumnNormalization::standardize().fit(&matrix).unwrap();
    assert_close(standardized.centers().unwrap(), &[4.0 / 3.0, 0.0, 5.0], EPS);
    assert_close(
        standardized.scales().unwrap(),
        &[14.0_f64.sqrt() / 3.0, 1.0, 1.0],
        EPS,
    );

    let min_range = ColumnNormalization::min_max().fit(&matrix).unwrap();
    assert_close(min_range.centers().unwrap(), &[0.0, 0.0, 5.0], EPS);
    assert_close(min_range.scales().unwrap(), &[3.0, 1.0, 1.0], EPS);

    let supplied_centers = [2.0, -2.0, 5.0];
    let overrides = ColumnNormalizationOverrides {
        centers: Some(&supplied_centers),
        scales: None,
    };
    for (scale, expected) in [
        (Scaling::L1, [4.0, 6.0, 1.0]),
        (Scaling::L2, [6.0_f64.sqrt(), 12.0_f64.sqrt(), 1.0]),
        (Scaling::MaxAbs, [2.0, 2.0, 1.0]),
    ] {
        let fitted = ColumnNormalization::new(Centering::None, scale)
            .fit_with_overrides(&matrix, overrides)
            .unwrap();
        assert_eq!(fitted.centers(), Some(supplied_centers.as_slice()));
        assert_close(fitted.scales().unwrap(), &expected, EPS);
    }

    for recipe in [
        ColumnNormalization::standardize(),
        ColumnNormalization::min_max(),
        ColumnNormalization::robust(),
        ColumnNormalization::new(
            Centering::Median,
            Scaling::QuantileRange {
                range: QuantileRange::default(),
                unit_variance: true,
            },
        ),
    ] {
        let ordinary = recipe.fit(&matrix).unwrap();
        let overridden = recipe.fit_with_overrides(&matrix, overrides).unwrap();
        assert_eq!(overridden.centers(), Some(supplied_centers.as_slice()));
        assert_eq!(overridden.scales(), ordinary.scales());
    }

    let supplied_scales = [2.0, -3.0, 4.0];
    let overridden = ColumnNormalization::standardize()
        .fit_with_overrides(
            &matrix,
            ColumnNormalizationOverrides {
                centers: None,
                scales: Some(&supplied_scales),
            },
        )
        .unwrap();
    assert_eq!(overridden.centers(), standardized.centers());
    assert_eq!(overridden.scales(), Some(supplied_scales.as_slice()));
}

/// (6): a constant column (sd 0) is floored to scale 1 → finite output.
fn zero_scale_guard<M, V>(
    build: &impl Fn(&TestMatrix) -> M,
    to_v: &impl Fn(&[f64]) -> V,
    from_v: &impl Fn(&V) -> Vec<f64>,
) where
    M: MatVec<V> + MatTransposeVec<V> + ColumnStats<f64>,
    V: Clone
        + ElemDivAssign<f64>
        + DotSlice<f64>
        + SubScalarAssign<f64>
        + SumEntries<f64>
        + ScaledSubSlice<f64>,
{
    // Middle column is empty (all zero) → sd 0; last column constant → sd 0.
    let tm = TestMatrix {
        nrows: 3,
        ncols: 3,
        dense: vec![
            vec![1.0, 0.0, 4.0],
            vec![2.0, 0.0, 4.0],
            vec![3.0, 0.0, 4.0],
        ],
        triplets: vec![
            (0, 0, 1.0),
            (1, 0, 2.0),
            (2, 0, 3.0),
            (0, 2, 4.0),
            (1, 2, 4.0),
            (2, 2, 4.0),
        ],
    };
    for spec in [
        ColumnNormalization::standardize(),
        ColumnNormalization::new(Centering::Mean, Scaling::L1),
        ColumnNormalization::min_max(),
        ColumnNormalization::robust(),
    ] {
        let lazy = LazyMatrix::new(build(&tm), spec).unwrap();
        let scales = lazy.normalization().scales().unwrap();
        assert_eq!(scales[1], 1.0, "empty column scale must be floored to 1");
        assert_eq!(scales[2], 1.0, "constant column scale must be floored to 1");

        let v = to_v(&random_vec(20, tm.ncols));
        let y = from_v(&lazy.matvec(&v).unwrap());
        assert!(y.iter().all(|x| x.is_finite()), "output must be finite");
    }
}

fn intercept_products<M, V>(
    build: &impl Fn(&TestMatrix) -> M,
    to_v: &impl Fn(&[f64]) -> V,
    from_v: &impl Fn(&V) -> Vec<f64>,
) where
    M: MatVecInto<V> + MatTransposeVecInto<V> + ColumnStats<f64>,
    V: Clone
        + lazymatrix::VectorOwned<f64, Owned = V>
        + lazymatrix::VectorViewMut<f64>
        + ElemDivAssign<f64>
        + DotSlice<f64>
        + SubScalarAssign<f64>
        + SumEntries<f64>
        + ScaledSubSlice<f64>,
{
    use lazymatrix::WithIntercept;
    for (n, p, density) in [
        (9, 4, 0.3),
        (5, 3, 0.0),
        (0, 3, 0.0),
        (3, 0, 0.0),
        (0, 0, 0.0),
    ] {
        let tm = random_matrix(831, n, p, density);
        let matrix = build(&tm);
        for center in [
            Centering::None,
            Centering::Mean,
            Centering::Min,
            Centering::Median,
        ] {
            for scale in [
                Scaling::None,
                Scaling::Sd { df: 0 },
                Scaling::Sd { df: 1 },
                Scaling::L1,
                Scaling::L2,
                Scaling::Range,
                Scaling::QuantileRange {
                    range: QuantileRange::default(),
                    unit_variance: false,
                },
                Scaling::MaxAbs,
                Scaling::QuantileRange {
                    range: QuantileRange::default(),
                    unit_variance: true,
                },
                Scaling::QuantileRange {
                    range: QuantileRange::new(0.1, 0.9),
                    unit_variance: true,
                },
            ] {
                // Empty statistics can be nonfinite; finite explicit parameters
                // isolate the operator's empty-sum behavior in this fixture.
                let lazy = if n == 0 {
                    LazyMatrix::from_column_parts(&matrix, Some(vec![1.0; p]), Some(vec![-2.0; p]))
                } else {
                    LazyMatrix::new(&matrix, ColumnNormalization::new(center, scale)).unwrap()
                };
                let dense = with_intercept(&materialize(
                    &tm.dense,
                    lazy.normalization().centers(),
                    lazy.normalization().scales(),
                ));
                let augmented = WithIntercept::new(&lazy);
                let x = random_vec(832, p + 1);
                let y = random_vec(833, n);
                let forward = augmented.matvec(&to_v(&x)).unwrap();
                let transpose = augmented.mat_transpose_vec(&to_v(&y)).unwrap();
                let expected_forward = dense_matvec(&dense, &x);
                let expected_transpose: Vec<_> = (0..p + 1)
                    .map(|j| (0..n).map(|i| dense[i][j] * y[i]).sum())
                    .collect();
                assert_close(&from_v(&forward), &expected_forward, 1e-10);
                assert_close(&from_v(&transpose), &expected_transpose, 1e-10);
                let mut out = to_v(&vec![f64::NAN; n]);
                let mut trans = to_v(&vec![f64::NAN; p + 1]);
                augmented.matvec_into(&to_v(&x), &mut out).unwrap();
                augmented
                    .mat_transpose_vec_into(&to_v(&y), &mut trans)
                    .unwrap();
                assert_close(&from_v(&out), &expected_forward, 1e-10);
                assert_close(&from_v(&trans), &expected_transpose, 1e-10);
                let lhs: f64 = from_v(&out).iter().zip(&y).map(|(a, b)| a * b).sum();
                let rhs: f64 = x.iter().zip(from_v(&trans)).map(|(a, b)| a * b).sum();
                approx::assert_abs_diff_eq!(lhs, rhs, epsilon = 1e-10);
                let raw = WithIntercept::new(&matrix);
                assert_close(
                    &from_v(&raw.matvec(&to_v(&x)).unwrap()),
                    &dense_matvec(&with_intercept(&tm.dense), &x),
                    1e-10,
                );
            }
        }
    }
}

fn with_intercept(dense: &[Vec<f64>]) -> Vec<Vec<f64>> {
    dense
        .iter()
        .map(|row| std::iter::once(1.0).chain(row.iter().copied()).collect())
        .collect()
}

fn run_intercept_gram_suite<M>(build: &impl Fn(&TestMatrix) -> M)
where
    M: lazymatrix::WeightedGramInto<f64>
        + lazymatrix::WeightedGramKernel<f64>
        + lazymatrix::WeightedColumnSumsInto<f64>
        + lazymatrix::WeightedColumnSumsKernel<f64>
        + ColumnStats<f64>,
{
    use lazymatrix::{WeightedColumnSumsInto, WeightedGramInto, WithIntercept};
    for (n, p, density) in [
        (9, 4, 0.3),
        (5, 3, 0.0),
        (0, 3, 0.0),
        (3, 0, 0.0),
        (0, 0, 0.0),
    ] {
        let tm = random_matrix(835, n, p, density);
        let matrix = build(&tm);
        let weights: Vec<_> = (0..n).map(|i| (i % 5) as f64 - 2.0).collect();
        let mut out = GramOutput(vec![vec![f64::NAN; p + 1]; p + 1]);
        WithIntercept::new(&matrix)
            .weighted_gram_into(&weights, &mut out)
            .unwrap();
        assert_gram(&out, &with_intercept(&tm.dense), &weights);
        for center in [Centering::None, Centering::Mean, Centering::Min] {
            for scale in [
                Scaling::None,
                Scaling::Sd { df: 0 },
                Scaling::Sd { df: 1 },
                Scaling::L1,
                Scaling::L2,
                Scaling::Range,
                Scaling::MaxAbs,
            ] {
                let lazy =
                    LazyMatrix::new(&matrix, ColumnNormalization::new(center, scale)).unwrap();
                WithIntercept::new(&lazy)
                    .weighted_gram_into(&weights, &mut out)
                    .unwrap();
                assert_gram(
                    &out,
                    &with_intercept(&materialize(
                        &tm.dense,
                        lazy.normalization().centers(),
                        lazy.normalization().scales(),
                    )),
                    &weights,
                );
            }
        }
    }
    for values in [
        vec![1e16 + 2.0, 1e16 + 4.0, 1e16 + 6.0],
        vec![0.0, 2.0, -3.0],
        vec![1.0, 0.0, 1.0],
        vec![f64::INFINITY, 0.0, -1.0],
    ] {
        let tm = TestMatrix {
            nrows: 3,
            ncols: 1,
            dense: values.iter().map(|&x| vec![x]).collect(),
            triplets: values
                .iter()
                .enumerate()
                .filter(|(_, x)| **x != 0.0)
                .map(|(i, &x)| (i, 0, x))
                .collect(),
        };
        let matrix = build(&tm);
        for center in [0.0, 1.0, 1e16, f64::INFINITY, f64::NAN] {
            for scale in [1.0, -2.0, f64::INFINITY, f64::NAN] {
                let lazy =
                    LazyMatrix::from_column_parts(&matrix, Some(vec![center]), Some(vec![scale]));
                for weights in [
                    [0.1, 0.2, 0.3],
                    [0.0, -1.0, 2.0],
                    [1e20, 1.0, 1e20],
                    [f64::INFINITY, 1.0, 0.0],
                    [f64::NAN, 0.0, 1.0],
                ] {
                    let mut out = GramOutput(vec![vec![f64::NAN; 2]; 2]);
                    WithIntercept::new(&lazy)
                        .weighted_gram_into(&weights, &mut out)
                        .unwrap();
                    assert_gram(
                        &out,
                        &with_intercept(&materialize(
                            &tm.dense,
                            lazy.normalization().centers(),
                            lazy.normalization().scales(),
                        )),
                        &weights,
                    );
                    let mut sums = [f64::NAN];
                    lazy.weighted_column_sums_into(&weights, &mut sums).unwrap();
                    if out.0[0][1].is_nan() {
                        assert!(sums[0].is_nan());
                    } else {
                        assert_eq!(sums[0], out.0[0][1]);
                    }
                }
            }
        }
        if values[0] == 1e16 + 2.0 {
            let lazy = LazyMatrix::from_column_parts(&matrix, Some(vec![1e16]), None);
            let mut out = GramOutput(vec![vec![f64::NAN; 2]; 2]);
            WithIntercept::new(lazy)
                .weighted_gram_into(&[0.1, 0.2, 0.3], &mut out)
                .unwrap();
            approx::assert_abs_diff_eq!(out.0[0][1], 2.8, epsilon = 1e-14);
        }
        for (weights, centers, scales, size) in [
            (vec![1.0; 2], None, None, 1),
            (vec![1.0; 3], None, None, 2),
            (vec![1.0; 3], Some(vec![1.0; 2]), None, 1),
            (vec![1.0; 3], None, Some(vec![1.0; 2]), 1),
            (vec![1.0; 3], None, Some(vec![-0.0]), 1),
        ] {
            let mut sums = vec![99.0; size];
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    matrix
                        .weighted_column_sums_normalized_into(
                            &weights,
                            centers.as_deref(),
                            scales.as_deref(),
                            &mut sums,
                        )
                        .unwrap();
                }))
                .is_err()
            );
            assert!(sums.iter().all(|&x| x == 99.0));
        }
    }
}

/// Dense output preserving both dimensions even when either dimension is zero.
pub struct MaterializeOutput<F = f64> {
    pub rows: usize,
    pub columns: usize,
    pub values: Vec<F>,
}
impl<F> MatrixShape for MaterializeOutput<F> {
    fn nrows(&self) -> usize {
        self.rows
    }
    fn ncols(&self) -> usize {
        self.columns
    }
}
impl<F: lazymatrix::Scalar> lazymatrix::MatrixWrite<F> for MaterializeOutput<F> {
    fn set(&mut self, row: usize, column: usize, value: F) {
        self.values[row * self.columns + column] = value;
    }
}
impl<F: lazymatrix::Scalar> lazymatrix::MatrixOwned<F> for MaterializeOutput<F> {
    fn zeros(rows: usize, columns: usize) -> Self {
        Self {
            rows,
            columns,
            values: vec![F::zero(); rows * columns],
        }
    }
}

/// Row and explicit chain conversion share one oracle across storage backends.
pub fn run_normalized_materialization_suite<M: lazymatrix::MatrixTraversal<f64>>(
    build: impl Fn(&TestMatrix) -> M,
) {
    use lazymatrix::{
        ColumnNormalizationParams, FittedRowNormalization, MatrixOwned, NormalizationChainParams,
        RowNormalization, RowNormalizationParams,
    };
    for (rows, cols, density) in [(7, 4, 0.4), (3, 2, 0.0), (0, 3, 0.0), (3, 0, 0.0)] {
        let tm = random_matrix(4822, rows, cols, density);
        let source = build(&tm);
        for center in [false, true] {
            for scale in [false, true] {
                let rp = RowNormalizationParams::from_parts(
                    rows,
                    center.then(|| (0..rows).map(|i| i as f64 - 2.).collect()),
                    scale.then(|| {
                        (0..rows)
                            .map(|i| if i % 2 == 0 { -2. } else { 3. })
                            .collect()
                    }),
                );
                let cp = ColumnNormalizationParams::from_parts(
                    cols,
                    center.then(|| (0..cols).map(|j| j as f64 + 1.).collect()),
                    scale.then(|| vec![-4.; cols]),
                );
                let row_expected = materialize_rows(&tm.dense, rp.centers(), rp.scales());
                let row = rp.view().apply_frozen(&source);
                let eager = row.to_eager::<MaterializeOutput>().unwrap();
                assert_eq!((eager.nrows(), eager.ncols()), (rows, cols));
                assert_parameter_bits(eager.normalization().centers(), rp.centers());
                assert_parameter_bits(eager.normalization().scales(), rp.scales());
                assert_close(
                    &eager.data().values,
                    &row_expected.iter().flatten().copied().collect::<Vec<_>>(),
                    EPS,
                );
                let fitted = || {
                    FittedRowNormalization::from_parts(RowNormalization::standardize(), rp.view())
                };
                let rc = NormalizationChainParams::from_parts(fitted(), cp.view());
                let cr = NormalizationChainParams::from_parts(cp.view(), fitted());
                let cc = NormalizationChainParams::from_parts(cp.view(), cp.view());
                let rr = NormalizationChainParams::from_parts(fitted(), fitted());
                let repeated = NormalizationChainParams::from_parts(rc.view(), cr.view());
                let rc_expected = materialize(&row_expected, cp.centers(), cp.scales());
                macro_rules! check {
                    ($params:expr, $expected:expr) => {{
                        let params = $params;
                        let op = params.view().apply_frozen(&source);
                        let expected: Vec<_> = $expected.into_iter().flatten().collect();
                        let eager = op.to_eager::<MaterializeOutput>().unwrap();
                        assert_eq!((eager.nrows(), eager.ncols()), (rows, cols));
                        assert_close(&eager.data().values, &expected, EPS);
                        let mut out = MaterializeOutput::zeros(rows, cols);
                        out.values.fill(f64::NAN);
                        let copied = op.to_eager_into(&mut out).unwrap();
                        assert_close(&copied.data().values, &expected, EPS);
                    }};
                }
                check!(&rc, rc_expected.clone());
                check!(
                    &cr,
                    materialize_rows(
                        &materialize(&tm.dense, cp.centers(), cp.scales()),
                        rp.centers(),
                        rp.scales()
                    )
                );
                check!(
                    &cc,
                    materialize(
                        &materialize(&tm.dense, cp.centers(), cp.scales()),
                        cp.centers(),
                        cp.scales()
                    )
                );
                check!(
                    &rr,
                    materialize_rows(&row_expected, rp.centers(), rp.scales())
                );
                check!(
                    &repeated,
                    materialize_rows(
                        &materialize(&rc_expected, cp.centers(), cp.scales()),
                        rp.centers(),
                        rp.scales()
                    )
                );
                let mut out = MaterializeOutput::zeros(rows, cols);
                out.values.fill(f64::NAN);
                let copied = row.to_eager_into(&mut out).unwrap();
                assert_close(&copied.data().values, &eager.data().values, EPS);
            }
        }
        let rp = RowNormalizationParams::from_parts(
            rows,
            Some(
                (0..rows)
                    .map(|i| if i % 2 == 0 { f64::INFINITY } else { f64::NAN })
                    .collect(),
            ),
            Some(
                (0..rows)
                    .map(|i| if i % 2 == 0 { -2. } else { f64::INFINITY })
                    .collect(),
            ),
        );
        let eager = rp
            .view()
            .apply_frozen(&source)
            .to_eager::<MaterializeOutput>()
            .unwrap();
        let expected = materialize_rows(&tm.dense, rp.centers(), rp.scales());
        for (&actual, expected) in eager
            .data()
            .values
            .iter()
            .zip(expected.into_iter().flatten())
        {
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }
}

pub fn run_materialization_suite<M>(build: impl Fn(&TestMatrix) -> M)
where
    M: lazymatrix::MaterializeDense<f64> + ColumnStats<f64> + lazymatrix::MatrixTraversal<f64>,
{
    run_normalized_materialization_suite(&build);
    use lazymatrix::MatrixOwned;
    for (rows, cols, density) in [(7, 4, 0.4), (3, 2, 0.0), (0, 3, 0.0), (3, 0, 0.0)] {
        let tm = random_matrix(4821, rows, cols, density);
        let source = build(&tm);
        for center in [
            Centering::None,
            Centering::Mean,
            Centering::Min,
            Centering::Median,
        ] {
            for scale in [
                Scaling::None,
                Scaling::Sd { df: 0 },
                Scaling::Sd { df: 1 },
                Scaling::Range,
                Scaling::L1,
                Scaling::L2,
                Scaling::MaxAbs,
                Scaling::QuantileRange {
                    range: QuantileRange::default(),
                    unit_variance: false,
                },
                Scaling::QuantileRange {
                    range: QuantileRange::default(),
                    unit_variance: true,
                },
                Scaling::QuantileRange {
                    range: QuantileRange::new(0.1, 0.9),
                    unit_variance: true,
                },
            ] {
                let lazy =
                    LazyMatrix::new(&source, ColumnNormalization::new(center, scale)).unwrap();
                let expected: Vec<_> = materialize(
                    &tm.dense,
                    lazy.normalization().centers(),
                    lazy.normalization().scales(),
                )
                .into_iter()
                .flatten()
                .collect();
                let eager = lazy.to_eager::<MaterializeOutput>().unwrap();
                assert_eq!((eager.nrows(), eager.ncols()), (rows, cols));
                assert_close(&eager.data().values, &expected, EPS);
                assert_eq!(
                    eager.normalization().centers().map(|x| x.len()),
                    lazy.normalization().centers().map(|x| x.len())
                );
                assert_eq!(
                    eager.normalization().scales().map(|x| x.len()),
                    lazy.normalization().scales().map(|x| x.len())
                );
                let shared = lazy.normalization().view().apply(&source);
                let copied = shared.to_eager::<MaterializeOutput>().unwrap();
                assert_close(&copied.data().values, &expected, EPS);
                assert_parameter_bits(
                    copied.normalization().centers(),
                    lazy.normalization().centers(),
                );
                assert_parameter_bits(
                    copied.normalization().scales(),
                    lazy.normalization().scales(),
                );
                let mut out = MaterializeOutput::zeros(rows, cols);
                out.values.fill(f64::NAN);
                let borrowed = shared.to_eager_into(&mut out).unwrap();
                assert_close(&borrowed.data().values, &expected, EPS);
            }
        }
        let mut out = MaterializeOutput::zeros(rows, cols);
        out.values.fill(99.0);
        for (centers, scales) in [
            (Some(vec![0.0; cols + 1]), None),
            (None, Some(vec![1.0; cols + 1])),
        ] {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                source
                    .materialize_normalized_into(centers.as_deref(), scales.as_deref(), &mut out)
                    .unwrap();
            }));
            assert!(result.is_err());
            assert!(out.values.iter().all(|&value| value == 99.0));
        }
        if cols > 0 {
            for zero in [0.0, -0.0] {
                let scales = vec![zero; cols];
                assert!(
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        source
                            .materialize_normalized_into(None, Some(&scales), &mut out)
                            .unwrap();
                    }))
                    .is_err()
                );
                assert!(out.values.iter().all(|&value| value == 99.0));
            }
        }
        let mut wrong = MaterializeOutput::zeros(rows + 1, cols);
        wrong.values.fill(99.0);
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                source
                    .materialize_normalized_into(None, None, &mut wrong)
                    .unwrap();
            }))
            .is_err()
        );
        assert!(wrong.values.iter().all(|&value| value == 99.0));
    }
    let tm = random_matrix(184, 7, 4, 0.4);
    let source = build(&tm);
    let lazy = LazyMatrix::from_column_parts(
        &source,
        Some(vec![f64::NAN, f64::INFINITY, -1.0, 1.0]),
        Some(vec![-2.0, 3.0, f64::NAN, f64::INFINITY]),
    );
    let eager = lazy.to_eager::<MaterializeOutput>().unwrap();
    let expected: Vec<_> = materialize(
        &tm.dense,
        lazy.normalization().centers(),
        lazy.normalization().scales(),
    )
    .into_iter()
    .flatten()
    .collect();
    for (&value, expected) in eager.data().values.iter().zip(expected) {
        if expected.is_nan() {
            assert!(value.is_nan());
        } else {
            assert_eq!(value.to_bits(), expected.to_bits());
        }
    }
}

pub fn run_eager_product_suite<M, D, V>(
    build: impl Fn(&TestMatrix) -> M,
    to_v: impl Fn(&[f64]) -> V,
    from_v: impl Fn(&V) -> Vec<f64>,
) where
    M: lazymatrix::MaterializeDense<f64> + ColumnStats<f64> + lazymatrix::MatrixTraversal<f64>,
    D: lazymatrix::MatrixOwned<f64>
        + lazymatrix::MatrixRead<f64>
        + lazymatrix::DenseNormalize<f64>
        + RawColumns<f64>
        + MatVec<V>
        + MatTransposeVec<V>
        + MatVecInto<V>
        + MatTransposeVecInto<V>
        + lazymatrix::MatVecScaledInto<V, V, f64>
        + lazymatrix::MatTransposeVecScaledInto<V, V, f64>,
    V: lazymatrix::VectorOwned<f64, Owned = V> + lazymatrix::VectorViewMut<f64>,
{
    use lazymatrix::{MatTransposeVecScaledInto, MatVecScaledInto};
    let tm = random_matrix(125, 7, 4, 0.5);
    let lazy = LazyMatrix::new(
        build(&tm),
        ColumnNormalization::new(Centering::Mean, Scaling::Sd { df: 0 }),
    )
    .unwrap();
    let eager = lazy.to_eager::<D>().unwrap();
    let dense = materialize(
        &tm.dense,
        lazy.normalization().centers(),
        lazy.normalization().scales(),
    );
    check_transpose_products(&eager, &dense, &to_v, &from_v);
    let row = LazyMatrix::from_row_parts(lazy.data(), Some(vec![2.; 7]), Some(vec![-3.; 7]));
    let row_dense = materialize_rows(&tm.dense, Some(&[2.; 7]), Some(&[-3.; 7]));
    let row_eager = row.to_eager::<D>().unwrap();
    check_transpose_products(&row_eager, &row_dense, &to_v, &from_v);
    let (data, params) = row_eager.into_parts();
    assert_eq!(params.centers(), Some(&[2.; 7][..]));
    // Reuse normalized storage as raw input to another explicit row stage.
    let twice = LazyMatrix::from_parts(data, params.view()).into_eager();
    let twice_dense = materialize_rows(&row_dense, params.centers(), params.scales());
    check_transpose_products(&twice, &twice_dense, &to_v, &from_v);
    let chain = lazymatrix::NormalizationChainParams::from_parts(
        lazymatrix::FittedRowNormalization::from_parts(
            lazymatrix::RowNormalization::standardize(),
            params.view(),
        ),
        lazy.normalization().view(),
    );
    let chain_dense = materialize(
        &row_dense,
        lazy.normalization().centers(),
        lazy.normalization().scales(),
    );
    let chain_eager = chain
        .view()
        .apply_frozen(lazy.data())
        .to_eager::<D>()
        .unwrap();
    check_transpose_products(&chain_eager, &chain_dense, &to_v, &from_v);
    let mut raw = D::zeros(7, 4);
    lazy.data()
        .materialize_normalized_into(None, None, &mut raw)
        .unwrap();
    let in_place = chain.view().apply_frozen(&mut raw).into_eager();
    check_transpose_products(&in_place, &chain_dense, &to_v, &from_v);
    let coefficients = random_vec(129, 4);
    let rows = random_vec(130, 7);
    let x = to_v(&coefficients);
    let u = to_v(&rows);
    let forward = dense_matvec(&dense, &coefficients);
    let transpose = dense_tmatvec(&dense, &rows);
    assert_close(&from_v(&eager.matvec(&x).unwrap()), &forward, EPS);
    assert_close(
        &from_v(&eager.mat_transpose_vec(&u).unwrap()),
        &transpose,
        EPS,
    );
    approx::assert_abs_diff_eq!(
        dot(&forward, &rows),
        dot(&coefficients, &transpose),
        epsilon = EPS
    );
    let mut y = to_v(&[3.0; 7]);
    let mut t = to_v(&[3.0; 4]);
    eager.matvec_scaled_into(2.0, &x, -1.0, &mut y).unwrap();
    eager
        .mat_transpose_vec_scaled_into(2.0, &u, -1.0, &mut t)
        .unwrap();
    assert_close(
        &from_v(&y),
        &forward.iter().map(|v| 2.0 * v - 3.0).collect::<Vec<_>>(),
        EPS,
    );
    assert_close(
        &from_v(&t),
        &transpose.iter().map(|v| 2.0 * v - 3.0).collect::<Vec<_>>(),
        EPS,
    );
    let mut destination = D::zeros(7, 4);
    let borrowed = lazy.to_eager_into(&mut destination).unwrap();
    borrowed.matvec_into(&x, &mut y).unwrap();
    borrowed.mat_transpose_vec_into(&u, &mut t).unwrap();
    assert_close(&from_v(&y), &forward, EPS);
    assert_close(&from_v(&t), &transpose, EPS);
    let column = eager.column(0);
    assert_eq!((column.center(), column.scale()), (0.0, 1.0));
    approx::assert_abs_diff_eq!(column.dot(&u), transpose[0], epsilon = EPS);
    let augmented = lazymatrix::WithIntercept::new(&eager);
    let mut intercept_coefficients = vec![2.0];
    intercept_coefficients.extend(coefficients);
    assert_close(
        &from_v(&augmented.matvec(&to_v(&intercept_coefficients)).unwrap()),
        &forward.iter().map(|v| v + 2.0).collect::<Vec<_>>(),
        EPS,
    );
    let mut expected_transpose = vec![rows.iter().sum()];
    expected_transpose.extend(transpose);
    assert_close(
        &from_v(&augmented.mat_transpose_vec(&u).unwrap()),
        &expected_transpose,
        EPS,
    );
}

pub fn check_materialize_f32<M>(source: &M, raw: &[f32])
where
    M: lazymatrix::MaterializeDense<f32> + lazymatrix::MatrixTraversal<f32>,
{
    let centers = vec![1.0; source.ncols()];
    let scales = vec![-2.0; source.ncols()];
    let eager = LazyMatrix::from_column_parts(source, Some(centers), Some(scales))
        .to_eager::<MaterializeOutput<f32>>()
        .unwrap();
    let expected: Vec<_> = raw.iter().map(|&x| (x - 1.0) / -2.0).collect();
    assert_eq!(eager.data().values, expected);
    for active in [false, true] {
        let rows = lazymatrix::RowNormalizationParams::from_parts(
            source.nrows(),
            active.then(|| vec![1.; source.nrows()]),
            active.then(|| vec![-2.; source.nrows()]),
        );
        let expected: Vec<_> = raw
            .iter()
            .map(|&x| if active { (x - 1.) / -2. } else { x })
            .collect();
        let row = rows
            .view()
            .apply_frozen(source)
            .to_eager::<MaterializeOutput<f32>>()
            .unwrap();
        for (actual, expected) in row.data().values.iter().zip(&expected) {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
        let columns = lazymatrix::ColumnNormalizationParams::from_parts(
            source.ncols(),
            Some(vec![3.; source.ncols()]),
            Some(vec![-4.; source.ncols()]),
        );
        let chain = lazymatrix::NormalizationChainParams::from_parts(
            lazymatrix::FittedRowNormalization::from_parts(
                lazymatrix::RowNormalization::standardize(),
                rows.view(),
            ),
            columns,
        );
        let composed = chain
            .apply_frozen(source)
            .to_eager::<MaterializeOutput<f32>>()
            .unwrap();
        for (actual, &expected) in composed.data().values.iter().zip(&expected) {
            assert_eq!(actual.to_bits(), ((expected - 3.) / -4.).to_bits());
        }
    }
}

/// Dense rectangular output retaining both dimensions for empty shapes.
struct RectangleOutput {
    rows: usize,
    columns: usize,
    values: Vec<f64>,
}
impl RectangleOutput {
    fn new(rows: usize, columns: usize) -> Self {
        Self {
            rows,
            columns,
            values: vec![f64::NAN; rows * columns],
        }
    }
}
impl MatrixShape for RectangleOutput {
    fn nrows(&self) -> usize {
        self.rows
    }
    fn ncols(&self) -> usize {
        self.columns
    }
}
impl lazymatrix::MatrixWrite<f64> for RectangleOutput {
    fn set(&mut self, i: usize, j: usize, value: f64) {
        self.values[i * self.columns + j] = value;
    }
}

/// Compare indexed column products with a dense restriction of the fitted parent.
pub fn run_column_selection_suite<M, V>(
    build: impl Fn(&TestMatrix) -> M,
    to_v: impl Fn(&[f64]) -> V,
) where
    M: RawColumns<f64> + lazymatrix::MatrixErrorType,
    V: lazymatrix::VectorOwned<f64, Owned = V> + lazymatrix::VectorViewMut<f64>,
{
    use lazymatrix::{
        ColumnNormalizationParams, MatTransposeVecScaledInto, MatVecScaledInto,
        WeightedColumnWorkspace, WeightedGramInto, WeightedGramWorkspace, WithIntercept,
    };

    let mut gram_workspace = WeightedGramWorkspace::new();
    let mut column_workspace = WeightedColumnWorkspace::new();

    for (nrows, ncols) in [(7, 5), (0, 5), (7, 0), (0, 0), (35, 5)] {
        let tm = random_matrix(421, nrows, ncols, 0.4);
        let matrix = build(&tm);
        for centered in [false, true] {
            let centers = centered.then(|| (0..ncols).map(|j| (j + 1) as f64).collect());
            let scales = centered.then(|| (0..ncols).map(|j| -(j as f64 + 0.5)).collect());
            let params = ColumnNormalizationParams::from_parts(ncols, centers, scales);
            let parent = params.view().apply(&matrix);
            let dense = materialize(&tm.dense, params.centers(), params.scales());
            let indices: Vec<_> = (0..if nrows == 35 { 35 } else { 4 })
                .filter(|_| ncols > 0)
                .map(|j| [4, 0, 4, 2][j % 4])
                .collect();
            let indices = indices.as_slice();
            for selection in [indices, &[]] {
                let view = parent.select_columns(selection);
                assert!(std::ptr::eq(view.as_inner(), &parent));
                assert_eq!(view.column_indices().as_ptr(), selection.as_ptr());
                assert_eq!((view.nrows(), view.ncols()), (nrows, selection.len()));
                let expected: Vec<Vec<f64>> = dense
                    .iter()
                    .map(|row| selection.iter().map(|&j| row[j]).collect())
                    .collect();
                let p = selection.len();
                let weighted: Vec<_> = (0..nrows).map(|i| [-0.5, 0., 2.][i % 3]).collect();
                let mut gram = GramOutput(vec![vec![f64::NAN; p]; p]);
                view.weighted_gram_with_workspace(&weighted, &mut gram, &mut gram_workspace)
                    .unwrap();
                assert_gram(&gram, &expected, &weighted);
                let mut sums = vec![f64::NAN; p];
                let mut diagonal = vec![f64::NAN; p];
                view.weighted_column_sums_and_squared_norms_with_workspace(
                    &weighted,
                    &mut sums,
                    &mut diagonal,
                    &mut column_workspace,
                )
                .unwrap();
                for j in 0..p {
                    let sum: f64 = expected.iter().zip(&weighted).map(|(r, w)| r[j] * w).sum();
                    approx::assert_abs_diff_eq!(sums[j], sum, epsilon = EPS);
                    approx::assert_abs_diff_eq!(diagonal[j], gram.0[j][j], epsilon = EPS);
                }
                let augmented: Vec<Vec<f64>> = expected
                    .iter()
                    .map(|row| std::iter::once(1.).chain(row.iter().copied()).collect())
                    .collect();
                let mut gram = GramOutput(vec![vec![f64::NAN; p + 1]; p + 1]);
                let design = WithIntercept::new(view);
                design.weighted_gram_into(&weighted, &mut gram).unwrap();
                assert_gram(&gram, &augmented, &weighted);
                for j in 0..selection.len() {
                    let column = view.column(j);
                    for (i, row) in expected.iter().enumerate() {
                        assert_eq!(column.get(i), row[j]);
                    }
                }

                let x: Vec<_> = (0..selection.len()).map(|j| j as f64 - 1.5).collect();
                let y: Vec<_> = (0..nrows).map(|i| (i as f64 - 2.) / 3.).collect();
                let forward = dense_matvec(&expected, &x);
                let transpose: Vec<_> = (0..selection.len())
                    .map(|j| expected.iter().zip(&y).map(|(row, &v)| row[j] * v).sum())
                    .collect();
                let read = |v: V| (0..v.len()).map(|i| v.get(i)).collect::<Vec<_>>();
                assert_close(&read(view.matvec(&to_v(&x)).unwrap()), &forward, EPS);
                assert_close(
                    &read(view.mat_transpose_vec(&to_v(&y)).unwrap()),
                    &transpose,
                    EPS,
                );
                approx::assert_abs_diff_eq!(
                    forward.iter().zip(&y).map(|(a, b)| a * b).sum::<f64>(),
                    transpose.iter().zip(&x).map(|(a, b)| a * b).sum::<f64>(),
                    epsilon = 1e-10
                );

                let mut out = vec![f64::NAN; nrows];
                let mut transposed = vec![f64::NAN; selection.len()];
                view.matvec_into(&to_v(&x), &mut out).unwrap();
                view.mat_transpose_vec_into(&to_v(&y), &mut transposed)
                    .unwrap();
                assert_close(&out, &forward, EPS);
                assert_close(&transposed, &transpose, EPS);
                view.matvec_scaled_into(2., &x, -0.5, &mut out).unwrap();
                view.mat_transpose_vec_scaled_into(-1., &y, 3., &mut transposed)
                    .unwrap();
                assert_close(
                    &out,
                    &forward.iter().map(|v| 1.5 * v).collect::<Vec<_>>(),
                    EPS,
                );
                assert_close(
                    &transposed,
                    &transpose.iter().map(|v| 2. * v).collect::<Vec<_>>(),
                    EPS,
                );
            }
        }
    }
}

/// Check selection algebra independently of the backend's native vector type.
pub fn run_submatrix_suite<M, V>(build: impl Fn(&TestMatrix) -> M, to_v: impl Fn(&[f64]) -> V)
where
    M: ColumnStats<f64> + lazymatrix::SubmatrixKernel<f64>,
    V: lazymatrix::VectorOwned<f64, Owned = V> + lazymatrix::VectorViewMut<f64>,
{
    run_submatrix_weighted_suite(&build);
    for (n, p, density) in [
        (7, 5, 0.3),
        (7, 5, 1.0),
        (0, 5, 0.0),
        (7, 0, 0.0),
        (0, 0, 0.0),
    ] {
        let tm = random_matrix(411, n, p, density);
        let matrix = build(&tm);
        for centering in [Centering::None, Centering::Mean, Centering::Min] {
            for scaling in [
                Scaling::None,
                Scaling::Sd { df: 0 },
                Scaling::Sd { df: 1 },
                Scaling::L1,
                Scaling::L2,
                Scaling::MaxAbs,
                Scaling::Range,
            ] {
                let lazy =
                    LazyMatrix::new(&matrix, ColumnNormalization::new(centering, scaling)).unwrap();
                let shared = lazy.normalization().view().apply(&matrix);
                let dense = materialize(
                    &tm.dense,
                    lazy.normalization().centers(),
                    lazy.normalization().scales(),
                );
                for (rows, cols) in [
                    (0..n, 0..p),
                    (n.min(1)..n, p.min(1)..p),
                    (0..n.min(1), 0..p.min(1)),
                    (n..n, 0..p),
                    (0..n, p..p),
                    (n..n, p..p),
                ] {
                    check_column_submatrix(&lazy, rows.clone(), cols.clone(), &dense, &to_v);
                    check_column_submatrix(&shared, rows, cols, &dense, &to_v);
                }
            }
        }
    }
}

fn check_column_submatrix<M, S, V>(
    parent: &LazyMatrix<&M, lazymatrix::ColumnNormalizationParams<f64, S>>,
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
    dense: &[Vec<f64>],
    to_v: &impl Fn(&[f64]) -> V,
) where
    M: lazymatrix::SubmatrixKernel<f64>,
    S: AsRef<[f64]>,
    V: lazymatrix::VectorOwned<f64, Owned = V> + lazymatrix::VectorViewMut<f64>,
{
    use lazymatrix::{MatTransposeVecScaledInto, MatVecScaledInto};
    let view = parent.submatrix(rows.clone(), cols.clone());
    assert!(std::ptr::eq(view.as_inner(), parent));
    assert_eq!(view.row_range(), rows);
    assert_eq!(view.column_range(), cols);
    let selected_centers = parent.normalization().centers().map(|c| &c[cols.clone()]);
    let selected_scales = parent.normalization().scales().map(|s| &s[cols.clone()]);
    assert_eq!((view.nrows(), view.ncols()), (rows.len(), cols.len()));
    let mut output = RectangleOutput::new(rows.len(), cols.len());
    let eager = view.to_eager_into(&mut output).unwrap();
    assert_parameter_bits(eager.normalization().centers(), selected_centers);
    assert_parameter_bits(eager.normalization().scales(), selected_scales);
    let expected: Vec<_> = rows
        .clone()
        .flat_map(|i| cols.clone().map(move |j| dense[i][j]))
        .collect();
    assert_close(&output.values, &expected, EPS);
    let x: Vec<_> = (0..cols.len()).map(|j| j as f64 - 1.25).collect();
    let u: Vec<_> = (0..rows.len()).map(|i| i as f64 * 0.5 - 0.75).collect();
    let forward: Vec<_> = rows
        .clone()
        .map(|i| {
            cols.clone()
                .enumerate()
                .map(|(j, col)| dense[i][col] * x[j])
                .sum()
        })
        .collect();
    let transpose: Vec<_> = cols
        .clone()
        .map(|j| {
            rows.clone()
                .enumerate()
                .map(|(i, row)| dense[row][j] * u[i])
                .sum()
        })
        .collect();
    let ax = view.matvec(&x).unwrap();
    let atu = view.mat_transpose_vec(&u).unwrap();
    let transposed = Transpose::new(&view);
    assert_close(&transposed.matvec(&u).unwrap(), &transpose, EPS);
    assert_close(&transposed.mat_transpose_vec(&x).unwrap(), &forward, EPS);
    assert_close(&ax, &forward, EPS);
    assert_close(&atu, &transpose, EPS);
    let left: f64 = ax.iter().zip(&u).map(|(a, b)| a * b).sum();
    let right: f64 = atu.iter().zip(&x).map(|(a, b)| a * b).sum();
    approx::assert_abs_diff_eq!(left, right, epsilon = EPS);
    let native = view.matvec(&to_v(&x)).unwrap();
    assert_close(
        &(0..native.len()).map(|i| native.get(i)).collect::<Vec<_>>(),
        &forward,
        EPS,
    );
    let native_t = view.mat_transpose_vec(&to_v(&u)).unwrap();
    assert_close(
        &(0..native_t.len())
            .map(|i| native_t.get(i))
            .collect::<Vec<_>>(),
        &transpose,
        EPS,
    );
    for (alpha, beta) in [(1.0, 0.0), (-0.5, 2.0), (0.0, 0.0), (0.0, -2.0)] {
        let old = if beta == 0.0 { f64::NAN } else { 3.0 };
        let mut y = vec![old; rows.len()];
        let mut yt = vec![old; cols.len()];
        view.matvec_scaled_into(alpha, &x, beta, &mut y).unwrap();
        view.mat_transpose_vec_scaled_into(alpha, &u, beta, &mut yt)
            .unwrap();
        let expected = |values: &[f64]| {
            values
                .iter()
                .map(|&v| alpha * v + if beta == 0.0 { 0.0 } else { beta * old })
                .collect::<Vec<_>>()
        };
        assert_close(&y, &expected(&forward), EPS);
        assert_close(&yt, &expected(&transpose), EPS);
    }
    let mut y = vec![f64::NAN; rows.len()];
    let mut yt = vec![f64::NAN; cols.len()];
    view.matvec_into(&x, &mut y).unwrap();
    view.mat_transpose_vec_into(&u, &mut yt).unwrap();
    assert_close(&y, &forward, EPS);
    assert_close(&yt, &transpose, EPS);
    let nested = view.submatrix(0..view.nrows(), 0..view.ncols());
    assert_close(&nested.matvec(&x).unwrap(), &forward, EPS);
    let mut untouched = vec![42.0; rows.len()];
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            view.matvec_scaled_into(0.0, &vec![0.0; cols.len() + 1], 0.0, &mut untouched)
                .unwrap();
        }))
        .is_err()
    );
    assert!(untouched.iter().all(|&v| v == 42.0));
}

pub fn run_submatrix_weighted_suite<M: lazymatrix::SubmatrixKernel<f64>>(
    build: impl Fn(&TestMatrix) -> M,
) {
    for (n, p) in [(7, 5), (67, 69), (0, 4), (4, 0), (0, 0)] {
        let tm = random_matrix(412, n, p, 0.3);
        check_submatrix_weighted(&build(&tm), &tm.dense);
    }
    for values in [
        vec![
            vec![f64::NAN, f64::NAN, f64::INFINITY],
            vec![f64::NAN, 1e12 + 0.25, 1e12 + 0.5],
            vec![f64::NAN, 1e12 + 0.75, 1e12 + 1.0],
        ],
        vec![
            vec![0.0; 3],
            vec![0.0, f64::INFINITY, 0.0],
            vec![0.0, f64::NAN, 1.0],
        ],
    ] {
        let tm = TestMatrix {
            nrows: 3,
            ncols: 3,
            triplets: values
                .iter()
                .enumerate()
                .flat_map(|(i, row)| row.iter().enumerate().map(move |(j, &value)| (i, j, value)))
                .collect(),
            dense: values,
        };
        check_submatrix_weighted(&build(&tm), &tm.dense);
    }
}

/// Verify selected weighted operations, including nested selections and intercepts.
pub fn check_submatrix_weighted<M: lazymatrix::SubmatrixKernel<f64>>(matrix: &M, raw: &[Vec<f64>]) {
    use lazymatrix::{WeightedColumnSumsInto, WeightedGramInto, WithIntercept};
    let (n, p) = (matrix.nrows(), matrix.ncols());
    let centers: Vec<_> = (0..p)
        .map(|j| if n == 3 { 1e12 } else { j as f64 * 0.25 })
        .collect();
    let scales: Vec<_> = (0..p)
        .map(|j| if j % 2 == 0 { -2.0 } else { 3.0 })
        .collect();
    let mut normalizations = vec![
        (None, None),
        (Some(centers.clone()), None),
        (None, Some(scales.clone())),
        (Some(centers), Some(scales)),
    ];
    if n <= 7 {
        normalizations.push((Some(vec![f64::NAN; p]), Some(vec![f64::INFINITY; p])));
    }
    for (centers, scales) in normalizations {
        let lazy = LazyMatrix::from_column_parts(matrix, centers, scales);
        let normalized = materialize(
            raw,
            lazy.normalization().centers(),
            lazy.normalization().scales(),
        );
        for (rows, cols) in [
            (0..n, 0..p),
            (n.min(1)..n, p.min(1)..p),
            (n..n, 0..p),
            (0..n, p..p),
        ] {
            let outer = lazy.submatrix(0..n, 0..p);
            let view = outer.submatrix(rows.clone(), cols.clone());
            let mut weight_sets = vec![
                (0..rows.len())
                    .map(|i| (i % 5) as f64 - 2.0)
                    .collect::<Vec<_>>(),
            ];
            if !rows.is_empty() && n <= 7 {
                let mut weights = vec![1.0; rows.len()];
                weights[0] = f64::INFINITY;
                weight_sets.push(weights);
                weight_sets.push(vec![f64::NAN; rows.len()]);
            }
            let selected: Vec<_> = rows
                .clone()
                .map(|i| normalized[i][cols.clone()].to_vec())
                .collect();
            for weights in weight_sets {
                let mut out = GramOutput(vec![vec![f64::NAN; cols.len()]; cols.len()]);
                view.weighted_gram_into(weights.as_slice(), &mut out)
                    .unwrap();
                assert_gram(&out, &selected, &weights);
                let mut sums = vec![f64::NAN; cols.len()];
                view.weighted_column_sums_into(weights.as_slice(), &mut sums)
                    .unwrap();
                let expected: Vec<f64> = (0..cols.len())
                    .map(|j| {
                        selected
                            .iter()
                            .zip(&weights)
                            .map(|(row, &w)| row[j] * w)
                            .sum()
                    })
                    .collect();
                assert_vector_values(&sums, &expected);
                if n <= 7 {
                    let augmented = WithIntercept::new(&view);
                    let mut out = GramOutput(vec![vec![f64::NAN; cols.len() + 1]; cols.len() + 1]);
                    augmented
                        .weighted_gram_into(weights.as_slice(), &mut out)
                        .unwrap();
                    let values = selected
                        .iter()
                        .map(|row| std::iter::once(1.0).chain(row.iter().copied()).collect())
                        .collect::<Vec<_>>();
                    assert_gram(&out, &values, &weights);
                }
            }
        }
    }
}

fn assert_parameter_bits(actual: Option<&[f64]>, expected: Option<&[f64]>) {
    let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(actual.map(bits), expected.map(bits));
}

fn submatrix_columns_match_dense<M: RawColumns<f64>>(build: &impl Fn(&TestMatrix) -> M) {
    let tm = column_view_matrix();
    let lazy = LazyMatrix::from_column_parts(
        build(&tm),
        Some(vec![0.5, 1.0, 2.0, 3.0]),
        Some(vec![-2.0; 4]),
    );
    let dense = materialize(
        &tm.dense,
        lazy.normalization().centers(),
        lazy.normalization().scales(),
    );
    let shared = lazy.normalization().view().apply(lazy.data());
    for (rows, cols) in [(1..4, 0..4), (0..4, 1..3), (4..4, 0..4)] {
        let view = shared.submatrix(rows.clone(), cols.clone());
        for j in 0..view.ncols() {
            let column = view.column(j);
            let expected: Vec<_> = rows.clone().map(|i| dense[i][cols.start + j]).collect();
            let weights: Vec<_> = (0..rows.len()).map(|i| i as f64 - 1.0).collect();
            let x = vec![2.0; rows.len()];
            approx::assert_abs_diff_eq!(column.sum(), expected.iter().sum::<f64>(), epsilon = EPS);
            approx::assert_abs_diff_eq!(
                column.norm_squared(),
                expected.iter().map(|v| v * v).sum::<f64>(),
                epsilon = EPS
            );
            approx::assert_abs_diff_eq!(
                column.dot(&x),
                expected.iter().sum::<f64>() * 2.0,
                epsilon = EPS
            );
            approx::assert_abs_diff_eq!(
                column.dot_with_sum(&x, x.iter().sum()),
                expected.iter().sum::<f64>() * 2.0,
                epsilon = EPS
            );
            let weighted: f64 = expected
                .iter()
                .zip(&weights)
                .map(|(v, w)| v * w * 2.0)
                .sum();
            approx::assert_abs_diff_eq!(column.weighted_dot(&x, &weights), weighted, epsilon = EPS);
            approx::assert_abs_diff_eq!(
                column.weighted_dot_with_sum(&x, &weights, weights.iter().sum::<f64>() * 2.0),
                weighted,
                epsilon = EPS
            );
            approx::assert_abs_diff_eq!(
                column.weighted_norm_squared(&weights),
                expected
                    .iter()
                    .zip(&weights)
                    .map(|(v, w)| w * v * v)
                    .sum::<f64>(),
                epsilon = EPS
            );
            let mut out = vec![0.0; rows.len()];
            column.scaled_add_to(1.0, &mut out);
            assert_close(&out, &expected, EPS);
            let mut raw = vec![0.0; rows.len()];
            lazymatrix::RawColumn::for_each_stored(column.raw(), |i, v| {
                assert!(i < raw.len());
                raw[i] += v;
            });
            assert_close(
                &raw,
                &rows
                    .clone()
                    .map(|i| tm.dense[i][cols.start + j])
                    .collect::<Vec<_>>(),
                EPS,
            );
        }
    }
}

fn submatrix_sparse_columns_match_storage<M: SparseColumns<f64>>(
    build: &impl Fn(&TestMatrix) -> M,
) {
    let tm = column_view_matrix();
    let lazy = LazyMatrix::from_column_parts(build(&tm), Some(vec![1.0; 4]), Some(vec![-2.0; 4]));
    let view = lazy.submatrix(1..4, 0..4);
    for j in 0..4 {
        let original = lazy.sparse_column(j);
        let expected: Vec<_> = original
            .row_indices()
            .iter()
            .copied()
            .zip(original.values().iter().copied())
            .filter(|(i, _)| (1..4).contains(i))
            .map(|(i, v)| (i - 1, v))
            .collect();
        let column = view.sparse_column(j);
        assert_eq!(column.stored_entries().collect::<Vec<_>>(), expected);
        assert_eq!(
            column.stored_corrections().collect::<Vec<_>>(),
            expected
                .iter()
                .map(|&(i, v)| (i, v / -2.0))
                .collect::<Vec<_>>()
        );
        approx::assert_abs_diff_eq!(column.implicit_value(), 0.5);
    }
}

fn submatrix_sparse_rows_match_storage<M: SparseRows<f64>>(matrix: &M) {
    let n = matrix.nrows();
    let p = matrix.ncols();
    let lazy = LazyMatrix::from_column_parts(matrix, Some(vec![1.0; p]), Some(vec![-2.0; p]));
    let view = lazy.submatrix(n.min(1)..n, p.min(1)..p);
    for i in 0..view.nrows() {
        let row = view.row(i);
        let original = lazy.row(i + n.min(1));
        let expected: Vec<_> = original
            .column_indices()
            .iter()
            .copied()
            .zip(original.values().iter().copied())
            .filter(|(j, _)| (p.min(1)..p).contains(j))
            .map(|(j, v)| (j - p.min(1), v))
            .collect();
        assert_eq!(row.len(), view.ncols());
        assert_eq!(row.stored_entries().collect::<Vec<_>>(), expected);
        assert_eq!(
            row.stored_corrections().collect::<Vec<_>>(),
            expected
                .iter()
                .map(|&(j, v)| (j, v / -2.0))
                .collect::<Vec<_>>()
        );
        let columns = view.column_range();
        assert_eq!(
            row.centers(),
            lazy.normalization().centers().map(|c| &c[columns.clone()])
        );
        assert_eq!(
            row.scales(),
            lazy.normalization().scales().map(|s| &s[columns])
        );
        for j in 0..row.len() {
            approx::assert_abs_diff_eq!(row.implicit_value(j), 0.5);
        }
    }
}

/// Check raw and fitted indexed row selections against explicit subsets.
pub fn run_indexed_rows_suite<M, V>(build: impl Fn(&TestMatrix) -> M, to_v: impl Fn(&[f64]) -> V)
where
    M: ColumnStats<f64> + lazymatrix::IndexedRowSource<f64> + MatVec<V> + MatTransposeVec<V>,
    V: Clone
        + lazymatrix::VectorOwned<f64, Owned = V>
        + lazymatrix::VectorViewMut<f64>
        + VectorView<f64>
        + ElemDivAssign<f64>
        + DotSlice<f64>
        + SubScalarAssign<f64>
        + SumEntries<f64>
        + ScaledSubSlice<f64>,
{
    use lazymatrix::{IndexedRows, MatTransposeVecScaledInto, MatVecScaledInto};
    let matrix = build(&matrix_from_dense(vec![
        vec![1.0, 0.0],
        vec![100.0, 200.0],
        vec![0.0, 4.0],
    ]));
    let fitted = LazyMatrix::from_column_parts(matrix, Some(vec![1.0, 2.0]), Some(vec![2.0, -2.0]));
    let selection = fitted.select_rows(&[0, 2]);
    assert_eq!((selection.nrows(), selection.ncols()), (2, 2));
    assert_eq!(selection.data().row_indices(), &[0, 2]);
    assert!(std::ptr::eq(*selection.data().source(), fitted.data()));
    assert!(std::ptr::eq(
        selection.normalization().centers().unwrap(),
        fitted.normalization().centers().unwrap(),
    ));
    let v = vec![2.0, 3.0];
    let u = vec![4.0, 2.0];
    assert_eq!(selection.matvec(&v).unwrap(), [3.0, -4.0]);
    assert_eq!(selection.mat_transpose_vec(&u).unwrap(), [-1.0, 2.0]);
    let mut out = vec![f64::NAN; 2];
    selection.matvec_into(&v, &mut out).unwrap();
    assert_eq!(out, [3.0, -4.0]);
    selection
        .mat_transpose_vec_scaled_into(-2.0, &u, 0.5, &mut out)
        .unwrap();
    assert_eq!(out, [3.5, -6.0]);
    assert_eq!(selection.select_rows(&[1]).matvec(&v).unwrap(), [-4.0]);

    let fitted = LazyMatrix::from_column_parts(
        fitted.data(),
        Some(vec![f64::INFINITY, 0.0]),
        Some(vec![1.0, f64::NAN]),
    );
    let empty = fitted.select_rows(&[]);
    let u = Vec::new();
    assert_eq!(empty.mat_transpose_vec(&u).unwrap(), [0.0, 0.0]);
    out.fill(f64::NAN);
    empty.mat_transpose_vec_into(&u, &mut out).unwrap();
    assert_eq!(out, [0.0, 0.0]);
    out.fill(3.0);
    empty
        .mat_transpose_vec_scaled_into(2.0, &u, -1.0, &mut out)
        .unwrap();
    assert_eq!(out, [-3.0, -3.0]);
    out.fill(f64::NAN);
    empty
        .mat_transpose_vec_scaled_with_workspace(2.0, &u, 0.0, &mut out, &mut vec![f64::NAN; 2])
        .unwrap();
    assert_eq!(out, [0.0, 0.0]);

    let matrix = build(&matrix_from_dense(vec![
        vec![0.1, 0.0],
        vec![999.0, 1.0],
        vec![0.1, 0.0],
        vec![0.1, 0.0],
    ]));
    check_constant_column_stats(&IndexedRows::new(&matrix, &[0, 2, 3]), &[0.1, 0.0]);
    let read = |v: V| (0..v.len()).map(|i| v.get(i)).collect::<Vec<_>>();
    for (n, p, density) in [(7, 4, 0.3), (7, 4, 1.0), (0, 4, 0.0), (7, 0, 0.0)] {
        let tm = random_matrix(417, n, p, density);
        let matrix = build(&tm);
        for rows in [
            Vec::new(),
            (0..n).collect(),
            (1..n).step_by(2).collect(),
            (0..n.min(1)).collect(),
        ] {
            let selected = IndexedRows::new(&matrix, &rows);
            assert_eq!(selected.row_indices(), rows);
            assert!(std::ptr::eq(*selected.source(), &matrix));
            let mut explicit =
                matrix_from_dense(rows.iter().map(|&i| tm.dense[i].clone()).collect());
            explicit.ncols = p;
            let reference = build(&explicit);
            check_column_stats_against(&selected, &reference);
            let x: Vec<_> = (0..p).map(|j| j as f64 - 0.75).collect();
            let u: Vec<_> = (0..rows.len()).map(|i| i as f64 + 0.5).collect();
            let want = dense_matvec(&explicit.dense, &x);
            let want_t: Vec<f64> = (0..p)
                .map(|j| (0..rows.len()).map(|i| explicit.dense[i][j] * u[i]).sum())
                .collect();
            assert_close(&selected.matvec(&x).unwrap(), &want, EPS);
            assert_close(&read(selected.matvec(&to_v(&x)).unwrap()), &want, EPS);
            assert_close(
                &read(selected.mat_transpose_vec(&to_v(&u)).unwrap()),
                &want_t,
                EPS,
            );
            assert_close(&selected.mat_transpose_vec(&u).unwrap(), &want_t, EPS);
            let nested_indices: Vec<_> = (0..rows.len()).step_by(2).collect();
            let nested = IndexedRows::new(&selected, &nested_indices);
            assert_close(
                &nested.matvec(&x).unwrap(),
                &nested_indices.iter().map(|&i| want[i]).collect::<Vec<_>>(),
                EPS,
            );
            for (alpha, beta) in [(1.0, 0.0), (0.0, 0.0), (-0.5, 0.25)] {
                let initial = if beta == 0.0 { f64::NAN } else { 2.0 };
                let mut out = vec![initial; rows.len()];
                selected
                    .matvec_scaled_into(alpha, &x, beta, &mut out)
                    .unwrap();
                assert_close(
                    &out,
                    &want
                        .iter()
                        .map(|v| alpha * v + if beta == 0.0 { 0.0 } else { 2.0 * beta })
                        .collect::<Vec<_>>(),
                    EPS,
                );
                let mut out = vec![initial; p];
                selected
                    .mat_transpose_vec_scaled_into(alpha, &u, beta, &mut out)
                    .unwrap();
                assert_close(
                    &out,
                    &want_t
                        .iter()
                        .map(|v| alpha * v + if beta == 0.0 { 0.0 } else { 2.0 * beta })
                        .collect::<Vec<_>>(),
                    EPS,
                );
            }
            // Basis products reconstruct the raw subset using local output indices.
            for j in 0..p {
                let mut basis = vec![0.0; p];
                basis[j] = 1.0;
                assert_close(
                    &selected.matvec(&basis).unwrap(),
                    &explicit.dense.iter().map(|r| r[j]).collect::<Vec<_>>(),
                    EPS,
                );
            }
            for center in [
                Centering::None,
                Centering::Mean,
                Centering::Min,
                Centering::Median,
            ] {
                for scale in [
                    Scaling::None,
                    Scaling::Sd { df: 0 },
                    Scaling::Sd { df: 1 },
                    Scaling::L1,
                    Scaling::L2,
                    Scaling::MaxAbs,
                    Scaling::Range,
                    Scaling::QuantileRange {
                        range: QuantileRange::new(0.1, 0.9),
                        unit_variance: false,
                    },
                    Scaling::QuantileRange {
                        range: QuantileRange::default(),
                        unit_variance: true,
                    },
                    Scaling::QuantileRange {
                        range: QuantileRange::new(0.1, 0.9),
                        unit_variance: true,
                    },
                ] {
                    let spec = ColumnNormalization::new(center, scale);
                    let fitted = LazyMatrix::new(&selected, spec).unwrap();
                    let expected = LazyMatrix::new(&reference, spec).unwrap();
                    for (a, b) in [
                        (
                            fitted.normalization().centers(),
                            expected.normalization().centers(),
                        ),
                        (
                            fitted.normalization().scales(),
                            expected.normalization().scales(),
                        ),
                    ] {
                        if let (Some(a), Some(b)) = (a, b) {
                            assert_quantile_values(a, b, EPS);
                        } else {
                            assert_eq!(a.is_some(), b.is_some());
                        }
                    }
                    let want = read(expected.matvec(&to_v(&x)).unwrap());
                    let want_t = if rows.is_empty() {
                        // The empty dot product is zero even if a fitted parameter is undefined.
                        vec![0.0; p]
                    } else {
                        read(expected.mat_transpose_vec(&to_v(&u)).unwrap())
                    };
                    assert_quantile_values(&fitted.matvec(&x).unwrap(), &want, EPS);
                    assert_quantile_values(&fitted.mat_transpose_vec(&u).unwrap(), &want_t, EPS);
                    let mut out = vec![f64::NAN; rows.len()];
                    let mut out_t = vec![f64::NAN; p];
                    fitted.matvec_into(&x, &mut out).unwrap();
                    fitted.mat_transpose_vec_into(&u, &mut out_t).unwrap();
                    assert_quantile_values(&out, &want, EPS);
                    assert_quantile_values(&out_t, &want_t, EPS);
                    if want.iter().chain(&want_t).all(|v| v.is_finite()) {
                        approx::assert_abs_diff_eq!(
                            dot(&want, &u),
                            dot(&x, &want_t),
                            epsilon = 1e-9
                        );
                        fitted.matvec_scaled_into(-0.5, &x, 0.0, &mut out).unwrap();
                        assert_close(
                            &out,
                            &want.iter().map(|v| -0.5 * v).collect::<Vec<_>>(),
                            EPS,
                        );
                    }
                    let held_rows: Vec<_> = (0..n).filter(|i| !rows.contains(i)).collect();
                    let held = IndexedRows::new(&matrix, &held_rows);
                    let prediction = LazyMatrix::from_parts(held, fitted.normalization().clone());
                    let mut held_tm =
                        matrix_from_dense(held_rows.iter().map(|&i| tm.dense[i].clone()).collect());
                    held_tm.ncols = p;
                    let held_copy =
                        LazyMatrix::from_parts(build(&held_tm), expected.normalization().clone());
                    assert_quantile_values(
                        &prediction.matvec(&x).unwrap(),
                        &read(held_copy.matvec(&to_v(&x)).unwrap()),
                        EPS,
                    );
                }
            }
        }
    }
    // Unselected infinities, NaNs, and large offsets must not enter fitted statistics.
    let tm = matrix_from_dense(vec![
        vec![f64::NAN, f64::INFINITY],
        vec![1.0, 0.0],
        vec![1e200, -1e200],
        vec![3.0, 4.0],
        vec![f64::NEG_INFINITY, f64::NAN],
    ]);
    let matrix = build(&tm);
    let selected = IndexedRows::new(&matrix, &[1, 3]);
    let expected = build(&matrix_from_dense(vec![
        tm.dense[1].clone(),
        tm.dense[3].clone(),
    ]));
    check_column_stats_against(&selected, &expected);
    for bad in [vec![1, 1], vec![2, 0], vec![tm.nrows], vec![usize::MAX]] {
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| IndexedRows::<_, f64>::new(
                &matrix, &bad
            )))
            .is_err()
        );
    }
    let mut wrong = vec![42.0; 3];
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || selected.matvec_into(&vec![1.0; 2], &mut wrong)
        ))
        .is_err()
    );
    assert_eq!(wrong, vec![42.0; 3]);
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || selected.mat_transpose_vec_into(&vec![1.0; 3], &mut wrong)
        ))
        .is_err()
    );
    assert_eq!(wrong, vec![42.0; 3]);
}

#[cfg(feature = "parallel")]
pub fn check_parallel_eager_copy<M, D>(source: &M)
where
    M: lazymatrix::MaterializeDense<f64> + Sync,
    M::Error: std::fmt::Debug,
    D: lazymatrix::MatrixOwned<f64> + lazymatrix::MatrixRead<f64>,
{
    use lazymatrix::{ColumnNormalizationParams, Execution};

    let columns = source.ncols();
    let params = ColumnNormalizationParams::from_parts(
        columns,
        Some((0..columns).map(|j| (j % 7) as f64 / 4.).collect()),
        Some(
            (0..columns)
                .map(|j| if j % 3 == 0 { -2. } else { 0.5 })
                .collect(),
        ),
    );
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            let expected = params
                .view()
                .apply(source.with_execution(Execution::serial()))
                .to_eager::<D>()
                .unwrap();
            let mut output = D::zeros(source.nrows(), columns);
            output.set(source.nrows() - 1, columns - 1, f64::NAN);
            let actual = params
                .view()
                .apply(source)
                .to_eager_into(&mut output)
                .unwrap();
            for j in 0..columns {
                for i in 0..source.nrows() {
                    let a = actual.data().get(i, j);
                    let b = expected.data().get(i, j);
                    assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
                }
            }
        });
}

#[cfg(feature = "parallel")]
pub fn check_parallel_eager_in_place<M>(source: M)
where
    M: lazymatrix::DenseNormalize<f64> + lazymatrix::MatrixRead<f64> + Clone + Send,
{
    use lazymatrix::{ColumnNormalizationParams, Execution};

    let columns = source.ncols();
    let params = ColumnNormalizationParams::from_parts(
        columns,
        Some((0..columns).map(|j| (j % 7) as f64 / 4.).collect()),
        Some(
            (0..columns)
                .map(|j| if j % 3 == 0 { -2. } else { 0.5 })
                .collect(),
        ),
    );
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            let expected = params
                .view()
                .apply(source.clone().with_execution(Execution::serial()))
                .into_eager();
            let actual = params.view().apply(source).into_eager();
            for j in 0..columns {
                for i in 0..actual.nrows() {
                    let a = actual.data().get(i, j);
                    let b = expected.data().as_inner().get(i, j);
                    assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
                }
            }
        });
}
