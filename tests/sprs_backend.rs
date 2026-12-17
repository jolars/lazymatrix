#![cfg(feature = "sprs_all")]
//! Verification of sprs storage and borrowed views against the dense oracle.

#[path = "common/backend_aliases.rs"]
mod backend_aliases;
use backend_aliases::sprs;

#[path = "common/runner.rs"]
mod common;

use common::{TestMatrix, assert_close};
use lazymatrix::{
    Centering, ColumnNormalization, ColumnStats, LazyMatrix, MatTransposeVec, MatTransposeVecInto,
    MatVec, MatVecInto, Scaling, SparseColumns, SparseRows, SprsCsc, SprsCsr,
};
use sprs::{CsMat, CsMatI, TriMat};

fn build(tm: &TestMatrix) -> CsMat<f64> {
    let mut triplets = TriMat::new((tm.nrows, tm.ncols));
    for &(row, col, value) in &tm.triplets {
        triplets.add_triplet(row, col, value);
    }
    triplets.to_csc()
}

#[test]
fn row_scaled_csc_products() {
    common::run_row_scaled_suite::<_, f64, Vec<f64>>(build, 1e-10);
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_sparse_batches_match_serial() {
    let fixture = common::random_matrix(325, 2049, 513, 0.04);
    let mut triplets = sprs::TriMatI::<f64, u32>::new((fixture.nrows, fixture.ncols));
    for (row, column, value) in fixture.triplets {
        triplets.add_triplet(row, column, value);
    }
    let csc = triplets.to_csc::<u32>();
    let csr = triplets.to_csr::<u32>();
    let csc = SprsCsc::try_new(csc.slice_outer(1..512)).unwrap();
    let csr = SprsCsr::try_new(csr.slice_outer(1..2048)).unwrap();
    common::batched::check_parallel_batches(&csc, None, true);
    common::batched::check_parallel_batches(&csr, None, true);
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_scatter_matches_serial_for_sliced_storage() {
    let (n, p, offsets, indices, values) = common::parallel_scatter_data();
    let matrix = ::sprs::CsMatI::new_csc((n, p), offsets, indices, values);
    let csc = matrix.slice_outer(1..p - 1);
    common::check_parallel_scatter::<_, _, Vec<f64>>(&csc, &csc.transpose_view());
}

#[cfg(feature = "parallel")]
#[test]
fn scatter_preserves_serial_overflow_and_empty_output() {
    use lazymatrix::{Execution, MatVecScaledInto, MatrixShape};

    let (n, p, offsets, indices, mut values) = common::parallel_scatter_data();
    values.fill(0.0);
    let last = (p / 2..p).find(|&j| offsets[j + 1] > offsets[j]).unwrap();
    let large = f64::MAX * 0.75;
    values[offsets[0]] = large;
    values[offsets[last]] = large;
    values[offsets[last + 1]] = -large;
    let csc = ::sprs::CsMatI::new_csc((n + 1, p), offsets, indices, values);
    let serial = (&csc).with_execution(Execution::serial());
    let x = vec![1.0; p];
    rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap()
        .install(|| {
            let mut out = vec![f64::NAN; n + 1];
            csc.matvec_scaled_into(1.0, &x, 0.0, &mut out).unwrap();
            assert_eq!(out[0], f64::INFINITY);
            assert_eq!(out[n], 0.0);
            let mut expected = vec![-0.0; n + 1];
            serial
                .matvec_scaled_into(1.0, &x, 1.0, &mut expected)
                .unwrap();
            out.fill(-0.0);
            csc.matvec_scaled_into(1.0, &x, 1.0, &mut out).unwrap();
            assert_eq!(out, expected);
            assert!(out[n].is_sign_negative());
        });
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_weighted_columns_match_serial() {
    let sparse = build(&common::random_matrix(325, 4096, 75, 0.2));
    let sliced = SprsCsc::try_new(sparse.slice_outer(1..74)).unwrap();
    common::check_parallel_weighted_columns(&sliced);
    common::check_parallel_weighted_sums(&sliced);
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_column_fit() {
    let tm = common::random_matrix(321, 13, 11, 0.3);
    let csc = build(&tm);
    common::check_parallel_column_fit(&SprsCsc::try_new(csc.slice_outer(2..10)).unwrap());
    common::check_parallel_column_fit(&csc.to_csr());
    let large = build(&common::random_matrix(322, 4098, 66, 1.));
    common::check_large_column_fit(&SprsCsc::try_new(large.slice_outer(1..65)).unwrap());
    let rows = large.to_csr();
    common::check_large_row_fit(&SprsCsr::try_new(rows.slice_outer(1..4097)).unwrap());
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_csr_forward_matches_serial_for_sliced_rows() {
    let (n, p, offsets, indices, values) = common::parallel_csr_data();
    let matrix = CsMat::new((n, p), offsets, indices, values);
    let sliced = SprsCsr::try_new(matrix.slice_outer(1..n - 1)).unwrap();
    common::check_parallel_forward::<_, Vec<f64>>(&sliced);
    common::check_parallel_row_storage_stats(&sliced);
    let selected: Vec<_> = (0..n - 2).filter(|i| i % 4 != 1).collect();
    common::check_parallel_row_storage_stats(&lazymatrix::IndexedRows::new(&sliced, &selected));
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_csr_means_preserve_overflow_and_cancellation() {
    use lazymatrix::{ColumnStats, Execution, MatrixShape};

    let (n, p) = (4096, 65);
    let mut dense = TriMat::new((n, p));
    for i in 0..n {
        for j in 0..p {
            let entry = match j {
                0 => 0.125,
                1 => [-f64::MAX, f64::MAX][i % 2],
                2 => [1e16, -1e16, 1.0][i % 3],
                3 => f64::MAX,
                4 => [f64::INFINITY, f64::NEG_INFINITY][i % 2],
                _ => -2.0,
            };
            dense.add_triplet(i, j, entry);
        }
    }
    let csr = dense.to_csr::<usize>();
    let serial = (&csr).with_execution(Execution::serial());
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            let expected = serial.col_means().unwrap();
            let actual = csr.col_means().unwrap();
            for (&a, &b) in actual.iter().zip(&expected) {
                if b.is_nan() {
                    assert!(a.is_nan());
                } else {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
            assert_eq!(actual[0], 0.125);
            assert_eq!(actual[1], 0.0);
            assert_eq!(actual[3], f64::MAX);
            assert_eq!(&csr.col_ranges().unwrap()[5..], &[0.0; 60]);
        });
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_csc_transpose_matches_serial_on_sliced_sparse_storage() {
    use lazymatrix::{Execution, MatTransposeVecScaledInto, MatrixShape};

    let (n, p) = (8192, 128);
    let mut pointers = vec![0];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for j in 0..p + 2 {
        let count = if j % 3 == 0 { n } else { j % 7 };
        indices.extend(0..count);
        values.extend((0..count).map(|i| ((i + j) % 11) as f64 / 8.0));
        pointers.push(indices.len());
    }
    let source = CsMat::new_csc((n, p + 2), pointers, indices, values);
    let matrix = SprsCsc::try_new(source.slice_outer(1..p + 1)).unwrap();
    let input: Vec<_> = (0..n).map(|i| (i % 7) as f64 - 2.0).collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    pool.install(|| {
        for (centers, scales) in [
            (None, None),
            (Some(vec![0.25; p]), None),
            (Some(vec![0.25; p]), Some(vec![-2.0; p])),
        ] {
            let parallel = LazyMatrix::from_column_parts(&matrix, centers, scales);
            let serial = (&parallel).with_execution(Execution::serial());
            assert_eq!(
                parallel.mat_transpose_vec(&input).unwrap(),
                serial.mat_transpose_vec(&input).unwrap()
            );
            for (alpha, beta) in [(0.0, 0.0), (2.0, 0.0), (2.0, -0.5)] {
                let initial = if beta == 0.0 { f64::NAN } else { 2.0 };
                let mut result = vec![initial; p];
                let mut reference = result.clone();
                parallel
                    .mat_transpose_vec_scaled_into(alpha, &input, beta, &mut result)
                    .unwrap();
                serial
                    .mat_transpose_vec_scaled_into(alpha, &input, beta, &mut reference)
                    .unwrap();
                assert_eq!(result, reference);
            }
        }
    });
}

#[test]
fn column_pipeline_background_ranges_preserve_ieee_arithmetic() {
    use lazymatrix::{ColumnNormalizationParams, NormalizationChainParams};
    let cases = [
        // Fully stored columns must never evaluate their infinite background.
        (
            CsMat::new_csc((2, 1), vec![0, 2], vec![0, 1], vec![1e308; 2]),
            1e308,
            1e-308,
            vec![0., 1.],
        ),
        // A range containing a zero coefficient cannot hide infinity times zero.
        (
            CsMat::new_csc((2, 1), vec![0, 0], vec![], vec![]),
            -1e308,
            1e-308,
            vec![0., 1.],
        ),
        // Scaling before summation avoids overflow in the unscaled range sum.
        (
            CsMat::new_csc((2, 1), vec![0, 0], vec![], vec![]),
            -1e-308,
            1.,
            vec![1e308; 2],
        ),
        // Zero background still participates in IEEE multiplication.
        (
            CsMat::new_csc((2, 1), vec![0, 0], vec![], vec![]),
            0.,
            1.,
            vec![f64::INFINITY, 1.],
        ),
    ];
    for (source, center, scale, weights) in cases {
        for matrix in [source.clone(), source.to_csr()] {
            let first =
                ColumnNormalizationParams::from_parts(1, Some(vec![center]), Some(vec![scale]));
            let next = ColumnNormalizationParams::from_parts(1, None, Some(vec![-2.]));
            let params = NormalizationChainParams::from_parts(first, next);
            let expected: f64 = (0..2)
                .map(|i| {
                    (((matrix.get(i, 0).copied().unwrap_or(0.) - center) / scale) / -2.)
                        * weights[i]
                })
                .sum();
            let op = params.view().apply_frozen(&matrix);
            let rhs = lazymatrix::DenseBlock::new(&weights, weights.len(), 1);
            let batch: common::MaterializeOutput =
                lazymatrix::MatTransposeMat::mat_transpose_mat(&op, &rhs).unwrap();
            let actual = batch.values[0];
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                approx::assert_relative_eq!(actual, expected, epsilon = 1e-12);
            }
            let actual = op.mat_transpose_vec(&weights).unwrap()[0];
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                approx::assert_relative_eq!(actual, expected, epsilon = 1e-12);
            }
        }
    }
    let source = CsMat::new_csc(
        (2, 2),
        vec![0, 2, 4],
        vec![0, 1, 0, 1],
        vec![1e16 + 4., 1e16 + 6., 1e16 + 8., 1e16 + 10.],
    );
    for matrix in [source.clone(), source.to_csr()] {
        let params = NormalizationChainParams::from_parts(
            ColumnNormalizationParams::from_parts(2, Some(vec![1e16; 2]), None),
            ColumnNormalizationParams::from_parts(2, Some(vec![3.; 2]), None),
        );
        let op = params.view().apply_frozen(&matrix);
        assert_eq!(op.matvec(&vec![1.; 2]).unwrap(), vec![6., 10.]);
        assert_eq!(op.mat_transpose_vec(&vec![1.; 2]).unwrap(), vec![4., 12.]);
        let new = params.view().for_new_samples(&matrix).unwrap();
        assert_eq!(
            new.normalization().first().centers().unwrap().as_ptr(),
            params.first().centers().unwrap().as_ptr()
        );
    }
}

#[test]
fn f32_column_chains_accept_alternate_indices_and_parameter_views() {
    use lazymatrix::{ColumnNormalizationParams, NormalizationChainParams};
    let matrix = CsMatI::<f32, u32, u64>::new((2, 2), vec![0, 1, 2], vec![1, 0], vec![3., -2.]);
    let recipe = ColumnNormalization::standardize().then(ColumnNormalization::min_max());
    let params = recipe.fit(&matrix).unwrap();
    let op = params.view().apply_frozen(matrix.view());
    assert_eq!(op.matvec(&vec![2_f32, -1.]).unwrap(), vec![1., 0.]);
    let explicit = NormalizationChainParams::from_parts(
        ColumnNormalizationParams::from_parts(2, None, Some(vec![-2_f32; 2])),
        ColumnNormalizationParams::from_parts(2, Some(vec![-1_f32; 2]), None),
    );
    assert_eq!(
        explicit
            .apply_frozen(&matrix)
            .matvec(&vec![1_f32; 2])
            .unwrap(),
        vec![0.5, 3.]
    );
}

#[test]
fn column_stats_support_f32_storage_orientations_and_index_widths() {
    let matrix = CsMat::new_csc((2, 1), vec![0, 2], vec![0, 1], vec![1.0_f32, 3.0]);
    common::check_column_stats_f32(&matrix);
    common::check_column_stats_f32(&matrix.view());
    common::check_column_stats_f32(&matrix.to_csr());
    common::check_column_stats_f32(&SprsCsc::try_new(matrix.view()).unwrap());
    common::check_column_stats_f32(&SprsCsr::try_new(matrix.to_csr()).unwrap());
    let matrix = CsMatI::<f32, u32, u64>::new((2, 1), vec![0, 1, 2], vec![0, 0], vec![1.0, 3.0]);
    common::check_column_stats_f32(&matrix);
    common::check_column_stats_f32(&matrix.to_csc());
}

#[test]
fn sprs_backend_suite() {
    common::run_row_normalization_suite(build, |v| v.to_vec());
    common::run_row_normalization_suite(|tm| build(tm).to_csr(), |v| v.to_vec());
    common::run_row_normalization_suite(|tm| SprsCsc::try_new(build(tm)).unwrap(), |v| v.to_vec());
    common::run_row_normalization_suite(
        |tm| SprsCsr::try_new(build(tm).to_csr()).unwrap(),
        |v| v.to_vec(),
    );
    common::run_column_pipeline_suite(build, |v| v.to_vec());
    common::run_column_pipeline_suite(|tm| build(tm).to_csr(), |v| v.to_vec());
    common::run_column_pipeline_suite(|tm| SprsCsc::try_new(build(tm)).unwrap(), |v| v.to_vec());
    common::run_column_pipeline_suite(
        |tm| SprsCsr::try_new(build(tm).to_csr()).unwrap(),
        |v| v.to_vec(),
    );
    common::batched::run_batched_suite(build);
    common::batched::run_batched_suite(|tm| build(tm).to_csr());
    common::batched::run_batched_suite(|tm| SprsCsc::try_new(build(tm)).unwrap());
    common::batched::run_batched_suite(|tm| SprsCsr::try_new(build(tm).to_csr()).unwrap());
    common::run_submatrix_suite(build, |v| v.to_vec());
    common::run_submatrix_suite(|tm| build(tm).to_csr(), |v| v.to_vec());
    common::run_submatrix_suite(|tm| SprsCsc::try_new(build(tm)).unwrap(), |v| v.to_vec());
    common::run_column_selection_suite(|tm| SprsCsc::try_new(build(tm)).unwrap(), |v| v.to_vec());
    common::run_submatrix_suite(
        |tm| SprsCsr::try_new(build(tm).to_csr()).unwrap(),
        |v| v.to_vec(),
    );
    common::run_materialization_suite(build);
    common::run_materialization_suite(|tm| build(tm).to_csr());
    common::run_materialization_suite(|tm| SprsCsc::try_new(build(tm)).unwrap());
    common::run_materialization_suite(|tm| SprsCsr::try_new(build(tm).to_csr()).unwrap());
    common::run_fused_suite(build, |v| v.to_vec());
    common::run_fused_suite(|tm| build(tm).to_csr(), |v| v.to_vec());
    common::run_fused_suite(|tm| SprsCsc::try_new(build(tm)).unwrap(), |v| v.to_vec());
    common::run_fused_suite(
        |tm| SprsCsr::try_new(build(tm).to_csr()).unwrap(),
        |v| v.to_vec(),
    );
    common::run_gram_suite(|tm| SprsCsc::try_new(build(tm)).unwrap());
    common::run_backend_suite(build, |v| v.to_vec(), Clone::clone);
    common::run_backend_suite(|tm| build(tm).to_csr(), |v| v.to_vec(), Clone::clone);
    common::run_backend_suite(
        |tm| SprsCsr::try_new(build(tm).to_csr()).unwrap(),
        |v| v.to_vec(),
        Clone::clone,
    );
    common::run_sparse_rows_suite(|tm| SprsCsr::try_new(build(tm).to_csr()).unwrap());
    common::run_backend_suite(
        |tm| SprsCsc::try_new(build(tm)).unwrap(),
        |v| v.to_vec(),
        Clone::clone,
    );
    common::run_sparse_columns_suite(|tm| SprsCsc::try_new(build(tm)).unwrap());
    common::run_logical_columns_suite(|tm| SprsCsc::try_new(build(tm)).unwrap());
    common::run_logical_columns_suite(|tm| {
        let mut triplets = sprs::TriMatI::<_, u32>::new((tm.nrows, tm.ncols));
        for &(row, col, value) in &tm.triplets {
            triplets.add_triplet(row, col, value);
        }
        SprsCsc::try_new(triplets.to_csc::<u64>()).unwrap()
    });
}

#[test]
fn row_normalization_accepts_f32_views_and_alternate_indices() {
    let build = |raw: &[Vec<f32>]| -> CsMat<f32> {
        let mut triplets = TriMat::new((raw.len(), raw[0].len()));
        for (i, row) in raw.iter().enumerate() {
            for (j, &value) in row.iter().enumerate() {
                if value != 0.0 {
                    triplets.add_triplet(i, j, value);
                }
            }
        }
        triplets.to_csc()
    };
    common::run_row_normalization_f32_suite(build, |v| v.to_vec());
    common::run_row_normalization_f32_suite(|raw| build(raw).to_csr(), |v| v.to_vec());
    let mut matrix = CsMatI::<f32, u32, u64>::new((2, 2), vec![0, 1, 2], vec![1, 0], vec![3., -2.]);
    let spec = lazymatrix::RowNormalization::standardize();
    let params = spec.fit(&matrix).unwrap();
    let expected = vec![-1., -1.];
    assert_eq!(
        params
            .view()
            .apply_frozen(matrix.view())
            .matvec(&vec![1.; 2])
            .unwrap(),
        vec![0.; 2]
    );
    assert_eq!(
        spec.fit_apply(matrix.view_mut())
            .unwrap()
            .matvec(&vec![1., 0.])
            .unwrap(),
        expected
    );
    let matrix = matrix.to_csc();
    assert_eq!(
        params
            .view()
            .apply_frozen(&matrix)
            .matvec(&vec![1., 0.])
            .unwrap(),
        expected
    );
}

#[test]
fn row_background_ranges_preserve_ieee_arithmetic() {
    use lazymatrix::RowNormalizationParams;
    for (values, center, scale, weights) in [
        (vec![1e308; 2], 1e308, 1e-308, vec![0., 1.]),
        (vec![], -1e308, 1e-308, vec![0., 1.]),
        (vec![], -1e-308, 1., vec![1e308; 2]),
        (vec![], 0., 1., vec![f64::INFINITY, 1.]),
    ] {
        let indices = (0..values.len()).collect();
        let matrix = CsMat::new((1, 2), vec![0, values.len()], indices, values);
        for source in [matrix.clone(), matrix.to_csc()] {
            let expected: f64 = (0..2)
                .map(|j| ((source.get(0, j).copied().unwrap_or(0.) - center) / scale) * weights[j])
                .sum();
            let params =
                RowNormalizationParams::from_parts(1, Some(vec![center]), Some(vec![scale]));
            let rhs = lazymatrix::DenseBlock::new(&weights, weights.len(), 1);
            let batch: common::MaterializeOutput =
                lazymatrix::MatMat::matmat(&params.view().apply_frozen(&source), &rhs).unwrap();
            if expected.is_nan() {
                assert!(batch.values[0].is_nan());
            } else {
                approx::assert_relative_eq!(batch.values[0], expected, epsilon = 1e-12);
            }
            let actual = params
                .view()
                .apply_frozen(&source)
                .matvec(&weights)
                .unwrap()[0];
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                approx::assert_relative_eq!(actual, expected, epsilon = 1e-12);
            }
        }
    }
}

#[test]
fn batched_products_preserve_f32_edges_and_sliced_outer_ranges() {
    let matrix = CsMat::new_csc((2, 1), vec![0, 2], vec![0, 1], vec![1e38_f32; 2]);
    common::batched::check_batched_f32(&matrix, |v| v.to_vec());
    common::batched::check_batched_f32(&matrix.to_csr(), |v| v.to_vec());
    let tm = common::random_matrix(73, 7, 5, 0.5);
    for matrix in [build(&tm), build(&tm).to_csr()] {
        let view = matrix.slice_outer(1..3);
        let values = if matrix.is_csc() {
            tm.dense
                .iter()
                .map(|row| row[1..3].to_vec())
                .collect::<Vec<_>>()
        } else {
            tm.dense[1..3].to_vec()
        };
        common::batched::check_batched(&view, &values);
    }
}

#[test]
fn sprs_weighted_norms_preserve_f32_implicit_contributions() {
    let matrix = CsMat::new_csc((3, 1), vec![0, 2], vec![0, 2], vec![1.0_f32, 1.0]);
    let matrix = SprsCsc::try_new(matrix.view()).unwrap();
    let lazy = LazyMatrix::from_column_parts(matrix, Some(vec![1.0_f32]), None);
    let weights = [1e8_f32, 1.0, 1e8];
    approx::assert_abs_diff_eq!(lazy.column(0).weighted_norm_squared(&weights), 1.0);
    approx::assert_abs_diff_eq!(lazy.sparse_column(0).weighted_norm_squared(&weights), 1.0);
    approx::assert_abs_diff_eq!(
        lazy.column(0)
            .weighted_norm_squared_with_sum(&weights, weights.iter().sum()),
        1.0
    );
    approx::assert_abs_diff_eq!(
        lazy.sparse_column(0)
            .weighted_norm_squared_with_sum(&weights, weights.iter().sum()),
        1.0
    );
    let mut sums = [f32::NAN];
    let mut squares = [f32::NAN];
    lazy.weighted_column_sums_and_squared_norms_into(&weights, &mut sums, &mut squares)
        .unwrap();
    assert_eq!(sums, [-1.0]);
    assert_eq!(squares, [1.0]);
}

#[test]
fn eager_conversion_supports_f32_views_and_other_index_widths() {
    let matrix = CsMat::new_csc((3, 2), vec![0, 1, 2], vec![0, 2], vec![-0.0_f32, 4.0]);
    common::check_materialize_f32(&matrix.view(), &[-0.0, 0.0, 0.0, 0.0, 0.0, 4.0]);
    common::check_materialize_f32(&matrix.to_csr(), &[-0.0, 0.0, 0.0, 0.0, 0.0, 4.0]);
    common::check_materialize_f32(&matrix.slice_outer(1..2), &[0.0, 0.0, 4.0]);
    let mut triplets = sprs::TriMatI::<f32, u32>::new((3, 2));
    triplets.add_triplet(2, 1, 4.0);
    let matrix = SprsCsc::try_new(triplets.to_csc::<u64>()).unwrap();
    common::check_materialize_f32(&matrix, &[0.0, 0.0, 0.0, 0.0, 0.0, 4.0]);
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_weighted_gram_matches_serial() {
    let tm = common::random_matrix(679, 521, 129, 0.2);
    let csr = build(&tm).to_csr();
    common::check_parallel_gram(SprsCsr::try_new(csr.view()).unwrap(), true);

    // Stay below the density cutoff for CSC panels while exercising sparse pairs.
    let mut tm = common::random_matrix(679, 1_301, 353, 0.017);
    // Opposite-signed weights make the first diagonal entry overflow to NaN.
    // The pair is initially eligible for sparse merging and falls back on overflow.
    tm.triplets
        .retain(|&(i, j, _)| j != 0 || !matches!(i, 0 | 3));
    tm.triplets.extend([(0, 0, 1e200), (3, 0, 1e200)]);
    let csc = build(&tm);
    common::check_parallel_gram(SprsCsc::try_new(csc.view()).unwrap(), true);
}

#[test]
fn sprs_gram_accepts_sliced_columns_and_explicit_zeros() {
    use lazymatrix::WeightedGramInto;
    let matrix = CsMat::new_csc(
        (3, 3),
        vec![0, 1, 3, 4],
        vec![0, 0, 2, 1],
        vec![99.0, 0.0, 2.0, -1.0],
    );
    let lazy = LazyMatrix::from_column_parts(
        SprsCsc::try_new(matrix.slice_outer(1..3)).unwrap(),
        Some(vec![1.0, 2.0]),
        None,
    );
    let mut out = common::GramOutput(vec![vec![f64::NAN; 2]; 2]);
    lazy.weighted_gram_into(&[1.0, 2.0, 3.0], &mut out).unwrap();
    let dense = vec![vec![0.0, 0.0], vec![0.0, -1.0], vec![2.0, 0.0]];
    common::assert_gram(
        &out,
        &common::materialize(&dense, lazy.normalization().centers(), None),
        &[1.0, 2.0, 3.0],
    );
}

#[test]
fn sprs_sparse_centered_gram_keeps_implicit_rows_with_large_weights() {
    use lazymatrix::WeightedGramInto;

    let n = 1_000;
    let p = 32;
    let matrix = CsMat::new_csc((n, p), (0..=p).collect(), vec![0; p], vec![1.0_f64; p]);
    let lazy =
        LazyMatrix::from_column_parts(SprsCsc::try_new(matrix).unwrap(), Some(vec![1.0; p]), None);
    let mut weights = vec![1.0_f64; n];
    weights[0] = 1e16;
    let mut out = common::GramOutput(vec![vec![f64::NAN; p]; p]);
    lazy.weighted_gram_into(&weights, &mut out).unwrap();
    for row in &out.0 {
        assert!(row.iter().all(|&value| value == 999.0));
    }
}

#[test]
fn sprs_centered_gram_matches_oracle_for_sparse_pairs() {
    use lazymatrix::WeightedGramInto;

    let (n, p) = (1_000, 32);
    let mut dense = vec![vec![0.0; p]; n];
    let mut triplets = TriMat::new((n, p));
    for (i, row) in dense.iter_mut().enumerate() {
        for (j, entry) in row.iter_mut().enumerate() {
            if i >= j % 17 && (i - j % 17) % 97 == 0 {
                let value = (i % 7) as f64 - 2.0;
                *entry = value;
                triplets.add_triplet(i, j, value);
            }
        }
    }
    let centers: Vec<_> = (0..p).map(|j| 0.1 + j as f64 / 100.0).collect();
    let weights: Vec<_> = (0..n).map(|i| 0.5 + (i % 11) as f64 / 11.0).collect();
    let matrix = SprsCsc::try_new(triplets.to_csc::<usize>()).unwrap();
    let lazy = LazyMatrix::from_column_parts(matrix, Some(centers), None);
    let mut out = common::GramOutput(vec![vec![f64::NAN; p]; p]);
    lazy.weighted_gram_into(&weights, &mut out).unwrap();
    common::assert_gram(
        &out,
        &common::materialize(&dense, lazy.normalization().centers(), None),
        &weights,
    );
}

#[test]
fn sprs_csr_wrapper_checks_orientation_and_borrows_sliced_rows() {
    let matrix = CsMat::new(
        (3, 4),
        vec![0, 1, 3, 4],
        vec![0, 1, 3, 2],
        vec![5.0, 0.0, 2.0, -1.0],
    );
    let data_ptr = matrix.data().as_ptr();
    let indices_ptr = matrix.indices().as_ptr();
    let wrapped = SprsCsr::try_new(matrix).unwrap();
    assert_eq!(wrapped.as_inner().data().as_ptr(), data_ptr);
    let mut matrix = wrapped.into_inner();
    assert_eq!(matrix.indices().as_ptr(), indices_ptr);
    let wrapped = SprsCsr::try_new(matrix.slice_outer(1..3)).unwrap();
    let (columns, values) = wrapped.sparse_row(0);
    assert_eq!(columns, &[1, 3]);
    assert_eq!(values, &[0.0, 2.0]);
    assert_eq!(columns.as_ptr(), matrix.indices()[1..].as_ptr());
    assert_eq!(values.as_ptr(), matrix.data()[1..].as_ptr());
    assert_eq!(wrapped.as_inner().rows(), 2);
    assert_eq!(wrapped.sparse_row(1), (&[2][..], &[-1.0][..]));
    let lazy = LazyMatrix::from_column_parts(&wrapped, Some(vec![0.5; 4]), Some(vec![-2.0; 4]));
    let row = lazy.row(0);
    assert_eq!(row.column_indices().as_ptr(), columns.as_ptr());
    assert_eq!(row.values().as_ptr(), values.as_ptr());
    assert_eq!(
        row.stored_corrections().collect::<Vec<_>>(),
        vec![(1, -0.0), (3, -1.0)]
    );
    assert_eq!(lazy.row(1).values(), &[-1.0]);

    let wrapped = SprsCsr::try_new(matrix.view_mut()).unwrap();
    assert_eq!(wrapped.sparse_row(0).1.as_ptr(), data_ptr);
    let lazy = LazyMatrix::from_column_parts(&wrapped, None, None);
    assert_eq!(lazy.row(0).values().as_ptr(), data_ptr);
    let mut recovered = wrapped.into_inner();
    recovered.data_mut()[0] = 7.0;
    assert_eq!(matrix.data()[0], 7.0);

    let csc = matrix.to_csc();
    let data_ptr = csc.data().as_ptr();
    let rejected = SprsCsr::try_new(csc).unwrap_err();
    assert!(rejected.is_csc());
    assert_eq!(rejected.data().as_ptr(), data_ptr);
    let wrapped = SprsCsr::try_new(rejected.transpose_view()).unwrap();
    for i in 0..rejected.cols() {
        let range = rejected.indptr().outer_inds_sz(i);
        let (columns, values) = wrapped.sparse_row(i);
        assert_eq!(columns, &rejected.indices()[range.clone()]);
        assert_eq!(values.as_ptr(), rejected.data()[range].as_ptr());
    }
}

#[test]
fn sprs_csr_wrapper_supports_alternate_index_and_pointer_widths() {
    let matrix =
        CsMatI::<f32, usize, u64>::new((2, 3), vec![0, 1, 3], vec![1, 0, 2], vec![2.0, 0.0, -1.0]);
    let wrapped = SprsCsr::try_new(matrix.view()).unwrap();
    assert_eq!(wrapped.sparse_row(1), (&[0, 2][..], &[0.0, -1.0][..]));
    assert_eq!(
        wrapped.sparse_row(1).0.as_ptr(),
        matrix.indices()[1..].as_ptr()
    );
    assert_eq!(
        wrapped.sparse_row(1).1.as_ptr(),
        matrix.data()[1..].as_ptr()
    );

    let narrow =
        CsMatI::<f32, u32, u64>::new((2, 3), vec![0, 1, 3], vec![1, 0, 2], vec![2.0, 0.0, -1.0]);
    let wrapped = SprsCsr::try_new(narrow).unwrap();
    assert_eq!(
        wrapped.matvec(&vec![1.0, 2.0, 3.0]).unwrap(),
        vec![4.0, -3.0]
    );
    assert_eq!(wrapped.col_means().unwrap(), vec![0.0, 1.0, -0.5]);
}

#[test]
fn sprs_csc_wrapper_checks_orientation_without_copying() {
    let matrix = CsMat::new_csc(
        (4, 3),
        vec![0, 1, 3, 4],
        vec![0, 1, 3, 2],
        vec![5.0, 0.0, 2.0, -1.0],
    );
    let data_ptr = matrix.data().as_ptr();
    let wrapped = SprsCsc::try_new(matrix).unwrap();
    assert_eq!(wrapped.as_inner().data().as_ptr(), data_ptr);
    let matrix = wrapped.into_inner();
    let view = matrix.slice_outer(1..3);
    let wrapped = SprsCsc::try_new(view).unwrap();
    let (rows, values) = wrapped.sparse_column(0);
    assert_eq!(rows, &[1, 3]);
    assert_eq!(values, &[0.0, 2.0]);
    assert_eq!(rows.as_ptr(), matrix.indices()[1..].as_ptr());
    assert_eq!(values.as_ptr(), matrix.data()[1..].as_ptr());
    let lazy = LazyMatrix::new(
        wrapped,
        ColumnNormalization::new(Centering::Mean, Scaling::L2),
    )
    .unwrap();
    assert_eq!(lazy.sparse_column(0).values().len(), 2);
    assert_close(
        &lazy.matvec(&vec![1.0, 0.0]).unwrap(),
        &[
            -0.5 / 3.0_f64.sqrt(),
            -0.5 / 3.0_f64.sqrt(),
            -0.5 / 3.0_f64.sqrt(),
            1.5 / 3.0_f64.sqrt(),
        ],
        1e-12,
    );
    let csr = matrix.to_csr();
    let data_ptr = csr.data().as_ptr();
    let rejected = SprsCsc::try_new(csr).unwrap_err();
    assert!(rejected.is_csr());
    assert_eq!(rejected.data().as_ptr(), data_ptr);
}

#[test]
fn sprs_views_and_alternate_indices_support_products_and_statistics() {
    let mut csc =
        CsMatI::<f32, u32, u64>::new_csc((3, 2), vec![0, 2, 3], vec![0, 2, 1], vec![1.0, 3.0, 2.0]);
    let csr = csc.to_csr();
    for matrix in [csc.view(), csr.view()] {
        assert_eq!(
            matrix.matvec(&vec![2.0, -1.0]).unwrap(),
            vec![2.0, -2.0, 6.0]
        );
        assert_eq!(matrix.col_means().unwrap(), vec![4.0 / 3.0, 2.0 / 3.0]);
        assert_eq!(
            matrix.mat_transpose_vec(&vec![1.0, 2.0, 3.0]).unwrap(),
            vec![10.0, 4.0]
        );
    }
    let lazy = LazyMatrix::new(
        csc.view_mut(),
        ColumnNormalization::new(Centering::Mean, Scaling::Sd { df: 0 }),
    )
    .unwrap();
    assert!(
        lazy.matvec(&vec![1.0, 2.0])
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );
}

#[test]
fn sprs_sliced_and_transposed_views_use_local_dimensions() {
    let csc = build(&common::random_matrix(57, 8, 6, 0.5));
    let csr = csc.to_csr();
    for matrix in [
        csc.slice_outer(1..5),
        csr.slice_outer(2..7),
        csc.transpose_view(),
        csr.transpose_view(),
    ] {
        let dense: Vec<Vec<_>> = (0..matrix.rows())
            .map(|i| {
                (0..matrix.cols())
                    .map(|j| matrix.get(i, j).copied().unwrap_or(0.0))
                    .collect()
            })
            .collect();
        let v = common::random_vec(58, matrix.cols());
        common::batched::check_normalized_batches(&matrix, &dense);
        common::check_row_normalization(&matrix, &dense, |v| v.to_vec());
        common::check_row_submatrices(&matrix, &dense, |v| v.to_vec());
        let u = common::random_vec(59, matrix.rows());
        for center in [Centering::None, Centering::Mean, Centering::Min] {
            for scale in [
                Scaling::None,
                Scaling::Sd { df: 0 },
                Scaling::Sd { df: 1 },
                Scaling::L1,
                Scaling::L2,
                Scaling::MaxAbs,
                Scaling::Range,
            ] {
                let spec = ColumnNormalization::new(center, scale);
                let lazy = LazyMatrix::new(matrix, spec).unwrap();
                let owned = LazyMatrix::new(matrix.to_owned(), spec).unwrap();
                assert_eq!(
                    lazy.normalization().centers(),
                    owned.normalization().centers()
                );
                assert_eq!(
                    lazy.normalization().scales(),
                    owned.normalization().scales()
                );
                let normalized = common::materialize(
                    &dense,
                    lazy.normalization().centers(),
                    lazy.normalization().scales(),
                );
                assert_close(
                    &lazy.matvec(&v).unwrap(),
                    &common::dense_matvec(&normalized, &v),
                    1e-10,
                );
                assert_close(
                    &lazy.mat_transpose_vec(&u).unwrap(),
                    &common::dense_tmatvec(&normalized, &u),
                    1e-10,
                );
                if matrix.is_csc() {
                    let columns = LazyMatrix::new(SprsCsc::try_new(matrix).unwrap(), spec).unwrap();
                    for j in 0..matrix.cols() {
                        let column = columns.column(j);
                        let range = matrix.indptr().outer_inds_sz(j);
                        assert_eq!(column.raw().data().as_ptr(), matrix.data()[range].as_ptr());
                        approx::assert_abs_diff_eq!(
                            column.dot(&u),
                            common::dense_tmatvec(&normalized, &u)[j],
                            epsilon = 1e-10
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn sprs_f32_normalization_and_mutable_csc_view() {
    let mut csc = CsMat::new_csc(
        (2, 2),
        vec![0, 2, 4],
        vec![0, 1, 0, 1],
        vec![1.0_f32, 3.0, 3.0, 3.0],
    );
    let csr = csc.to_csr();
    for matrix in [csc.view(), csr.view()] {
        let lazy = LazyMatrix::new(
            matrix,
            ColumnNormalization::new(Centering::Mean, Scaling::Sd { df: 0 }),
        )
        .unwrap();
        assert_eq!(lazy.normalization().centers(), Some([2.0, 3.0].as_slice()));
        assert_eq!(lazy.normalization().scales(), Some([1.0, 1.0].as_slice()));
        assert_eq!(lazy.matvec(&vec![2.0, 1.0]).unwrap(), vec![-2.0, 2.0]);
        assert_eq!(
            lazy.mat_transpose_vec(&vec![1.0, 2.0]).unwrap(),
            vec![1.0, 0.0]
        );
    }
    let wrapped = SprsCsc::try_new(csc.view_mut()).unwrap();
    let lazy = LazyMatrix::new(
        wrapped,
        ColumnNormalization::new(Centering::Mean, Scaling::Sd { df: 0 }),
    )
    .unwrap();
    assert_eq!(lazy.column(0).dot(&[1.0, 2.0]), 1.0);
}

#[test]
fn sprs_infinite_statistics_preserve_ieee_values() {
    let csc = CsMat::new_csc(
        (2, 2),
        vec![0, 1, 2],
        vec![0, 1],
        vec![f64::INFINITY, f64::NEG_INFINITY],
    );
    let csr = csc.to_csr();
    for matrix in [csc.view(), csr.view()] {
        assert_eq!(
            matrix.col_means().unwrap(),
            vec![f64::INFINITY, f64::NEG_INFINITY]
        );
        assert!(matrix.col_sds(0).unwrap().iter().all(|v| v.is_nan()));
        assert_eq!(matrix.col_mins().unwrap(), vec![0.0, f64::NEG_INFINITY]);
        assert_eq!(matrix.col_ranges().unwrap(), vec![f64::INFINITY; 2]);
        assert_eq!(matrix.col_maxabs().unwrap(), vec![f64::INFINITY; 2]);
        assert_eq!(
            matrix.col_l1_centered(&[1.0, -1.0]).unwrap(),
            vec![f64::INFINITY; 2]
        );
        assert_eq!(
            matrix.col_l2_centered(&[1.0, -1.0]).unwrap(),
            vec![f64::INFINITY; 2]
        );
        assert_eq!(
            matrix.col_maxabs_centered(&[1.0, -1.0]).unwrap(),
            vec![f64::INFINITY; 2]
        );
    }
}

#[test]
fn sprs_reusable_products_validate_dimensions_and_overwrite_nan() {
    let csc = CsMat::new_csc((3, 2), vec![0, 1, 2], vec![0, 2], vec![2.0, -1.0]);
    for matrix in [csc.view(), csc.transpose_view()] {
        let mut out = vec![f64::NAN; matrix.rows()];
        matrix
            .matvec_into(&vec![1.0; matrix.cols()], &mut out)
            .unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(
            std::panic::catch_unwind(|| matrix.matvec(&vec![1.0; matrix.cols() + 1]).unwrap())
                .is_err()
        );
        assert!(
            std::panic::catch_unwind(|| matrix
                .mat_transpose_vec(&vec![1.0; matrix.rows() + 1])
                .unwrap())
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(|| matrix
                .matvec_into(&vec![1.0; matrix.cols()], &mut vec![0.0; matrix.rows() + 1])
                .unwrap())
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(|| matrix
                .mat_transpose_vec_into(
                    &vec![1.0; matrix.rows()],
                    &mut vec![0.0; matrix.cols() + 1]
                )
                .unwrap())
            .is_err()
        );
    }
}

#[cfg(feature = "ndarray_all")]
macro_rules! ndarray_suite {
    ($name:ident, $backend:ident) => {
        mod $name {
            use super::*;
            use crate::backend_aliases::$backend as ndarray;
            #[test]
            fn sprs_ndarray_vectors_and_strided_destinations() {
                use ndarray::{Array1, array, s};
                common::run_backend_suite(build, |v| Array1::from_vec(v.to_vec()), |v| v.to_vec());
                common::run_backend_suite(
                    |tm| build(tm).to_csr(),
                    |v| Array1::from_vec(v.to_vec()),
                    |v| v.to_vec(),
                );
                common::run_backend_suite(
                    |tm| SprsCsr::try_new(build(tm).to_csr()).unwrap(),
                    |v| Array1::from_vec(v.to_vec()),
                    |v| v.to_vec(),
                );
                let matrix = CsMat::new_csc((3, 2), vec![0, 1, 2], vec![0, 2], vec![2.0, -1.0]);
                let storage = array![1.0, -99.0, 2.0];
                let mut out = Array1::from_elem(6, f64::NAN);
                matrix
                    .matvec_into(&storage.slice(s![..;-2]), &mut out.slice_mut(s![..;-2]))
                    .unwrap();
                assert_eq!(out.slice(s![..;-2]).to_vec(), vec![4.0, 0.0, -1.0]);
                assert!(out.slice(s![..;2]).iter().all(|v| v.is_nan()));

                let csr = SprsCsr::try_new(matrix.to_csr()).unwrap();
                out.fill(f64::NAN);
                csr.matvec_into(&storage.slice(s![..;-2]), &mut out.slice_mut(s![..;-2]))
                    .unwrap();
                assert_eq!(out.slice(s![..;-2]).to_vec(), vec![4.0, 0.0, -1.0]);
                assert!(out.slice(s![..;2]).iter().all(|v| v.is_nan()));

                let lazy = LazyMatrix::new(
                    SprsCsc::try_new(matrix.view()).unwrap(),
                    ColumnNormalization::new(Centering::Mean, Scaling::Sd { df: 0 }),
                )
                .unwrap();
                let input = array![1.0, 3.0, 2.0];
                let mut transpose_out = array![f64::NAN, -99.0, f64::NAN, -99.0];
                lazy.mat_transpose_vec_into(
                    &input.slice(s![..;-1]),
                    &mut transpose_out.slice_mut(s![..;2]),
                )
                .unwrap();
                assert_close(
                    &transpose_out.slice(s![..;2]).to_vec(),
                    &lazy.mat_transpose_vec(&vec![2.0, 3.0, 1.0]).unwrap(),
                    1e-12,
                );
                assert_eq!(transpose_out.slice(s![1..;2]).to_vec(), vec![-99.0; 2]);
            }
        }
    };
}

#[cfg(feature = "ndarray_v0_15")]
ndarray_suite!(ndarray_0_15, ndarray_0_15);

#[cfg(feature = "ndarray_v0_16")]
ndarray_suite!(ndarray_0_16, ndarray_0_16);

#[cfg(feature = "ndarray_v0_17")]
ndarray_suite!(ndarray_0_17, ndarray_0_17);
