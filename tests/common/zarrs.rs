use super::compat;
use crate::common;
use compat::zarrs;
use compat::{float32, float64, store_chunk, store_subset};
use lazymatrix::{
    ColumnNormalization, ColumnStats, LazyMatrix, MatVec, QuantileRange, ZarrMatrix,
    ZarrMatrixError,
};
use std::sync::Arc;
use zarrs::array::{Array, ArrayBuilder};
use zarrs::storage::store::MemoryStore;

#[path = "zarrs_rows.rs"]
mod rows;

fn build(tm: &common::TestMatrix, chunk: [u64; 2]) -> ZarrMatrix<Array<MemoryStore>> {
    let array = ArrayBuilder::new(
        vec![tm.nrows as u64, tm.ncols as u64],
        chunk.to_vec(),
        float64(),
        0.0f64,
    )
    .build(Arc::new(MemoryStore::new()), "/matrix")
    .unwrap();
    if tm.nrows != 0 && tm.ncols != 0 {
        let values: Vec<_> = tm.dense.iter().flatten().copied().collect();
        store_subset(&array, &values).unwrap();
    }
    ZarrMatrix::try_new(array).unwrap()
}

#[test]
fn zarrs_backend_suite() {
    for chunks in [[3, 2], [1, 7], [16, 1], [32, 32]] {
        common::run_submatrix_suite(|tm| build(tm, chunks), |v| v.to_vec());
        common::batched::run_batched_suite(|tm| build(tm, chunks));
        common::run_materialization_suite(|tm| build(tm, chunks));
        common::run_fused_suite(|tm| build(tm, chunks), |v| v.to_vec());
        common::run_column_pipeline_suite(|tm| build(tm, chunks), |v| v.to_vec());
        common::run_backend_suite(|tm| build(tm, chunks), |v| v.to_vec(), |v| v.clone());
    }
}

#[test]
fn batched_products_scan_once_and_discard_failed_normalization() {
    use lazymatrix::{
        MatMat, MatMatInto, MatTransposeMat, MatTransposeMatInto, MatrixOwned, MatrixRead,
        MatrixShape, Transpose,
    };
    for compressed in [false, true] {
        let (matrix, store) = tracked(compressed);
        let (n, p) = (matrix.nrows(), matrix.ncols());
        let lazy = LazyMatrix::from_column_parts(&matrix, Some(vec![1.; p]), Some(vec![2.; p]));
        store.reset();
        let view = Transpose::new(&lazy);
        assert_scans(&store, &matrix, 0);
        for k in [0, 1, 4, 17, 33] {
            let mut rhs = common::MaterializeOutput::zeros(p, k);
            rhs.values.fill(2.);
            let mut u = common::MaterializeOutput::zeros(n, k);
            u.values.fill(1.);
            store.reset();
            let out: common::MaterializeOutput = lazy.matmat(&rhs).unwrap();
            assert_scans(&store, &matrix, usize::from(k != 0));
            store.reset();
            let transpose: common::MaterializeOutput = lazy.mat_transpose_mat(&u).unwrap();
            assert_scans(&store, &matrix, usize::from(k != 0));
            store.reset();
            let view_forward: common::MaterializeOutput = view.matmat(&u).unwrap();
            assert_eq!(view_forward.values, transpose.values);
            assert_scans(&store, &matrix, usize::from(k != 0));
            store.reset();
            let view_transpose: common::MaterializeOutput = view.mat_transpose_mat(&rhs).unwrap();
            assert_eq!(view_transpose.values, out.values);
            assert_scans(&store, &matrix, usize::from(k != 0));
            for i in 0..n {
                for r in 0..k {
                    assert_eq!(
                        out.get(i, r),
                        (0..p).map(|j| (i * p + j) as f64).sum::<f64>()
                    );
                }
            }
            for j in 0..p {
                for r in 0..k {
                    assert_eq!(
                        transpose.get(j, r),
                        (0..n).map(|i| (i * p + j) as f64 / 2.).sum::<f64>()
                    );
                }
            }
        }
        let mut rhs = common::MaterializeOutput::zeros(p, 3);
        rhs.values.fill(1.);
        let mut raw = common::MaterializeOutput::zeros(n, 3);
        store.reset();
        store.fail_after.store(2, Ordering::Relaxed);
        assert!(matrix.matmat_into(&rhs, &mut raw).is_err());
        rhs.values.fill(2.);
        let mut corrected = common::MaterializeOutput::zeros(n, 3);
        corrected.values.fill(999.);
        store.reset();
        store.fail_after.store(2, Ordering::Relaxed);
        assert!(
            lazy.matmat_into(&rhs, &mut corrected)
                .unwrap_err()
                .to_string()
                .contains("injected read failure")
        );
        assert_eq!(corrected.values, raw.values);
        let mut u = common::MaterializeOutput::zeros(n, 3);
        u.values.fill(1.);
        let mut raw_t = common::MaterializeOutput::zeros(p, 3);
        store.reset();
        store.fail_after.store(2, Ordering::Relaxed);
        assert!(matrix.mat_transpose_mat_into(&u, &mut raw_t).is_err());
        let mut corrected_t = common::MaterializeOutput::zeros(p, 3);
        store.reset();
        store.fail_after.store(2, Ordering::Relaxed);
        assert!(lazy.mat_transpose_mat_into(&u, &mut corrected_t).is_err());
        assert_eq!(corrected_t.values, raw_t.values);
        store.reset();
        lazy.matmat_into(&rhs, &mut corrected).unwrap();
        assert_scans(&store, &matrix, 1);
        store.reset();
        let mut wrong = common::MaterializeOutput::zeros(n + 1, 3);
        wrong.values.fill(99.);
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                || lazy.matmat_into(&rhs, &mut wrong)
            ))
            .is_err()
        );
        assert!(wrong.values.iter().all(|&v| v == 99.));
        assert!(store.keys.lock().unwrap().is_empty());
    }
    let array = ArrayBuilder::new(vec![2, 1], vec![2, 1], float32(), 1e38_f32)
        .build(Arc::new(MemoryStore::new()), "/batched-f32")
        .unwrap();
    common::batched::check_batched_f32(&ZarrMatrix::<_, f32>::try_new(array).unwrap(), |v| {
        v.to_vec()
    });
}

#[test]
fn batched_products_preserve_nonzero_fill_and_exclude_edge_padding() {
    use lazymatrix::{DenseBlock, MatMat, MatTransposeMat, MatrixRead};
    let array = ArrayBuilder::new(vec![3, 2], vec![2, 2], float64(), 5_f64)
        .build(Arc::new(MemoryStore::new()), "/batched-fill")
        .unwrap();
    let matrix = ZarrMatrix::<_, f64>::try_new(array).unwrap();
    let lazy = LazyMatrix::from_column_parts(matrix, Some(vec![1.; 2]), Some(vec![2.; 2]));
    let rhs = DenseBlock::new(&[1.; 8], 2, 4);
    let out: common::MaterializeOutput = lazy.matmat(&rhs).unwrap();
    assert!(out.values.iter().all(|&v| v == 4.));
    let u = DenseBlock::new(&[1.; 12], 3, 4);
    let transpose: common::MaterializeOutput = lazy.mat_transpose_mat(&u).unwrap();
    assert_eq!(transpose.get(0, 0), 6.);
    assert!(transpose.values.iter().all(|&v| v == 6.));
}

#[test]
fn missing_chunks_use_their_fill_value() {
    use lazymatrix::{MatTransposeVecScaledInto, MatVecScaledInto};
    let array = ArrayBuilder::new(vec![3, 2], vec![2, 2], float64(), 5.0f64)
        .build(Arc::new(MemoryStore::new()), "/matrix")
        .unwrap();
    let matrix = ZarrMatrix::<_, f64>::try_new(array).unwrap();
    assert_eq!(matrix.col_means().unwrap(), [5.0, 5.0]);
    assert_eq!(matrix.matvec(&vec![2.0, 3.0]).unwrap(), [25.0; 3]);
    let lazy = LazyMatrix::new(&matrix, ColumnNormalization::default()).unwrap();
    assert_eq!(lazy.matvec(&vec![2.0, 3.0]).unwrap(), [25.0; 3]);
    let mut forward = vec![3.0; 3];
    matrix
        .matvec_scaled_into(2.0, &vec![2.0, 3.0], -1.0, &mut forward)
        .unwrap();
    assert_eq!(forward, [47.0; 3]);
    let mut transpose = vec![f64::NAN; 2];
    matrix
        .mat_transpose_vec_scaled_into(2.0, &vec![1.0; 3], 0.0, &mut transpose)
        .unwrap();
    assert_eq!(transpose, [30.0; 2]);
}

#[test]
fn finite_constant_fill_has_an_exact_mean_and_zero_sd() {
    let array = ArrayBuilder::new(vec![3, 2], vec![2, 1], float32(), f32::MAX)
        .build(Arc::new(MemoryStore::new()), "/constant")
        .unwrap();
    let matrix = ZarrMatrix::<_, f32>::try_new(array).unwrap();
    common::check_constant_column_stats(&matrix, &[f32::MAX; 2]);
}

#[test]
fn rectangular_reads_pack_values_and_reuse_only_the_buffer_prefix() {
    use lazymatrix::{MatrixShape, ReadBlock};
    for compressed in [false, true] {
        let (matrix, store) = tracked(compressed);
        let mut buffer = vec![-99.0; 18];
        let address = buffer.as_ptr();
        for (rows, cols) in [(0..2, 0..2), (1..5, 1..3), (4..5, 2..3), (0..5, 0..3)] {
            store.reset();
            buffer.fill(-99.0);
            let len = rows.len() * cols.len();
            let matrix_ref = &matrix;
            let block = lazymatrix::ReadBlock::read_block(
                &matrix_ref,
                rows.clone(),
                cols.clone(),
                &mut buffer,
            )
            .unwrap();
            assert_eq!((block.nrows(), block.ncols()), (rows.len(), cols.len()));
            let expected: Vec<_> = rows
                .flat_map(|i| cols.clone().map(move |j| (i * 3 + j + 1) as f64))
                .collect();
            assert_eq!(block.values(), expected);
            assert_eq!(&buffer[len..], vec![-99.0; 18 - len]);
            assert_eq!(buffer.as_ptr(), address);
        }
        store.reset();
        assert_eq!(matrix.read_block(5..5, 0..3, &mut []).unwrap().ncols(), 3);
        assert_eq!(matrix.read_block(0..5, 3..3, &mut []).unwrap().nrows(), 5);
        assert!(store.keys.lock().unwrap().is_empty());
    }
}

#[test]
fn rectangular_read_failure_discards_partial_values_and_allows_retry() {
    use lazymatrix::ReadBlock;
    let (matrix, store) = tracked(false);
    let mut buffer = [999.0; 17];
    store.fail_after.store(1, Ordering::Relaxed);
    let error = matrix.read_block(0..5, 0..3, &mut buffer).unwrap_err();
    assert!(error.to_string().contains("injected read failure"));
    assert_eq!(store.keys.lock().unwrap().len(), 2);
    assert_ne!(buffer[0], 999.0);
    assert_eq!(&buffer[15..], &[999.0; 2]);
    store.reset();
    let block = matrix.read_block(0..5, 0..3, &mut buffer).unwrap();
    assert_eq!(block.values(), &(1..=15).map(f64::from).collect::<Vec<_>>());
    assert_scans(&store, &matrix, 1);
}

#[test]
fn rectangular_reads_validate_before_storage_access() {
    use lazymatrix::ReadBlock;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let (matrix, store) = tracked(false);
    for (rows, cols, capacity) in [
        (0..6, 0..1, 6),
        (0..1, 0..4, 4),
        (std::ops::Range { start: 3, end: 2 }, 0..1, 1),
        (0..2, 0..2, 3),
    ] {
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                matrix
                    .read_block(rows, cols, &mut vec![0.0; capacity])
                    .unwrap();
            }))
            .is_err()
        );
        assert!(store.keys.lock().unwrap().is_empty());
    }
}

#[test]
fn rectangular_reads_preserve_fill_values_and_f32_edge_values() {
    use lazymatrix::ReadBlock;
    let array = ArrayBuilder::new(vec![3, 3], vec![2, 2], float32(), 7.0_f32)
        .build(Arc::new(MemoryStore::new()), "/blocks")
        .unwrap();
    store_chunk(&array, &[1, 1], &[3.0_f32, f32::NAN, f32::NAN, f32::NAN]).unwrap();
    let matrix = ZarrMatrix::<_, f32>::try_new(array).unwrap();
    let widened = lazymatrix::WidenF32::new(&matrix);
    assert!(widened.native_column_stats().is_none());
    assert_eq!(widened.block_access(), matrix.block_access());
    let buffered = lazymatrix::BufferedMatrix::new(widened, [2, 2]);
    let centered = LazyMatrix::new(
        buffered,
        ColumnNormalization::new(lazymatrix::Centering::Mean, lazymatrix::Scaling::None),
    )
    .unwrap();
    let result = centered.matvec(&vec![0.0, 0.0, 1.0]).unwrap();
    for (actual, expected) in result.iter().zip([4.0 / 3.0, 4.0 / 3.0, -8.0 / 3.0]) {
        approx::assert_abs_diff_eq!(*actual, expected, epsilon = 1e-14);
    }
    let fitted = lazymatrix::MinMaxNormalization::new(-2.0, 2.0)
        .unwrap()
        .fit_apply(&matrix)
        .unwrap();
    assert_eq!(
        fitted.matvec(&vec![0.0, 0.0, 1.0]).unwrap(),
        [2.0, 2.0, -2.0]
    );
    let mut buffer = [0.0_f32; 4];
    assert_eq!(
        matrix.read_block(1..3, 1..3, &mut buffer).unwrap().values(),
        &[7.0, 7.0, 7.0, 3.0]
    );
}

#[test]
fn submatrices_read_only_intersecting_chunks_and_inherit_parameters() {
    use lazymatrix::{MatrixOwned, WeightedColumnSumsInto, WeightedGramInto};
    for compressed in [false, true] {
        let (matrix, store) = tracked(compressed);
        let lazy = LazyMatrix::from_column_parts(
            &matrix,
            Some(vec![f64::NAN, f64::NAN, 3.0]),
            Some(vec![f64::NAN, f64::NAN, -2.0]),
        );
        let view = lazy.submatrix(1..5, 1..3).submatrix(2..4, 1..2);
        assert!(store.keys.lock().unwrap().is_empty());
        let expected: Vec<_> = [1, 2]
            .map(|i| matrix.as_inner().chunk_key(&[i, 1]).to_string())
            .into();
        macro_rules! check_reads {
            ($operation:expr) => {{
                store.reset();
                let value = $operation;
                assert_eq!(*store.keys.lock().unwrap(), expected);
                value
            }};
        }
        assert_eq!(
            check_reads!(view.matvec(&vec![2.0]).unwrap()),
            [-9.0, -12.0]
        );
        assert_eq!(
            check_reads!(view.mat_transpose_vec(&vec![-1.0, 2.0]).unwrap()),
            [-7.5]
        );
        let eager = check_reads!(view.to_eager::<common::MaterializeOutput>().unwrap());
        assert_eq!(eager.data().values, [-4.5, -6.0]);
        assert_eq!(eager.normalization().centers().unwrap(), &[3.0]);
        assert_eq!(eager.normalization().scales().unwrap(), &[-2.0]);
        let mut sums = [f64::NAN];
        check_reads!(
            view.weighted_column_sums_into(&[-1.0, 2.0], &mut sums)
                .unwrap()
        );
        assert_eq!(sums, [-7.5]);
        let mut gram = common::MaterializeOutput::zeros(1, 1);
        check_reads!(view.weighted_gram_into(&[-1.0, 2.0], &mut gram).unwrap());
        assert_eq!(gram.values, [51.75]);
    }
}

#[test]
fn submatrix_failures_stop_reads_and_outputs_can_be_reused() {
    use lazymatrix::{MatrixOwned, WeightedColumnSumsInto, WeightedGramInto};
    for compressed in [false, true] {
        let (matrix, store) = tracked(compressed);
        let lazy = LazyMatrix::from_column_parts(&matrix, Some(vec![3.0; 3]), Some(vec![-2.0; 3]));
        let view = lazy.submatrix(3..5, 2..3);
        macro_rules! fail_read {
            ($operation:expr) => {{
                store.reset();
                store.fail_after.store(1, Ordering::Relaxed);
                let error: ZarrMatrixError = $operation.err().expect("read must fail");
                assert!(error.to_string().contains("injected read failure"));
                assert!(std::error::Error::source(&error).is_some());
                assert_eq!(store.keys.lock().unwrap().len(), 2);
            }};
        }
        let mut y = vec![99.0; 2];
        fail_read!(view.matvec_into(&vec![2.0], &mut y));
        assert_eq!(y, [99.0; 2]);
        let mut t = vec![99.0];
        fail_read!(view.mat_transpose_vec_into(&vec![-1.0, 2.0], &mut t));
        assert_eq!(t, [99.0]);
        let mut dense = common::MaterializeOutput::zeros(2, 1);
        dense.values.fill(99.0);
        fail_read!(view.to_eager_into(&mut dense));
        assert_eq!(dense.values, [-4.5, 99.0]);
        let mut sums = [99.0];
        fail_read!(view.weighted_column_sums_into(&[-1.0, 2.0], &mut sums));
        assert_eq!(sums, [4.5]);
        let mut gram = common::MaterializeOutput::zeros(1, 1);
        gram.values.fill(99.0);
        fail_read!(view.weighted_gram_into(&[-1.0, 2.0], &mut gram));
        assert_eq!(gram.values, [99.0]);
        store.reset();
        view.matvec_into(&vec![2.0], &mut y).unwrap();
        view.mat_transpose_vec_into(&vec![-1.0, 2.0], &mut t)
            .unwrap();
        view.to_eager_into(&mut dense).unwrap();
        view.weighted_column_sums_into(&[-1.0, 2.0], &mut sums)
            .unwrap();
        view.weighted_gram_into(&[-1.0, 2.0], &mut gram).unwrap();
        assert_eq!(y, [-9.0, -12.0]);
        assert_eq!(t, [-7.5]);
        assert_eq!(dense.values, [-4.5, -6.0]);
        assert_eq!(sums, [-7.5]);
        assert_eq!(gram.values, [51.75]);
    }
}

#[test]
fn submatrix_empty_ranges_and_zero_alpha_skip_failing_storage() {
    use lazymatrix::{
        MatTransposeVecScaledInto, MatVecScaledInto, MatrixOwned, WeightedColumnSumsInto,
        WeightedGramInto,
    };
    let (matrix, store) = tracked(false);
    let lazy =
        LazyMatrix::from_column_parts(&matrix, Some(vec![f64::NAN; 3]), Some(vec![f64::NAN; 3]));
    store.fail_after.store(0, Ordering::Relaxed);
    for (rows, cols) in [(5..5, 0..3), (0..5, 3..3), (5..5, 3..3)] {
        let view = lazy.submatrix(rows, cols);
        assert_eq!(
            view.matvec(&vec![f64::NAN; view.ncols()]).unwrap(),
            vec![0.0; view.nrows()]
        );
        assert_eq!(
            view.mat_transpose_vec(&vec![f64::NAN; view.nrows()])
                .unwrap(),
            vec![0.0; view.ncols()]
        );
        view.to_eager::<common::MaterializeOutput>().unwrap();
        let mut sums = vec![f64::NAN; view.ncols()];
        view.weighted_column_sums_into(&vec![f64::NAN; view.nrows()], &mut sums)
            .unwrap();
        assert_eq!(sums, vec![0.0; view.ncols()]);
        let mut gram = common::MaterializeOutput::zeros(view.ncols(), view.ncols());
        gram.values.fill(f64::NAN);
        view.weighted_gram_into(&vec![f64::NAN; view.nrows()], &mut gram)
            .unwrap();
        assert!(gram.values.iter().all(|&v| v == 0.0));
    }
    let view = lazy.submatrix(1..5, 1..3);
    let mut y = vec![f64::NAN; 4];
    view.matvec_scaled_into(-0.0, &vec![f64::NAN; 2], 0.0, &mut y)
        .unwrap();
    assert_eq!(y, [0.0; 4]);
    let mut t = vec![3.0; 2];
    view.mat_transpose_vec_scaled_into(0.0, &vec![f64::NAN; 4], -2.0, &mut t)
        .unwrap();
    assert_eq!(t, [-6.0; 2]);
    assert!(store.keys.lock().unwrap().is_empty());
}

#[test]
fn submatrix_kernels_validate_before_reading_or_writing() {
    use lazymatrix::{MatrixOwned, SubmatrixKernel};
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let (matrix, store) = tracked(false);
    store.fail_after.store(0, Ordering::Relaxed);
    let mut y = vec![99.0; 3];
    let mut t = vec![99.0; 2];
    let mut dense = common::MaterializeOutput::zeros(3, 2);
    dense.values.fill(99.0);
    let mut gram = common::MaterializeOutput::zeros(2, 2);
    gram.values.fill(99.0);
    for (rows, cols, centers, scales) in [
        (std::ops::Range { start: 2, end: 1 }, 1..3, None, None),
        (0..6, 1..3, None, None),
        (1..4, 0..4, None, None),
        (1..4, 1..3, Some(vec![0.0]), None),
        (1..4, 1..3, None, Some(vec![1.0])),
        (1..4, 1..3, None, Some(vec![1.0, 0.0])),
        (1..4, 1..3, None, Some(vec![-0.0, 1.0])),
    ] {
        macro_rules! rejected {
            ($operation:expr) => {
                assert!(
                    catch_unwind(AssertUnwindSafe(|| {
                        $operation.unwrap();
                    }))
                    .is_err()
                );
            };
        }
        rejected!(matrix.submatrix_matvec_into(
            rows.clone(),
            cols.clone(),
            centers.as_deref(),
            scales.as_deref(),
            0.0,
            &[1.0; 2],
            0.0,
            &mut y
        ));
        rejected!(matrix.submatrix_transpose_into(
            rows.clone(),
            cols.clone(),
            centers.as_deref(),
            scales.as_deref(),
            0.0,
            &[1.0; 3],
            0.0,
            &mut t
        ));
        rejected!(matrix.materialize_submatrix_into(
            rows.clone(),
            cols.clone(),
            centers.as_deref(),
            scales.as_deref(),
            &mut dense
        ));
        rejected!(matrix.submatrix_weighted_column_sums_into(
            rows.clone(),
            cols.clone(),
            centers.as_deref(),
            scales.as_deref(),
            &[1.0; 3],
            &mut t
        ));
        rejected!(matrix.submatrix_weighted_gram_into(
            rows,
            cols,
            centers.as_deref(),
            scales.as_deref(),
            &[1.0; 3],
            &mut gram
        ));
    }
    for (input, output) in [(1, 2), (3, 1)] {
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                matrix
                    .submatrix_weighted_column_sums_into(
                        1..4,
                        1..3,
                        None,
                        None,
                        &vec![1.0; input],
                        &mut vec![99.0; output],
                    )
                    .unwrap();
            }))
            .is_err()
        );
    }
    assert_eq!(y, [99.0; 3]);
    assert_eq!(t, [99.0; 2]);
    assert_eq!(dense.values, [99.0; 6]);
    assert_eq!(gram.values, [99.0; 4]);
    assert!(store.keys.lock().unwrap().is_empty());
}

#[test]
fn submatrices_preserve_f32_fill_and_ignore_nonfinite_padding() {
    use lazymatrix::{MatrixOwned, WeightedColumnSumsInto, WeightedGramInto};
    let array = ArrayBuilder::new(vec![3, 3], vec![2, 2], float32(), 7.0_f32)
        .build(Arc::new(MemoryStore::new()), "/submatrix-fill")
        .unwrap();
    store_chunk(&array, &[1, 1], &[3.0_f32, f32::NAN, f32::NAN, f32::NAN]).unwrap();
    let matrix = ZarrMatrix::<_, f32>::try_new(array).unwrap();
    let lazy = LazyMatrix::from_column_parts(
        matrix,
        Some(vec![f32::NAN, 2.0, 3.0]),
        Some(vec![f32::NAN, 4.0, 2.0]),
    );
    let view = lazy.submatrix(1..3, 1..3);
    assert_eq!(view.matvec(&vec![1.0; 2]).unwrap(), [3.25, 1.25]);
    assert_eq!(view.mat_transpose_vec(&vec![1.0; 2]).unwrap(), [2.5, 2.0]);
    let eager = view.to_eager::<common::MaterializeOutput<f32>>().unwrap();
    assert_eq!(eager.data().values, [1.25, 2.0, 1.25, 0.0]);
    let mut sums = [f32::NAN; 2];
    view.weighted_column_sums_into(&[1.0, -1.0], &mut sums)
        .unwrap();
    assert_eq!(sums, [0.0, 2.0]);
    let mut gram = common::MaterializeOutput::<f32>::zeros(2, 2);
    view.weighted_gram_into(&[1.0, -1.0], &mut gram).unwrap();
    assert_eq!(gram.values, [0.0, 2.5, 2.5, 4.0]);
}

#[test]
fn fused_products_preserve_scan_counts_and_skip_reads_for_zero_alpha() {
    use lazymatrix::{MatTransposeVecScaledInto, MatVecScaledInto, WithIntercept};
    fn exercise<O>(op: &O, matrix: &ZarrMatrix<Array<TrackedStore>>, store: &TrackedStore)
    where
        O: MatVec<Vec<f64>>
            + MatTransposeVec<Vec<f64>>
            + MatVecScaledInto<Vec<f64>, Vec<f64>, f64>
            + MatTransposeVecScaledInto<Vec<f64>, Vec<f64>, f64>,
    {
        let x = vec![1.0; op.ncols()];
        let u = vec![1.0; op.nrows()];
        let expected_forward = op.matvec(&x).unwrap();
        let expected_transpose = op.mat_transpose_vec(&u).unwrap();
        store.reset();
        let mut forward = vec![3.0; op.nrows()];
        op.matvec_scaled_into(2.0, &x, -1.0, &mut forward).unwrap();
        assert_eq!(
            forward,
            expected_forward
                .iter()
                .map(|p| 2.0 * p - 3.0)
                .collect::<Vec<_>>()
        );
        assert_scans(store, matrix, 1);
        store.reset();
        let mut transpose = vec![3.0; op.ncols()];
        op.mat_transpose_vec_scaled_into(2.0, &u, -1.0, &mut transpose)
            .unwrap();
        assert_eq!(
            transpose,
            expected_transpose
                .iter()
                .map(|p| 2.0 * p - 3.0)
                .collect::<Vec<_>>()
        );
        assert_scans(store, matrix, 1);
        store.reset();
        store.fail_after.store(0, Ordering::Relaxed);
        op.matvec_scaled_into(-0.0, &vec![f64::NAN; op.ncols()], 0.0, &mut forward)
            .unwrap();
        op.mat_transpose_vec_scaled_into(0.0, &vec![f64::NAN; op.nrows()], 0.0, &mut transpose)
            .unwrap();
        assert_eq!(forward, vec![0.0; op.nrows()]);
        assert_eq!(transpose, vec![0.0; op.ncols()]);
        assert_scans(store, matrix, 0);
        store.reset();
    }
    for compressed in [false, true] {
        let (matrix, store) = tracked(compressed);
        exercise(&matrix, &matrix, &store);
        for center in [None, Some(vec![2.0; 3])] {
            for scale in [None, Some(vec![-4.0; 3])] {
                let lazy = LazyMatrix::from_column_parts(&matrix, center.clone(), scale);
                exercise(&lazy, &matrix, &store);
                exercise(&WithIntercept::new(&lazy), &matrix, &store);
            }
        }
    }
}

#[test]
fn fused_read_failures_do_not_apply_normalization_or_intercept_corrections() {
    use lazymatrix::{MatVecScaledInto, WithIntercept};
    let (matrix, store) = tracked(false);
    let lazy = LazyMatrix::from_column_parts(&matrix, Some(vec![2.0; 3]), Some(vec![4.0; 3]));
    let mut raw = vec![11.0; 5];
    let mut normalized = raw.clone();
    store.fail_after.store(2, Ordering::Relaxed);
    assert!(
        matrix
            .matvec_scaled_into(2.0, &vec![0.25; 3], 1.0, &mut raw)
            .is_err()
    );
    store.reset();
    store.fail_after.store(2, Ordering::Relaxed);
    assert!(
        WithIntercept::new(&lazy)
            .matvec_scaled_into(2.0, &vec![3.0, 1.0, 1.0, 1.0], 1.0, &mut normalized)
            .is_err()
    );
    assert_eq!(normalized, raw);
    assert_eq!(store.keys.lock().unwrap().len(), 3);
    store.reset();
    store.fail_after.store(2, Ordering::Relaxed);
    let mut out = vec![11.0; 4];
    let mut scratch = vec![0.0; 3];
    assert!(
        WithIntercept::new(&lazy)
            .mat_transpose_vec_scaled_with_workspace(
                2.0,
                &vec![1.0; 5],
                1.0,
                &mut out,
                &mut scratch
            )
            .is_err()
    );
    assert_eq!(out, [11.0; 4]);
    assert_eq!(store.keys.lock().unwrap().len(), 3);
}

#[test]
fn constructor_rejects_wrong_rank_and_scalar_type() {
    let store = Arc::new(MemoryStore::new());
    let rank_one = ArrayBuilder::new(vec![2], vec![2], float64(), 0.0f64)
        .build(store.clone(), "/vector")
        .unwrap();
    assert!(matches!(
        ZarrMatrix::<_, f64>::try_new(rank_one),
        Err(ZarrMatrixError::InvalidRank(1))
    ));
    let wrong_type: Array<_> = ArrayBuilder::new(vec![2, 2], vec![2, 2], float32(), 0.0f32)
        .build(store, "/matrix")
        .unwrap();
    assert!(matches!(
        ZarrMatrix::<_, f64>::try_new(wrong_type),
        Err(ZarrMatrixError::Array(_))
    ));
}

use lazymatrix::{Centering, MatTransposeVec, MatTransposeVecInto, MatVecInto, Scaling};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use zarrs::array::codec::GzipCodec;
use zarrs::storage::byte_range::ByteRangeIterator;
use zarrs::storage::{
    MaybeBytes, MaybeBytesIterator, ReadableStorageTraits, StorageError, StoreKey,
    WritableStorageTraits,
};

struct TrackedStore {
    inner: Arc<MemoryStore>,
    keys: Mutex<Vec<String>>,
    fail_after: AtomicUsize,
    #[cfg(all(feature = "parallel", not(target_family = "wasm")))]
    readers: Mutex<Vec<std::thread::ThreadId>>,
}

impl TrackedStore {
    fn new(inner: Arc<MemoryStore>) -> Self {
        Self {
            inner,
            keys: Mutex::new(Vec::new()),
            fail_after: AtomicUsize::new(usize::MAX),
            #[cfg(all(feature = "parallel", not(target_family = "wasm")))]
            readers: Mutex::new(Vec::new()),
        }
    }

    fn reset(&self) {
        self.keys.lock().unwrap().clear();
        #[cfg(all(feature = "parallel", not(target_family = "wasm")))]
        self.readers.lock().unwrap().clear();
        self.fail_after.store(usize::MAX, Ordering::Relaxed);
    }

    fn record(&self, key: &StoreKey) -> Result<(), StorageError> {
        let mut keys = self.keys.lock().unwrap();
        let index = keys.len();
        keys.push(key.to_string());
        #[cfg(all(feature = "parallel", not(target_family = "wasm")))]
        self.readers
            .lock()
            .unwrap()
            .push(std::thread::current().id());
        if index >= self.fail_after.load(Ordering::Relaxed) {
            return Err(StorageError::Other("injected read failure".into()));
        }
        Ok(())
    }
}

impl ReadableStorageTraits for TrackedStore {
    fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        self.record(key)?;
        self.inner.get(key)
    }
    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        ranges: ByteRangeIterator<'a>,
    ) -> Result<MaybeBytesIterator<'a>, StorageError> {
        self.record(key)?;
        self.inner.get_partial_many(key, ranges)
    }
    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.inner.size_key(key)
    }
    fn supports_get_partial(&self) -> bool {
        self.inner.supports_get_partial()
    }
}

fn tracked(compressed: bool) -> (ZarrMatrix<Array<TrackedStore>>, Arc<TrackedStore>) {
    let inner = Arc::new(MemoryStore::new());
    let mut builder = ArrayBuilder::new(vec![5, 3], vec![2, 2], float64(), 0.0f64);
    if compressed {
        builder.bytes_to_bytes_codecs(vec![Arc::new(GzipCodec::new(5).unwrap())]);
    }
    let array = builder.build(inner.clone(), "/matrix").unwrap();
    array.store_metadata().unwrap();
    let values: Vec<f64> = (1..=15).map(f64::from).collect();
    store_subset(&array, &values).unwrap();
    let store = Arc::new(TrackedStore::new(inner));
    let array = Array::open(store.clone(), "/matrix").unwrap();
    store.reset();
    let matrix = ZarrMatrix::try_new(array).unwrap();
    assert!(store.keys.lock().unwrap().is_empty());
    (matrix, store)
}

fn assert_scans(store: &TrackedStore, matrix: &ZarrMatrix<Array<TrackedStore>>, scans: usize) {
    let expected: Vec<_> = (0..3)
        .flat_map(|row| (0..2).map(move |col| matrix.as_inner().chunk_key(&[row, col]).to_string()))
        .collect();
    assert_eq!(
        *store.keys.lock().unwrap(),
        (0..scans)
            .flat_map(|_| expected.iter().cloned())
            .collect::<Vec<_>>()
    );
}

#[test]
fn normalization_and_products_read_each_chunk_once_per_scan() {
    // For these unsharded bytes/gzip fixtures, one logical chunk retrieval is
    // also one store read. Other codecs may perform several range requests.
    for compressed in [false, true] {
        let (matrix, store) = tracked(compressed);
        for center in [Centering::None, Centering::Mean, Centering::Min] {
            for scale in [
                Scaling::None,
                Scaling::Sd { df: 0 },
                Scaling::Sd { df: 1 },
                Scaling::Range,
                Scaling::L1,
                Scaling::L2,
                Scaling::MaxAbs,
            ] {
                store.reset();
                let lazy =
                    LazyMatrix::new(&matrix, ColumnNormalization::new(center, scale)).unwrap();
                let scans = if center == Centering::None && scale == Scaling::None {
                    0
                } else if matches!(scale, Scaling::Sd { .. })
                    || (center != Centering::None
                        && matches!(scale, Scaling::L1 | Scaling::L2 | Scaling::MaxAbs))
                {
                    2
                } else {
                    1
                };
                assert_scans(&store, &matrix, scans);
                store.reset();
                let y = lazy.matvec(&vec![1.0; 3]).unwrap();
                assert_scans(&store, &matrix, 1);
                store.reset();
                lazy.mat_transpose_vec(&y).unwrap();
                assert_scans(&store, &matrix, 1);
            }
        }
    }
}

#[test]
fn column_overrides_skip_unneeded_chunk_reads() {
    use lazymatrix::{ColumnNormalizationFitError, ColumnNormalizationOverrides};

    let recipe = ColumnNormalization::new(Centering::Mean, Scaling::L2);
    let centers: &[f64] = &[1.0, 2.0, 3.0];
    let scales: &[f64] = &[1.0, 2.0, 3.0];
    for compressed in [false, true] {
        let (matrix, store) = tracked(compressed);
        for (centers, scales, scans) in [
            (None, None, 2),
            (Some(centers), None, 1),
            (None, Some(scales), 1),
            (Some(centers), Some(scales), 0),
        ] {
            store.reset();
            recipe
                .fit_with_overrides(&matrix, ColumnNormalizationOverrides { centers, scales })
                .unwrap();
            assert_scans(&store, &matrix, scans);
        }

        store.reset();
        store.fail_after.store(0, Ordering::Relaxed);
        assert!(matches!(
            recipe.fit_with_overrides(
                &matrix,
                ColumnNormalizationOverrides {
                    centers: Some(centers),
                    scales: None,
                },
            ),
            Err(ColumnNormalizationFitError::Backend(_))
        ));
    }
}

#[test]
fn custom_min_max_uses_one_fitting_scan() {
    use lazymatrix::{MinMaxFitError, MinMaxNormalization};

    let (matrix, store) = tracked(false);
    let base = ColumnNormalization::min_max().fit_apply(&matrix).unwrap();
    store.reset();
    let recipe = MinMaxNormalization::new(-2.0, 2.0).unwrap();
    let custom = recipe.fit_apply(&matrix).unwrap();
    assert_scans(&store, &matrix, 1);
    let rhs = vec![1.0; 3];
    let expected = base.matvec(&rhs).unwrap();
    for (actual, base) in custom.matvec(&rhs).unwrap().into_iter().zip(expected) {
        approx::assert_relative_eq!(actual, 4.0 * base - 6.0, epsilon = 1e-10);
    }
    store.reset();
    store.fail_after.store(0, Ordering::Relaxed);
    assert!(matches!(
        recipe.fit(&matrix),
        Err(MinMaxFitError::Backend(_))
    ));
}

#[test]
fn column_pipelines_share_training_values_and_propagate_stage_failures() {
    for compressed in [false, true] {
        let (matrix, store) = tracked(compressed);
        let recipe = ColumnNormalization::standardize().then(ColumnNormalization::standardize());
        let fitted = recipe.fit(&matrix).unwrap();
        assert_scans(&store, &matrix, 4);
        store.reset();
        let lazy = fitted.view().for_new_samples(&matrix).unwrap();
        assert_scans(&store, &matrix, 0);
        let expected = lazy.matvec(&vec![1.; 3]).unwrap();
        assert_scans(&store, &matrix, 1);
        store.reset();
        let mut output = vec![f64::NAN; 5];
        store.fail_after.store(2, Ordering::Relaxed);
        assert!(lazy.matvec_into(&vec![1.; 3], &mut output).is_err());
        assert_eq!(store.keys.lock().unwrap().len(), 3);
        store.reset();
        lazy.matvec_into(&vec![1.; 3], &mut output).unwrap();
        assert_eq!(output, expected);
        store.reset();
        let mut transpose = vec![f64::NAN; 3];
        store.fail_after.store(2, Ordering::Relaxed);
        assert!(
            lazy.mat_transpose_vec_into(&vec![1.; 5], &mut transpose)
                .is_err()
        );
        assert_eq!(store.keys.lock().unwrap().len(), 3);
        store.reset();
        lazy.mat_transpose_vec_into(&vec![1.; 5], &mut transpose)
            .unwrap();
        assert_scans(&store, &matrix, 1);
        for fail_after in [0, 7, 13, 19] {
            store.reset();
            store.fail_after.store(fail_after, Ordering::Relaxed);
            let error = recipe.fit(&matrix).unwrap_err();
            assert!(error.to_string().contains("injected read failure"));
            assert_eq!(store.keys.lock().unwrap().len(), fail_after + 1);
        }
    }
}

#[test]
fn column_chain_rectangles_traverse_only_intersecting_chunks() {
    use lazymatrix::{
        ColumnNormalizationParams, MatVecScaledInto, MatrixTraversal, NormalizationChainParams,
    };

    for compressed in [false, true] {
        let (matrix, store) = tracked(compressed);
        let columns = 2..3;
        let rows = 3..5;
        let expected_keys: Vec<_> = [1, 2]
            .map(|i| matrix.as_inner().chunk_key(&[i, 1]).to_string())
            .into();
        let mut visited = Vec::new();
        matrix
            .for_each_entry(rows.clone(), columns.clone(), |i, j, value| {
                visited.push((i, j, value));
            })
            .unwrap();
        assert_eq!(visited, [(3, 2, 12.), (4, 2, 15.)]);
        assert_eq!(*store.keys.lock().unwrap(), expected_keys);

        let first = ColumnNormalizationParams::from_parts(
            3,
            Some(vec![f64::NAN, f64::NAN, 3.]),
            Some(vec![f64::NAN, f64::NAN, -2.]),
        );
        let next = ColumnNormalizationParams::from_parts(
            3,
            Some(vec![f64::NAN, f64::NAN, 1.]),
            Some(vec![f64::NAN, f64::NAN, 2.]),
        );
        let lazy =
            LazyMatrix::from_parts(&matrix, NormalizationChainParams::from_parts(first, next));
        let selected = lazy.submatrix(rows, columns);
        store.reset();
        assert_eq!(selected.matvec(&vec![2.]).unwrap(), [-5.5, -7.]);
        assert_eq!(*store.keys.lock().unwrap(), expected_keys);
        store.reset();
        assert_eq!(selected.mat_transpose_vec(&vec![-1., 2.]).unwrap(), [-4.25]);
        assert_eq!(*store.keys.lock().unwrap(), expected_keys);

        store.reset();
        store.fail_after.store(1, Ordering::Relaxed);
        let mut out = vec![99.; 2];
        let error = selected
            .matvec_scaled_into(2., &vec![2.], -1., &mut out)
            .unwrap_err();
        assert!(error.to_string().contains("injected read failure"));
        assert_eq!(out, [99.; 2]);
        assert_eq!(store.keys.lock().unwrap().len(), 2);

        store.reset();
        store.fail_after.store(0, Ordering::Relaxed);
        selected
            .matvec_scaled_into(0., &vec![f64::NAN], 0., &mut out)
            .unwrap();
        assert_eq!(out, [0.; 2]);
        assert!(store.keys.lock().unwrap().is_empty());
    }

    let array = ArrayBuilder::new(vec![3, 3], vec![2, 2], float64(), 7_f64)
        .build(Arc::new(MemoryStore::new()), "/chain-fill")
        .unwrap();
    let matrix = ZarrMatrix::<_, f64>::try_new(array).unwrap();
    let stage = ColumnNormalizationParams::from_parts(3, Some(vec![1.; 3]), Some(vec![2.; 3]));
    let lazy = LazyMatrix::from_parts(
        matrix,
        NormalizationChainParams::from_parts(stage.clone(), stage),
    );
    assert_eq!(
        lazy.submatrix(1..3, 1..3).matvec(&vec![1., 2.]).unwrap(),
        [3.; 2]
    );
}

#[test]
fn quantile_fitting_shares_scans_and_propagates_later_failures() {
    for compressed in [false, true] {
        let (matrix, store) = tracked(compressed);
        let spec = ColumnNormalization::new(
            Centering::Median,
            Scaling::QuantileRange {
                range: QuantileRange::default(),
                unit_variance: false,
            },
        );
        let lazy = LazyMatrix::new(&matrix, spec).unwrap();
        assert_eq!(lazy.normalization().centers().unwrap(), [7.0, 8.0, 9.0]);
        assert_eq!(lazy.normalization().scales().unwrap(), [6.0; 3]);
        assert_scans(&store, &matrix, 3);
        store.reset();
        assert_eq!(matrix.col_medians().unwrap(), [7.0, 8.0, 9.0]);
        assert_scans(&store, &matrix, 2);
        store.reset();
        assert_eq!(
            matrix
                .col_quantile_ranges(QuantileRange::default())
                .unwrap(),
            [6.0; 3]
        );
        assert_scans(&store, &matrix, 3);
        for fail_after in [0, 6, 13] {
            store.reset();
            store.fail_after.store(fail_after, Ordering::Relaxed);
            let error = LazyMatrix::new(&matrix, spec)
                .err()
                .expect("fitting must fail");
            assert!(error.to_string().contains("injected read failure"));
            assert_eq!(store.keys.lock().unwrap().len(), fail_after + 1);
        }
        store.reset();
        assert_eq!(
            LazyMatrix::new(&matrix, spec)
                .unwrap()
                .normalization()
                .scales()
                .unwrap(),
            [6.0; 3]
        );
        assert_scans(&store, &matrix, 3);
    }
}

#[test]
fn quantile_scans_preserve_fill_values_and_ignore_padding() {
    let array = ArrayBuilder::new(vec![3, 1], vec![2, 2], float64(), 8.0_f64)
        .build(Arc::new(MemoryStore::new()), "/quantile-fill")
        .unwrap();
    store_chunk(&array, &[0, 0], &[1.0, f64::NAN, 3.0, f64::NAN]).unwrap();
    let matrix = ZarrMatrix::<_, f64>::try_new(array).unwrap();
    assert_eq!(matrix.col_medians().unwrap(), [3.0]);
    assert_eq!(
        matrix
            .col_quantile_ranges(QuantileRange::default())
            .unwrap(),
        [3.5]
    );
    let lazy = LazyMatrix::new(
        matrix,
        ColumnNormalization::new(Centering::Median, Scaling::L2),
    )
    .unwrap();
    approx::assert_abs_diff_eq!(
        lazy.normalization().scales().unwrap()[0],
        29.0_f64.sqrt(),
        epsilon = 1e-12
    );
}

#[test]
fn read_errors_stop_the_scan_and_output_can_be_reused() {
    let (matrix, store) = tracked(false);
    let lazy = LazyMatrix::from_column_parts(&matrix, Some(vec![2.0; 3]), Some(vec![4.0; 3]));
    let mut forward = vec![f64::NAN; 5];
    let mut transpose = vec![f64::NAN; 3];
    store.fail_after.store(2, Ordering::Relaxed);
    let error = lazy.matvec_into(&vec![1.0; 3], &mut forward).unwrap_err();
    assert!(std::error::Error::source(&error).is_some());
    assert!(error.to_string().contains("injected read failure"));
    assert_eq!(store.keys.lock().unwrap().len(), 3);
    store.reset();
    lazy.matvec_into(&vec![1.0; 3], &mut forward).unwrap();
    assert_eq!(forward, [0.0, 2.25, 4.5, 6.75, 9.0]);
    store.reset();
    store.fail_after.store(2, Ordering::Relaxed);
    assert!(
        lazy.mat_transpose_vec_into(&vec![1.0; 5], &mut transpose)
            .is_err()
    );
    assert_eq!(store.keys.lock().unwrap().len(), 3);
    store.reset();
    lazy.mat_transpose_vec_into(&vec![1.0; 5], &mut transpose)
        .unwrap();
    assert_eq!(transpose, [6.25, 7.5, 8.75]);
    for fail_after in [0, 7] {
        store.reset();
        store.fail_after.store(fail_after, Ordering::Relaxed);
        assert!(
            LazyMatrix::new(
                &matrix,
                ColumnNormalization::new(Centering::Mean, Scaling::Sd { df: 0 })
            )
            .is_err()
        );
        assert_eq!(store.keys.lock().unwrap().len(), fail_after + 1);
    }
}

#[test]
fn corrupt_compressed_chunks_return_decoding_errors() {
    let (matrix, store) = tracked(true);
    let key = matrix.as_inner().chunk_key(&[0, 0]);
    store.inner.set(&key, vec![1, 2, 3].into()).unwrap();
    assert!(matrix.matvec(&vec![1.0; 3]).is_err());
    assert_eq!(store.keys.lock().unwrap().len(), 1);
}

#[test]
fn f32_normalization_and_products_match_known_values() {
    let array = ArrayBuilder::new(vec![2, 1], vec![1, 1], float32(), 0.0_f32)
        .build(Arc::new(MemoryStore::new()), "/f32")
        .unwrap();
    store_subset(&array, &[1.0_f32, 3.0]).unwrap();
    let matrix = ZarrMatrix::<_, f32>::try_new(array).unwrap();
    common::check_column_stats_f32(&matrix);
    common::check_fused_f32(&matrix, |v| v.to_vec());
    let array = ArrayBuilder::new(vec![3, 2], vec![2, 1], float32(), 0.0f32)
        .build(Arc::new(MemoryStore::new()), "/matrix")
        .unwrap();
    store_subset(&array, &[1.0f32, 2.0, 2.0, 4.0, 3.0, 6.0]).unwrap();
    let matrix = ZarrMatrix::<_, f32>::try_new(array).unwrap();
    let lazy = LazyMatrix::new(
        matrix,
        ColumnNormalization::new(Centering::Mean, Scaling::Sd { df: 0 }),
    )
    .unwrap();
    assert_eq!(lazy.normalization().centers().unwrap(), [2.0, 4.0]);
    let root = (1.5f32).sqrt();
    let forward = lazy.matvec(&vec![1.0, 2.0]).unwrap();
    for (got, expected) in forward.into_iter().zip([-3.0 * root, 0.0, 3.0 * root]) {
        approx::assert_abs_diff_eq!(got, expected, epsilon = 1e-6);
    }
    let transpose = lazy.mat_transpose_vec(&vec![1.0, -1.0, 2.0]).unwrap();
    for got in transpose {
        approx::assert_abs_diff_eq!(got, root, epsilon = 1e-6);
    }
}

#[test]
fn edge_padding_is_excluded_and_nan_fill_propagates() {
    use lazymatrix::{MatTransposeVecScaledInto, MatVecScaledInto};
    let array = ArrayBuilder::new(vec![1, 1], vec![2, 2], float64(), f64::NAN)
        .build(Arc::new(MemoryStore::new()), "/matrix")
        .unwrap();
    store_chunk(&array, &[0, 0], &[3.0, f64::NAN, f64::NAN, f64::NAN]).unwrap();
    let matrix = ZarrMatrix::<_, f64>::try_new(array).unwrap();
    assert_eq!(matrix.col_means().unwrap(), [3.0]);
    assert_eq!(matrix.matvec(&vec![2.0]).unwrap(), [6.0]);
    let mut out = vec![f64::NAN];
    matrix
        .matvec_scaled_into(2.0, &vec![2.0], 0.0, &mut out)
        .unwrap();
    assert_eq!(out, [12.0]);
    matrix
        .mat_transpose_vec_scaled_into(2.0, &vec![2.0], 0.0, &mut out)
        .unwrap();
    assert_eq!(out, [12.0]);
    matrix.as_inner().erase_chunk(&[0, 0]).unwrap();
    assert!(matrix.col_means().unwrap()[0].is_nan());
    assert!(matrix.matvec(&vec![0.0]).unwrap()[0].is_nan());
    matrix
        .matvec_scaled_into(1.0, &vec![0.0], 0.0, &mut out)
        .unwrap();
    assert!(out[0].is_nan());
}

#[test]
fn oversized_chunks_fail_before_reading_or_allocating_them() {
    use lazymatrix::{ReadBlock, WeightedColumnSumsInto, WeightedGramInto};
    let array = ArrayBuilder::new(vec![1, 1], vec![u64::MAX, 2], float64(), 0.0f64)
        .build(Arc::new(MemoryStore::new()), "/matrix")
        .unwrap();
    let matrix = ZarrMatrix::<_, f64>::try_new(array).unwrap();
    assert!(matches!(
        matrix.col_means(),
        Err(ZarrMatrixError::SizeOverflow)
    ));
    assert!(matches!(
        matrix.read_block(0..1, 0..1, &mut [0.0]),
        Err(ZarrMatrixError::SizeOverflow)
    ));
    let lazy = LazyMatrix::from_column_parts(&matrix, None, None);
    let view = lazy.submatrix(0..1, 0..1);
    assert!(matches!(
        view.matvec(&vec![1.0]),
        Err(ZarrMatrixError::SizeOverflow)
    ));
    assert!(matches!(
        view.mat_transpose_vec(&vec![1.0]),
        Err(ZarrMatrixError::SizeOverflow)
    ));
    assert!(matches!(
        view.weighted_column_sums_into(&[1.0], &mut [0.0]),
        Err(ZarrMatrixError::SizeOverflow)
    ));
    let mut out = common::GramOutput(vec![vec![0.0]]);
    assert!(matches!(
        view.weighted_gram_into(&[1.0], &mut out),
        Err(ZarrMatrixError::SizeOverflow)
    ));
}

#[test]
fn block_views_borrow_the_buffer_without_borrowing_the_reader() {
    use lazymatrix::ReadBlock;
    let mut buffer = [0.0; 4];
    let block = {
        let (matrix, _) = tracked(false);
        matrix.read_block(0..2, 0..2, &mut buffer).unwrap()
    };
    assert_eq!(block.values(), &[1.0, 2.0, 4.0, 5.0]);
}

#[cfg(feature = "ndarray_all")]
macro_rules! ndarray_suite {
    ($name:ident, $backend:ident) => {
        mod $name {
            use super::*;
            use crate::backend_aliases::$backend as ndarray;
            #[test]
            fn fused_normalization_matches_ndarray_statistics() {
                let (matrix, _) = tracked(false);
                let dense = ndarray::Array2::from_shape_fn((5, 3), |(i, j)| (3 * i + j + 1) as f64);
                for center in [Centering::None, Centering::Mean, Centering::Min] {
                    for scale in [
                        Scaling::None,
                        Scaling::Sd { df: 0 },
                        Scaling::Sd { df: 1 },
                        Scaling::Range,
                        Scaling::L1,
                        Scaling::L2,
                        Scaling::MaxAbs,
                    ] {
                        let spec = ColumnNormalization::new(center, scale);
                        let chunked = LazyMatrix::new(&matrix, spec).unwrap();
                        let resident = LazyMatrix::new(&dense, spec).unwrap();
                        assert_eq!(chunked.normalization().centers().is_some(), resident.normalization().centers().is_some());
                        assert_eq!(chunked.normalization().scales().is_some(), resident.normalization().scales().is_some());
                        common::assert_close(
                            chunked.normalization().centers().unwrap_or(&[]),
                            resident.normalization().centers().unwrap_or(&[]),
                            1e-12,
                        );
                        common::assert_close(
                            chunked.normalization().scales().unwrap_or(&[]),
                            resident.normalization().scales().unwrap_or(&[]),
                            1e-12,
                        );
                    }
                }
            }

            #[test]
            fn ndarray_vectors_and_strided_outputs_work_with_chunked_storage() {
                use ndarray::{Array1, array, s};

                let (matrix, _) = tracked(false);
                let input_storage = array![1.0, -99.0, 2.0, -99.0, 4.0];
                let input = input_storage.slice(s![..;2]);
                let mut output = Array1::from_elem(10, -99.0);
                matrix
                    .matvec_into(&input, &mut output.slice_mut(s![..;-2]))
                    .unwrap();
                assert_eq!(
                    output.slice(s![..;-2]),
                    array![17.0, 38.0, 59.0, 80.0, 101.0]
                );
                assert!(output.slice(s![..;2]).iter().all(|&x| x == -99.0));

                let lazy = LazyMatrix::from_column_parts(matrix, Some(vec![2.0, 3.0, 4.0]), Some(vec![1.0, 2.0, 4.0]));
                lazy.matvec_into(&input.to_owned(), &mut output.slice_mut(s![..;-2]))
                    .unwrap();
                assert_eq!(output.slice(s![..;-2]), array![-3.0, 6.0, 15.0, 24.0, 33.0]);
                assert!(output.slice(s![..;2]).iter().all(|&x| x == -99.0));

                let row_storage = array![1.0, -99.0, 2.0, -99.0, 3.0, -99.0, 4.0, -99.0, 5.0];
                let rows = row_storage.slice(s![..;2]);
                let mut transpose = Array1::from_elem(6, -99.0);
                lazy.mat_transpose_vec_into(&rows, &mut transpose.slice_mut(s![..;-2]))
                    .unwrap();
                assert_eq!(transpose.slice(s![..;-2]), array![105.0, 52.5, 26.25]);
                assert!(transpose.slice(s![..;2]).iter().all(|&x| x == -99.0));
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

#[test]
fn intercept_adds_no_storage_reads_and_forwards_failures() {
    use lazymatrix::WithIntercept;
    let (matrix, store) = tracked(false);
    let lazy = LazyMatrix::from_column_parts(&matrix, Some(vec![2.0; 3]), Some(vec![4.0; 3]));
    let augmented = WithIntercept::new(&lazy);
    assert!(store.keys.lock().unwrap().is_empty());
    let mut forward = vec![f64::NAN; 5];
    augmented
        .matvec_into(&vec![2.0, 1.0, 1.0, 1.0], &mut forward)
        .unwrap();
    assert_eq!(forward, [2.0, 4.25, 6.5, 8.75, 11.0]);
    assert_scans(&store, &matrix, 1);
    store.reset();
    assert_eq!(
        augmented.mat_transpose_vec(&vec![1.0; 5]).unwrap(),
        [5.0, 6.25, 7.5, 8.75]
    );
    assert_scans(&store, &matrix, 1);
    store.reset();
    store.fail_after.store(2, Ordering::Relaxed);
    assert!(
        augmented
            .matvec_into(&vec![2.0, 1.0, 1.0, 1.0], &mut forward)
            .is_err()
    );
    assert_eq!(store.keys.lock().unwrap().len(), 3);
    store.reset();
    store.fail_after.store(2, Ordering::Relaxed);
    let mut transpose = vec![99.0; 4];
    assert!(
        augmented
            .mat_transpose_vec_into(&vec![1.0; 5], &mut transpose)
            .is_err()
    );
    assert_eq!(transpose[0], 99.0);
    assert_eq!(store.keys.lock().unwrap().len(), 3);
    store.reset();
    augmented
        .matvec_into(&vec![2.0, 1.0, 1.0, 1.0], &mut forward)
        .unwrap();
    assert_eq!(forward, [2.0, 4.25, 6.5, 8.75, 11.0]);
}

#[test]
fn eager_conversion_reads_one_scan_and_retries_after_storage_failure() {
    use lazymatrix::{Centering, MatrixOwned, Scaling};
    for compressed in [false, true] {
        let (matrix, store) = tracked(compressed);
        let lazy = LazyMatrix::new(
            &matrix,
            ColumnNormalization::new(Centering::Mean, Scaling::Sd { df: 0 }),
        )
        .unwrap();
        assert_scans(&store, &matrix, 2);
        store.reset();
        let eager = lazy.to_eager::<common::MaterializeOutput>().unwrap();
        assert_scans(&store, &matrix, 1);
        let expected = eager.data().values.clone();
        let mut out = common::MaterializeOutput::zeros(5, 3);
        out.values.fill(99.0);
        store.reset();
        store.fail_after.store(1, Ordering::Relaxed);
        assert!(lazy.to_eager_into(&mut out).is_err());
        assert!(out.values.contains(&99.0));
        assert!(out.values.iter().any(|&value| value != 99.0));
        store.reset();
        let eager = lazy.to_eager_into(&mut out).unwrap();
        assert_eq!(eager.data().values, expected);
        assert_scans(&store, &matrix, 1);
        store.reset();
        let mut wrong = common::MaterializeOutput::zeros(1, 1);
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = lazy.to_eager_into(&mut wrong);
            }))
            .is_err()
        );
        assert!(store.keys.lock().unwrap().is_empty());
    }
}

#[test]
fn eager_conversion_preserves_f32_fill_values_and_excludes_edge_padding() {
    let array = ArrayBuilder::new(vec![3, 2], vec![2, 2], float32(), 5.0_f32)
        .build(Arc::new(MemoryStore::new()), "/matrix")
        .unwrap();
    store_chunk(&array, &[1, 0], &[1.0_f32, 3.0, f32::NAN, f32::NAN]).unwrap();
    let matrix = ZarrMatrix::<_, f32>::try_new(array).unwrap();
    common::check_materialize_f32(&matrix, &[5.0, 5.0, 5.0, 5.0, 1.0, 3.0]);
}

#[test]
fn inner_array_retains_its_concrete_type_and_storage() {
    let matrix: ZarrMatrix<Array<MemoryStore>> = build(
        &common::TestMatrix {
            nrows: 1,
            ncols: 1,
            dense: vec![vec![2.0]],
            triplets: vec![(0, 0, 2.0)],
        },
        [1, 1],
    );
    let storage = matrix.as_inner().storage();
    let array: Array<MemoryStore> = matrix.into_inner();
    assert!(Arc::ptr_eq(&storage, &array.storage()));
    assert_eq!(
        ZarrMatrix::try_new(array)
            .unwrap()
            .matvec(&vec![3.0])
            .unwrap(),
        vec![6.0]
    );
}

#[test]
fn native_array_errors_remain_available_as_sources() {
    use std::error::Error;
    let (matrix, store) = tracked(false);
    store.fail_after.store(0, Ordering::Relaxed);
    let error = matrix.matvec(&vec![1.0; 3]).unwrap_err();
    assert!(error.source().unwrap().is::<zarrs::array::ArrayError>());
    assert!(error.to_string().contains("injected read failure"));
    let native = zarrs::array::ArrayError::InvalidChunkGridIndicesError(vec![9, 9]);
    let converted = ZarrMatrixError::from(native);
    assert!(converted.source().unwrap().is::<zarrs::array::ArrayError>());
}

#[cfg(all(feature = "parallel", not(target_family = "wasm")))]
#[test]
fn overlapped_scans_preserve_selection_fill_edges_and_errors() {
    use lazymatrix::{
        Execution, MatMatInto, MatTransposeMatInto, MatrixOwned, MatrixShape, MatrixTraversal,
        ReadBlock,
    };

    for shard in [false, true] {
        let inner = Arc::new(MemoryStore::new());
        let mut builder = ArrayBuilder::new(vec![1027, 517], vec![128, 256], float64(), 7.0_f64);
        if shard {
            builder.array_to_bytes_codec(compat::sharding_codec([64, 128], true));
        }
        let array = builder.build(inner.clone(), "/overlap").unwrap();
        for i in 0..9 {
            for j in 0..3 {
                if (i + j) % 4 == 2 {
                    continue;
                }
                let mut values = vec![((i + j) % 11) as f64 / 8.; 128 * 256];
                values[0] = 2.;
                if i == 8 || j == 2 {
                    for r in 0..128 {
                        for c in 0..256 {
                            if (i * 128 + r) >= 1027 || (j * 256 + c) >= 517 {
                                values[r * 256 + c] = f64::NAN;
                            }
                        }
                    }
                }
                store_chunk(&array, &[i as u64, j as u64], &values).unwrap();
            }
        }
        array.store_metadata().unwrap();
        let store = Arc::new(TrackedStore::new(inner));
        let array = Array::open(store.clone(), "/overlap").unwrap();
        let matrix = ZarrMatrix::<_, f64>::try_new(array).unwrap();
        let serial = (&matrix).with_execution(Execution::serial());
        let (rows, cols) = (4..1027, 257..517);
        let n = rows.len() * cols.len();
        let expected_keys: Vec<_> = (0..9)
            .flat_map(|i| (1..3).map(move |j| [i, j]))
            .map(|index| matrix.as_inner().chunk_key(&index).to_string())
            .collect();
        let caller = std::thread::current().id();

        let mut expected = vec![0.0; n];
        store.reset();
        serial
            .read_block(rows.clone(), cols.clone(), &mut expected)
            .unwrap();
        assert_eq!(*store.keys.lock().unwrap(), expected_keys);
        assert!(store.readers.lock().unwrap().iter().all(|id| *id == caller));
        assert!(expected.contains(&7.));
        assert!(expected.iter().all(|v| v.is_finite()));

        let mut actual = vec![f64::NAN; n];
        store.reset();
        matrix
            .read_block(rows.clone(), cols.clone(), &mut actual)
            .unwrap();
        assert_eq!(actual, expected);
        assert_eq!(*store.keys.lock().unwrap(), expected_keys);
        {
            let readers = store.readers.lock().unwrap();
            assert_ne!(readers[0], caller);
            assert!(readers.iter().all(|id| *id == readers[0]));
        }

        store.reset();
        store.fail_after.store(2, Ordering::Relaxed);
        actual.fill(-1.);
        let error = matrix
            .read_block(rows.clone(), cols.clone(), &mut actual)
            .unwrap_err();
        assert!(error.to_string().contains("injected read failure"));
        assert!(std::error::Error::source(&error).is_some());
        assert_eq!(*store.keys.lock().unwrap(), expected_keys[..3]);
        store.reset();
        expected.fill(-1.);
        store.fail_after.store(2, Ordering::Relaxed);
        serial
            .read_block(rows.clone(), cols.clone(), &mut expected)
            .unwrap_err();
        assert_eq!(actual, expected);

        store.reset();
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = matrix.for_each_entry(rows.clone(), cols.clone(), |_, _, _| panic!("visitor"));
        }));
        assert!(panic.is_err());
        let reads = store.keys.lock().unwrap().len();
        assert!((1..=2).contains(&reads));
        store.reset();
        matrix.read_block(rows, cols, &mut actual).unwrap();
        assert!(actual.iter().all(|v| v.is_finite() && *v >= 0.));
        assert_eq!(*store.keys.lock().unwrap(), expected_keys);

        // The configured normalization hook must also keep reads on this thread.
        store.reset();
        ColumnNormalization::standardize().fit(&serial).unwrap();
        assert!(store.readers.lock().unwrap().iter().all(|id| *id == caller));

        // More than one response panel, with stored and implicit values in
        // both directions, must retain the serial summation order.
        use common::MaterializeOutput as Dense;
        let mut inputs = Dense::zeros(matrix.ncols(), 19);
        let mut weights = Dense::zeros(matrix.nrows(), 19);
        for (i, value) in inputs
            .values
            .iter_mut()
            .chain(&mut weights.values)
            .enumerate()
        {
            *value = (i % 7) as f64 / 8. - 0.5;
        }
        let mut out = Dense::zeros(matrix.nrows(), 19);
        let mut expected = Dense::zeros(matrix.nrows(), 19);
        matrix.matmat_into(&inputs, &mut out).unwrap();
        serial.matmat_into(&inputs, &mut expected).unwrap();
        assert_eq!(out.values, expected.values);
        let mut out = Dense::zeros(matrix.ncols(), 19);
        let mut expected = Dense::zeros(matrix.ncols(), 19);
        matrix.mat_transpose_mat_into(&weights, &mut out).unwrap();
        serial
            .mat_transpose_mat_into(&weights, &mut expected)
            .unwrap();
        assert_eq!(out.values, expected.values);
    }
}

#[cfg(all(feature = "parallel", not(target_family = "wasm")))]
#[test]
fn oversized_storage_chunks_keep_the_serial_reader() {
    use lazymatrix::MatrixTraversal;

    let inner = Arc::new(MemoryStore::new());
    let array = ArrayBuilder::new(vec![8192, 2048], vec![1024, 2048], float64(), 5.0_f64)
        .array_to_bytes_codec(compat::sharding_codec([128, 128], true))
        .build(inner.clone(), "/oversized")
        .unwrap();
    array.store_metadata().unwrap();
    let store = Arc::new(TrackedStore::new(inner));
    let matrix =
        ZarrMatrix::<_, f64>::try_new(Array::open(store.clone(), "/oversized").unwrap()).unwrap();
    store.reset();
    store.fail_after.store(0, Ordering::Relaxed);
    let error = matrix
        .for_each_entry(0..8192, 0..2048, |_, _, _| unreachable!())
        .unwrap_err();
    assert!(error.to_string().contains("injected read failure"));
    assert_eq!(
        *store.readers.lock().unwrap(),
        [std::thread::current().id()]
    );
}

#[test]
fn buffered_matrix_forwards_fitting_and_streams_products() {
    use lazymatrix::{BufferedMatrix, Centering, Scaling};
    let (reader, store) = tracked(false);
    let spec = ColumnNormalization::new(Centering::Mean, Scaling::L2);
    let direct = LazyMatrix::new(&reader, spec).unwrap();
    // A block-by-block fit would decode each chunk for every cell.
    store.reset();
    let buffered = LazyMatrix::new(BufferedMatrix::new(&reader, [1, 1]), spec).unwrap();
    assert_scans(&store, &reader, 2);
    assert_eq!(
        direct.normalization().centers(),
        buffered.normalization().centers()
    );
    assert_eq!(
        direct.normalization().scales(),
        buffered.normalization().scales()
    );
    let x = vec![1., 2., 3.];
    common::assert_close(
        &direct.matvec(&x).unwrap(),
        &buffered.matvec(&x).unwrap(),
        1e-12,
    );
}

#[test]
fn access_hint_aligns_scans_to_storage_chunks_without_reading_data() {
    use lazymatrix::{BlockAccess, BufferedMatrix, ReadBlock};
    for compressed in [false, true] {
        let (matrix, store) = tracked(compressed);
        let Some(BlockAccess::Chunked(shape)) = matrix.block_access() else {
            panic!("expected a regular chunk grid");
        };
        assert_eq!(shape, [2, 2]);
        assert!(store.keys.lock().unwrap().is_empty());
        let _ = BufferedMatrix::new(&matrix, shape)
            .scan(|_, _, _| std::ops::ControlFlow::<()>::Continue(()))
            .unwrap();
        assert_scans(&store, &matrix, 1);
    }
}
