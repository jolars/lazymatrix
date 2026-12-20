#![cfg(feature = "ndarray_all")]
//! Verification of ndarray arrays and strided views against the dense oracle.

#[path = "common/backend_aliases.rs"]
mod backend_aliases;

#[path = "common/runner.rs"]
mod common;

#[cfg(any(feature = "ndarray_v0_15", feature = "ndarray_v0_16"))]
macro_rules! no_extra_tests {
    () => {};
}

#[cfg(feature = "ndarray_v0_17")]
macro_rules! mmap_tests {
    () => {
        #[test]
        fn memory_mapped_npy_views_borrow_and_match_owned_arrays() {
            use ndarray_npy::{ViewNpyExt, WriteNpyExt};
            let tm = common::random_matrix(91, 7, 5, 0.6);
            for build in [build, build_fortran] {
                common::run_submatrix_suite(build, |v| Array1::from_vec(v.to_vec()));
                let array = build(&tm);
                let mut file = tempfile::tempfile().unwrap();
                array.write_npy(&mut file).unwrap();
                // This private file is never modified while its mapping exists.
                let mapping = unsafe { memmap2::Mmap::map(&file).unwrap() };
                let view = ArrayView2::<f64>::view_npy(&mapping).unwrap();
                let start = mapping.as_ptr() as usize;
                let data = view.as_ptr() as usize;
                assert!(
                    data >= start && data + view.len() * size_of::<f64>() <= start + mapping.len()
                );
                assert_eq!(view.strides(), array.strides());
                check_matrix_view(view);
            }
        }
    };
}

macro_rules! backend_suite {
    ($name:ident, $backend:ident, $extra:ident) => {
        mod $name {
            use crate::backend_aliases::$backend as ndarray;
            use crate::common;
            use common::{TestMatrix, assert_close, dense_matvec, dense_tmatvec, materialize};
            use lazymatrix::{
                Centering, ColumnStats, DotProduct, DotSlice, ElemDivAssign, L2Norm, LazyMatrix,
                MatTransposeVec, MatTransposeVecInto, MatVec, MatVecInto, ColumnNormalization, ScaleAssign,
                ScaledAddAssign, ScaledSubSlice, Scaling, SubScalarAssign, SumEntries, VectorView,
                VectorViewMut,
            };
            use ndarray::{Array1, Array2, ArrayView2, ShapeBuilder, array, s};

            fn build(tm: &TestMatrix) -> Array2<f64> {
                Array2::from_shape_fn((tm.nrows, tm.ncols), |(i, j)| tm.dense[i][j])
            }

            fn build_fortran(tm: &TestMatrix) -> Array2<f64> {
                Array2::from_shape_fn((tm.nrows, tm.ncols).f(), |(i, j)| tm.dense[i][j])
            }

            #[cfg(feature = "parallel")]
            #[test]
            fn parallel_weighted_columns_match_serial() {
                let matrix = Array2::from_shape_fn((4096, 73), |(i, j)| ((i + j) % 17) as f64);
                common::check_parallel_weighted_columns(&matrix);
                common::check_parallel_weighted_sums(&matrix);
            }

            #[cfg(feature = "parallel")]
            #[test]
            fn parallel_column_fit() {
                let tm = common::random_matrix(321, 13, 11, 0.3);
                common::check_parallel_column_fit(&build(&tm).slice(s![..;-2, ..;-2]));
                common::check_parallel_column_fit(&Array2::zeros((0, 4)));
                common::check_parallel_column_fit(&Array2::zeros((4, 0)));
                let large = Array2::from_shape_fn((4096, 64), |(i, j)| ((i + j) % 17) as f64);
                common::check_large_column_fit(&large.slice(s![..;-1, ..;-1]));
                common::check_large_row_fit(&large.slice(s![..;-1, ..;-1]));
                let column_major = Array2::from_shape_fn((4096, 64).f(), |(i, j)| large[(i, j)]);
                common::check_large_row_fit(&column_major);
            }

            #[cfg(feature = "parallel")]
            #[test]
            fn parallel_dense_indexed_column_stats_match_serial() {
                let matrix = Array2::from_shape_fn((4096, 129), |(i, j)| {
                    1e12 + ((i + j) % 17) as f64
                });
                let rows: Vec<_> = (0..matrix.nrows()).filter(|i| i % 4 != 1).collect();
                let view = lazymatrix::IndexedRows::new(matrix.slice(s![..;-1, ..;-1]), &rows);
                common::check_parallel_row_storage_stats(&view);
            }

            #[cfg(feature = "parallel")]
            #[test]
            fn parallel_row_major_products_match_serial() {
                use lazymatrix::{Execution, MatVecScaledInto, MatrixShape};

                let (n, p) = (4099, 129);
                let x = Array2::from_shape_fn((n, p), |(i, j)| 1e9 + ((i + 3*j) % 17) as f64 / 8.0);
                let input = Array1::from_shape_fn(p, |j| (j % 7) as f64 - 2.0);
                let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
                pool.install(|| {
                    for (centers, scales) in [
                        (None, None),
                        (Some(vec![1e9; p]), None),
                        (Some(vec![1e9; p]), Some(vec![-2.0; p])),
                    ] {
                        let parallel = LazyMatrix::from_column_parts(&x, centers, scales);
                        let serial = (&parallel).with_execution(Execution::serial());
                        let reference = serial.matvec(&input).unwrap();
                        let result = parallel.matvec(&input).unwrap();
                        assert_close(result.as_slice().unwrap(), reference.as_slice().unwrap(), 1e-10);
                        for (alpha, beta) in [(0.0, 0.0), (2.0, 0.0), (2.0, -0.5)] {
                            let initial = if beta == 0.0 { f64::NAN } else { 2.0 };
                            let mut result = Array1::from_elem(n, initial);
                            let mut reference = result.clone();
                            parallel.matvec_scaled_into(alpha, &input, beta, &mut result).unwrap();
                            serial.matvec_scaled_into(alpha, &input, beta, &mut reference).unwrap();
                            assert_close(result.as_slice().unwrap(), reference.as_slice().unwrap(), 1e-10);
                        }
                    }
                });
            }

            #[cfg(feature = "parallel")]
            #[test]
            fn parallel_dense_products_with_strides_match_serial() {
                use lazymatrix::{Execution, MatTransposeVecScaledInto, MatVecScaledInto, MatrixShape};

                let (n, p) = (2053, 137);
                let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
                pool.install(|| {
                    for column_major in [false, true] {
                        let parent = Array2::from_shape_fn((2 * n, 2 * p).set_f(column_major), |(i, j)| {
                            1e9 + ((i + 3 * j) % 17) as f64 / 8.0
                        });
                        let regular = parent.slice(s![0..n, 0..p]);
                        let stepped = parent.slice(s![..;-2, 1..;2]);
                        for view in [regular, stepped] {
                            for (centers, scales) in [
                                (None, None),
                                (Some(vec![1e9; p]), None),
                                (Some(vec![1e9; p]), Some(vec![-2.0; p])),
                            ] {
                                let matrix = LazyMatrix::from_column_parts(view, centers, scales);
                                let serial = (&matrix).with_execution(Execution::serial());
                                for (alpha, beta) in [(0.0, -0.5), (1.0, 0.0), (-0.5, 2.0)] {
                                    let initial = if beta == 0.0 { f64::NAN } else { 3.0 };
                                    for transpose in [false, true] {
                                        let (input, output) = if transpose { (n, p) } else { (p, n) };
                                        let x = Array1::from_shape_fn(2 * input, |i| (i % 7) as f64 / 8.0 - 0.25);
                                        let x = x.slice(s![..;-2]);
                                        let mut out = Array1::from_elem(2 * output, 99.0);
                                        out.slice_mut(s![1..;-2]).fill(initial);
                                        let mut expected = out.clone();
                                        if transpose {
                                            matrix.mat_transpose_vec_scaled_into(alpha, &x, beta, &mut out.slice_mut(s![1..;-2])).unwrap();
                                            serial.mat_transpose_vec_scaled_into(alpha, &x, beta, &mut expected.slice_mut(s![1..;-2])).unwrap();
                                        } else {
                                            matrix.matvec_scaled_into(alpha, &x, beta, &mut out.slice_mut(s![1..;-2])).unwrap();
                                            serial.matvec_scaled_into(alpha, &x, beta, &mut expected.slice_mut(s![1..;-2])).unwrap();
                                        }
                                        assert_eq!(out, expected);
                                    }
                                }
                            }
                        }
                    }
                });
            }

            #[cfg(feature = "parallel")]
            #[test]
            fn parallel_centered_batches_match_serial() {
                let matrix = Array2::from_shape_fn((1035, 139), |(i, j)| 1e12 + ((i + j) % 17) as f64 / 8.0);
                let view = matrix.slice(s![1..1034, 1..138;-1]);
                common::batched::check_parallel_batches(&view, Some(1e12), true);
            }

            #[cfg(feature = "parallel")]
            #[test]
            fn parallel_uncentered_batches_match_serial() {
                let matrix = Array2::from_shape_fn((771, 523), |(i, j)| ((i + j) % 17) as f64 / 8.0);
                let view = matrix.slice(s![1..770, 1..522;-1]);
                common::batched::check_parallel_batches(&view, None, false);
            }

            #[test]
            fn batched_products() {
                use lazymatrix::{MatMat, MatrixRead};
                common::batched::run_batched_suite(build);
                common::batched::run_batched_suite(build_fortran);
                let panels = common::random_matrix(74, 131, 129, 0.05);
                common::batched::check_batched(&build(&panels), &panels.dense);
                let tm = common::random_matrix(73, 7, 3, 0.5);
                let matrix = build(&tm);
                common::batched::check_batched(&matrix.view(), &tm.dense);
                common::batched::check_batched(&matrix.t(), &(0..3).map(|j| (0..7).map(|i| tm.dense[i][j]).collect()).collect::<Vec<_>>());
                let lazy = LazyMatrix::from_column_parts(&matrix, Some(vec![1.; 3]), Some(vec![-2.; 3]));
                let eager = lazy.to_eager::<Array2<f64>>().unwrap();
                common::batched::check_batched(&eager, &common::materialize(&tm.dense, lazy.normalization().centers(), lazy.normalization().scales()));
                let rhs = Array2::from_shape_fn((3, 2), |(i, j)| (i + j) as f64);
                let native: Array2<f64> = lazy.matmat(&rhs.view()).unwrap();
                let independent: common::MaterializeOutput = lazy.matmat(&rhs.view()).unwrap();
                for i in 0..7 { for j in 0..2 { assert_eq!(native[(i, j)], independent.get(i, j)); } }
                let dense = Array2::from_shape_fn((6, 6), |(i, j)| 1e12 + (i * 6 + j) as f64);
                let raw = dense.slice(s![..;-2, ..;3]);
                let values: Vec<Vec<_>> = (0..3).map(|i| (0..2).map(|j| raw[(i, j)] - 1e12).collect()).collect();
                let centered = LazyMatrix::from_column_parts(raw, Some(vec![1e12; 2]), None);
                common::batched::check_batched(&centered, &values);
                let serial = lazymatrix::WithExecution::new(&centered, lazymatrix::Execution::serial());
                common::batched::check_batched(&serial, &values);
                let rhs = Array2::from_shape_fn((4, 4), |(i, j)| (i + j) as f64);
                let input = rhs.slice(s![..;-2, ..;2]);
                let expected: Array2<f64> = centered.matmat(&input).unwrap();
                let mut storage = Array2::from_elem((6, 4), 99.);
                lazymatrix::MatMatInto::matmat_into(&centered, &input, &mut storage.slice_mut(s![..;2, ..;2])).unwrap();
                for i in 0..6 { for j in 0..4 {
                    assert_eq!(storage[(i, j)], if i % 2 == 0 && j % 2 == 0 { expected[(i/2, j/2)] } else { 99. });
                } }
                let view = lazymatrix::Transpose::new(&centered);
                storage.fill(99.);
                lazymatrix::MatTransposeMatInto::mat_transpose_mat_into(&view, &input, &mut storage.slice_mut(s![..;2, ..;2])).unwrap();
                for i in 0..6 { for j in 0..4 {
                    assert_eq!(storage[(i, j)], if i % 2 == 0 && j % 2 == 0 { expected[(i/2, j/2)] } else { 99. });
                } }
                let rhs = Array2::from_shape_fn((6, 4), |(i, j)| (i + j) as f64);
                let input = rhs.slice(s![..;-2, ..;2]);
                let expected: Array2<f64> = lazymatrix::MatTransposeMat::mat_transpose_mat(&centered, &input).unwrap();
                let mut storage = Array2::from_elem((4, 4), 99.);
                lazymatrix::MatMatInto::matmat_into(&view, &input, &mut storage.slice_mut(s![..;-2, ..;2])).unwrap();
                for i in 0..4 { for j in 0..4 {
                    assert_eq!(storage[(i, j)], if i % 2 == 1 && j % 2 == 0 { expected[((3-i)/2, j/2)] } else { 99. });
                } }
                common::batched::check_batched_f32(&Array2::from_elem((2, 1), 1e38_f32), |v| Array1::from_vec(v.to_vec()));
            }

            #[test]
            fn row_and_chain_batches_support_strided_inputs_and_outputs() {
                use lazymatrix::{MatMat, MatMatInto, MatTransposeMat, MatTransposeMatInto, MatrixShape, RowNormalization};
                fn check<O: MatrixShape + MatMatInto<f64> + MatTransposeMatInto<f64>>(op: &O) {
                    for transpose in [false, true] {
                        let (input, output) = if transpose { (op.nrows(), op.ncols()) } else { (op.ncols(), op.nrows()) };
                        let storage = Array2::from_shape_fn((2 * input, 34), |(i, j)| (i + j) as f64);
                        let rhs = storage.slice(s![..;-2, ..;2]);
                        let expected: Array2<f64> = if transpose { op.mat_transpose_mat(&rhs).unwrap() } else { op.matmat(&rhs).unwrap() };
                        let mut out = Array2::from_elem((2 * output, 34), 99.);
                        if transpose { op.mat_transpose_mat_into(&rhs, &mut out.slice_mut(s![..;-2, ..;2])).unwrap(); }
                        else { op.matmat_into(&rhs, &mut out.slice_mut(s![..;-2, ..;2])).unwrap(); }
                        for i in 0..2 * output { for j in 0..34 {
                            assert_eq!(out[(i, j)], if i % 2 == 1 && j % 2 == 0 { expected[((2 * output - 1 - i) / 2, j / 2)] } else { 99. });
                        } }
                    }
                }
                let source = Array2::from_shape_fn((6, 6), |(i, j)| 1e12 + (i * i + i * j + j) as f64);
                let view = source.slice(s![..;-2, ..;3]);
                check(&RowNormalization::standardize().fit_apply(view).unwrap());
                check(&RowNormalization::standardize().then(ColumnNormalization::standardize()).fit_apply(view).unwrap());
            }

            #[test]
            fn row_and_chain_weighted_products_support_strided_views() {
                use lazymatrix::{RowNormalization, WeightedGramInto, WeightedColumnSumsInto};
                fn check<O: WeightedGramInto<f64> + WeightedColumnSumsInto<f64>>(op: &O) {
                    let weights = Array1::from_shape_fn(2 * op.nrows(), |i| i as f64 / 4. - 1.);
                    let weights = weights.slice(s![..;-2]);
                    let p = op.ncols();
                    let mut expected = Array2::zeros((p, p));
                    let mut expected_sums = Array1::zeros(p);
                    op.weighted_gram_into(&weights.to_owned(), &mut expected).unwrap();
                    op.weighted_column_sums_into(&weights.to_owned(), &mut expected_sums).unwrap();
                    let mut out = Array2::from_elem((2 * p, 2 * p), 99.);
                    let mut sums = Array1::from_elem(2 * p, 99.);
                    op.weighted_gram_into(&weights, &mut out.slice_mut(s![..;-2, ..;2])).unwrap();
                    op.weighted_column_sums_into(&weights, &mut sums.slice_mut(s![..;-2])).unwrap();
                    for i in 0..2 * p {
                        assert_eq!(sums[i], if i % 2 == 1 { expected_sums[(2 * p - 1 - i) / 2] } else { 99. });
                        for j in 0..2 * p {
                            assert_eq!(out[(i, j)], if i % 2 == 1 && j % 2 == 0 { expected[((2 * p - 1 - i) / 2, j / 2)] } else { 99. });
                        }
                    }
                }
                let source = Array2::from_shape_fn((6, 6), |(i, j)| 1e12 + (i * i + i * j + j) as f64);
                let view = source.slice(s![..;-2, ..;3]);
                check(&RowNormalization::standardize().fit_apply(view).unwrap());
                check(&RowNormalization::standardize().then(ColumnNormalization::standardize()).fit_apply(view).unwrap());
                check(&ColumnNormalization::standardize().then(ColumnNormalization::min_max()).fit_apply(view).unwrap());
            }

            #[test]
            fn fused_weighted_column_summaries_support_strided_outputs() {
                let source = array![[1., 3.], [4., 1.], [2., 0.]];
                let matrix = LazyMatrix::from_column_parts(&source, Some(vec![1., 1.]), None);
                let weights = array![1., f64::NAN, -2., f64::NAN, 4.];
                let mut sums = Array1::from_elem(4, 99.);
                let mut squares = Array1::from_elem(4, 99.);
                matrix.weighted_column_sums_and_squared_norms_into(
                    &weights.slice(s![..;-2]),
                    &mut sums.slice_mut(s![..;-2]),
                    &mut squares.slice_mut(s![..;2]),
                ).unwrap();
                assert_eq!(sums, array![99., 7., 99., -5.]);
                assert_eq!(squares, array![-17., 99., 17., 99.]);
            }

            #[test]
            fn indexed_column_selection_products() {
                common::run_column_selection_suite(build, |v| Array1::from_vec(v.to_vec()));
                common::run_column_selection_suite(build_fortran, |v| Array1::from_vec(v.to_vec()));

                let values = array![[1_f32, 99., 2.], [3., 99., 0.], [2., 99., 1.]];
                let op = LazyMatrix::from_column_parts(
                    values.slice(s![..;-1, ..]),
                    Some(vec![1., 0., 2.]),
                    Some(vec![2., 1., -1.]),
                );
                let view = op.select_columns(&[2, 0]);
                let input = array![1., f32::NAN, 4.];
                let mut output = Array1::from_elem(6, 99.);
                view.matvec_into(&input.slice(s![..;-2]), &mut output.slice_mut(s![..;2])).unwrap();
                assert_eq!(output, array![4.5, 99., 9., 99., 0., 99.]);
                let mut transposed = Array1::from_elem(3, 99.);
                view.mat_transpose_vec_into(&output.slice(s![..;2]), &mut transposed.slice_mut(s![..;-2])).unwrap();
                assert_eq!(transposed, array![11.25, 99., 22.5]);
            }

            #[test]
            fn eager_conversion_supports_strided_outputs_and_fortran_allocation_reuse() {
                use lazymatrix::{WeightedGramInto, WeightedColumnSumsInto, WithIntercept};
                let dense = array![[1.0, 2.0], [3.0, 4.0]];
                let lazy = LazyMatrix::from_column_parts(&dense, Some(vec![1.0, 2.0]), None);
                let mut storage = Array2::from_elem((4, 4), 99.0);
                {
                    let mut view = storage.slice_mut(s![..;2, ..;2]);
                    let eager = lazy.to_eager_into(&mut view).unwrap();
                    assert_eq!(eager.matvec(&array![1.0, 1.0]).unwrap().to_vec(), [0.0, 4.0]);
                    let mut gram = Array2::zeros((2, 2));
                    eager.weighted_gram_into(&[1.0, 1.0], &mut gram).unwrap();
                    assert!(gram.iter().all(|&value| value == 4.0));
                    let mut sums = vec![0.0; 2];
                    eager.weighted_column_sums_into(&[1.0, 1.0], &mut sums).unwrap();
                    assert_eq!(sums, [2.0, 2.0]);
                    let augmented = WithIntercept::new(&eager);
                    let mut gram = Array2::zeros((3, 3));
                    augmented.weighted_gram_into(&[1.0, 1.0], &mut gram).unwrap();
                    assert_eq!(gram[(0, 0)], 2.0);
                    assert_eq!(gram[(0, 1)], 2.0);
                }
                assert_eq!(storage[(1, 1)], 99.0);
                let dense = Array2::from_shape_fn((2, 2).f(), |(i, j)| (2 * i + j) as f32);
                let pointer = dense.as_ptr();
                let strides = dense.strides().to_vec();
                let eager = LazyMatrix::from_column_parts(dense, Some(vec![1.0, 1.0]), None).into_eager();
                assert_eq!(eager.data().as_ptr(), pointer);
                assert_eq!(eager.data().strides(), strides);
                common::check_materialize_f32(eager.data(), &[-1.0, 0.0, 1.0, 2.0]);
            }

            #[test]
            fn contiguous_chain_conversion_preserves_stage_order() {
                use lazymatrix::{ColumnNormalizationParams, FittedRowNormalization,
                    NormalizationChainParams, RowNormalization, RowNormalizationParams};
                macro_rules! check {
                    ($ty:ty, $len:expr) => {{
                        let (nrows, ncols) = ($len, 96 - $len);
                        let rows = RowNormalizationParams::from_parts(
                            nrows, Some((0..nrows).map(|i| i as $ty - 2.).collect()), Some(vec![-3.; nrows]),
                        );
                        let columns = ColumnNormalizationParams::from_parts(
                            ncols, Some((0..ncols).map(|j| j as $ty / 7.).collect()), None,
                        );
                        let last = RowNormalizationParams::from_parts(nrows, None, Some(vec![5.; nrows]));
                        let chain = NormalizationChainParams::from_parts(
                            FittedRowNormalization::from_parts(RowNormalization::standardize(), rows.view()),
                            NormalizationChainParams::from_parts(columns,
                                FittedRowNormalization::from_parts(RowNormalization::default(), last)),
                        );
                        for fortran in [false, true] {
                            let shape = (nrows, ncols).set_f(fortran);
                            let mut data = Array2::from_shape_fn(shape, |(i, j)| match (i, j) {
                                (0, 0) => <$ty>::INFINITY,
                                (i, j) if i + 1 == nrows && j + 1 == ncols => <$ty>::NAN,
                                _ => (i * ncols + j) as $ty / 11.,
                            });
                            let expected = Array2::from_shape_fn(shape, |(i, j)| {
                                ((data[(i, j)] - (i as $ty - 2.)) / -3. - j as $ty / 7.) / 5.
                            });
                            let mut out = Array2::zeros(shape);
                            chain.view().apply_frozen(&data).to_eager_into(&mut out).unwrap();
                            chain.view().apply_frozen(&mut data).into_eager();
                            for actual in [&out, &data] {
                                for (&got, &want) in actual.iter().zip(&expected) {
                                    assert!(got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()));
                                }
                            }
                        }
                    }};
                }
                for len in [31, 32, 33, 63, 64, 65] {
                    check!(f32, len);
                    check!(f64, len);
                }
            }

            #[test]
            fn row_and_chain_eager_conversion_preserves_strided_views() {
                use lazymatrix::{ColumnNormalizationParams, FittedRowNormalization,
                    NormalizationChainParams, RowNormalization, RowNormalizationParams};
                let mut storage = Array2::from_shape_fn((4, 6), |(i, j)| (i * 6 + j) as f64);
                let original = storage.clone();
                let rows = RowNormalizationParams::from_parts(2, Some(vec![1., 2.]), Some(vec![-2., 4.]));
                let columns = ColumnNormalizationParams::from_parts(3, Some(vec![3.; 3]), Some(vec![-4.; 3]));
                let chain = NormalizationChainParams::from_parts(
                    FittedRowNormalization::from_parts(RowNormalization::standardize(), rows.view()), columns,
                );
                let view = storage.slice_mut(s![..;2, ..;-2]);
                let expected = chain.view().apply_frozen(&view).to_eager::<Array2<f64>>().unwrap();
                let pointer = view.as_ptr();
                let strides = view.strides().to_vec();
                let eager = chain.view().apply_frozen(view).into_eager();
                assert_eq!(eager.data().as_ptr(), pointer);
                assert_eq!(eager.data().strides(), strides);
                assert_eq!(eager.data(), expected.data());
                for i in 0..4 {
                    for j in 0..6 {
                        if i % 2 == 1 || j % 2 == 0 {
                            assert_eq!(storage[(i, j)], original[(i, j)]);
                        }
                    }
                }
                let source = storage.slice(s![..;2, ..;-2]);
                let row = rows.view().apply_frozen(source);
                let expected = row.to_eager::<Array2<f64>>().unwrap();
                let mut destination = Array2::from_elem((4, 6), 99.);
                let mut output = destination.slice_mut(s![..;2, ..;-2]);
                let borrowed = row.to_eager_into(&mut output).unwrap();
                assert_eq!(borrowed.data().view(), expected.data().view());
                let in_place = rows.view().apply_frozen(output).into_eager();
                let expected = rows.view().apply_frozen(expected.data()).to_eager::<Array2<f64>>().unwrap();
                assert_eq!(in_place.data(), expected.data());
                for i in 0..4 {
                    for j in 0..6 {
                        if i % 2 == 1 || j % 2 == 0 {
                            assert_eq!(destination[(i, j)], 99.);
                        }
                    }
                }
            }

            #[test]
            fn intercept_accepts_strided_vectors_and_outputs() {
                use lazymatrix::{WithIntercept, WeightedGramInto, WeightedColumnSumsInto, MatVecScaledInto, MatTransposeVecScaledInto};
                let storage = Array2::from_shape_fn((6, 4), |(i, j)| (i + j) as f64);
                let matrix = storage.slice(s![..;2, ..;2]);
                let lazy = LazyMatrix::from_column_parts(matrix, Some(vec![1.0, 2.0]), Some(vec![2.0, -1.0]));
                let augmented = WithIntercept::new(&lazy);
                let input = array![2.0, 99.0, 3.0, 99.0, -1.0, 99.0];
                let x = input.slice(s![..;2]);
                let mut output = Array1::from_elem(6, 99.0);
                augmented.matvec_into(&x, &mut output.slice_mut(s![..;2])).unwrap();
                assert_close(&output.slice(s![..;2]).to_vec(), &augmented.matvec(&x.to_owned()).unwrap().to_vec(), 1e-10);
                assert!(output.slice(s![1..;2]).iter().all(|&x| x == 99.0));
                augmented.mat_transpose_vec_into(&x, &mut output.slice_mut(s![..;-2])).unwrap();
                assert_close(&output.slice(s![..;-2]).to_vec(), &augmented.mat_transpose_vec(&x.to_owned()).unwrap().to_vec(), 1e-10);
                output.fill(99.0);
                let expected = augmented.matvec(&x.to_owned()).unwrap();
                augmented.matvec_scaled_into(2.0, &x, -1.0, &mut output.slice_mut(s![..;2])).unwrap();
                assert_close(&output.slice(s![..;2]).to_vec(), &expected.mapv(|v| 2.0 * v - 99.0).to_vec(), 1e-10);
                assert!(output.slice(s![1..;2]).iter().all(|&v| v == 99.0));
                let mut scratch = Array1::zeros(2);
                output.fill(99.0);
                augmented.matvec_scaled_with_workspace(2.0, &x, -1.0, &mut output.slice_mut(s![..;2]), &mut scratch).unwrap();
                assert_close(&output.slice(s![..;2]).to_vec(), &expected.mapv(|v| 2.0 * v - 99.0).to_vec(), 1e-10);
                assert!(output.slice(s![1..;2]).iter().all(|&v| v == 99.0));
                output.fill(99.0);
                let expected = augmented.mat_transpose_vec(&x.to_owned()).unwrap();
                augmented.mat_transpose_vec_scaled_with_workspace(2.0, &x, -1.0, &mut output.slice_mut(s![..;-2]), &mut scratch).unwrap();
                assert_close(&output.slice(s![..;-2]).to_vec(), &expected.mapv(|v| 2.0 * v - 99.0).to_vec(), 1e-10);
                output.fill(99.0);
                augmented.mat_transpose_vec_scaled_into(1.0, &x, 0.0, &mut output.slice_mut(s![..;-2])).unwrap();
                let mut sums = Array1::from_elem(6, 99.0);
                augmented.weighted_column_sums_into(&x, &mut sums.slice_mut(s![..;-2])).unwrap();
                assert_close(&sums.slice(s![..;-2]).to_vec(), &output.slice(s![..;-2]).to_vec(), 1e-10);
                assert!(sums.slice(s![..;2]).iter().all(|&x| x == 99.0));
                let mut gram = Array2::from_elem((6, 6), 99.0);
                augmented.weighted_gram_into(&x, &mut gram.slice_mut(s![..;-2, ..;2])).unwrap();
                let actual = common::GramOutput(gram.slice(s![..;-2, ..;2]).rows().into_iter().map(|r| r.to_vec()).collect());
                let dense: Vec<_> = matrix.rows().into_iter().map(|r| r.to_vec()).collect();
                let normalized: Vec<Vec<_>> = materialize(&dense, lazy.normalization().centers(), lazy.normalization().scales()).iter().map(|r| std::iter::once(1.0).chain(r.iter().copied()).collect()).collect();
                common::assert_gram(&actual, &normalized, &x.to_vec());
                assert!(gram.slice(s![..;2, ..]).iter().all(|&x| x == 99.0));
                assert!(gram.slice(s![.., 1..;2]).iter().all(|&x| x == 99.0));
                let small = array![[1.0_f32], [3.0]];
                let small = WithIntercept::new(LazyMatrix::from_column_parts(small, Some(vec![1.0_f32]), None));
                let mut gram = Array2::zeros((2, 2));
                small.weighted_gram_into(&[2.0_f32, -1.0], &mut gram).unwrap();
                assert_eq!(gram, array![[1.0, -2.0], [-2.0, -4.0]]);
                assert_eq!(small.matvec(&array![2.0, 3.0]).unwrap(), array![2.0, 8.0]);
            }

            #[test]
            fn row_fit_panels_preserve_order() {
                use lazymatrix::{Centering, RowNormalization, RowStats, Scaling};
                macro_rules! check {
                    ($scalar:ty, $offset:expr) => {{
                        let rows = Array2::from_shape_fn((1025, 33), |(i, j)| match i % 7 {
                            0 => 0.1 as $scalar,
                            1 => <$scalar>::MAX,
                            2 => -0.0,
                            3 => <$scalar>::INFINITY,
                            4 => if j == 0 { <$scalar>::NAN } else { 1.0 },
                            5 => if j % 2 == 0 { -2.0 } else { 3.0 },
                            _ => $offset + ((i + j) % 11) as $scalar,
                        });
                        let columns = Array2::from_shape_fn(rows.dim().f(), |index| rows[index]);
                        for spec in [
                            RowNormalization::new(Centering::Mean, Scaling::None),
                            RowNormalization::new(Centering::None, Scaling::Sd { df: 0 }),
                            RowNormalization::standardize(),
                            RowNormalization::new(Centering::Mean, Scaling::Sd { df: 1 }),
                        ] {
                            let expected = rows.row_normalization_stats(spec).unwrap();
                            let actual = columns.row_normalization_stats(spec).unwrap();
                            for (a, e) in [(actual.0, expected.0), (actual.1, expected.1)] {
                                assert_eq!(a.is_some(), e.is_some());
                                if let (Some(a), Some(e)) = (a, e) {
                                    assert_eq!(a.len(), e.len());
                                    for (a, e) in a.into_iter().zip(e) {
                                        if e.is_nan() { assert!(a.is_nan()); }
                                        else { assert_eq!(a.to_bits(), e.to_bits()); }
                                    }
                                }
                            }
                        }
                    }};
                }
                check!(f32, 1e6_f32);
                check!(f64, 1e12_f64);
            }

            #[test]
            fn row_normalization() {
                common::run_dense_pipeline_suite(build, |values| Array1::from_vec(values.to_vec()));
                use lazymatrix::RowNormalization;
                for build in [build, build_fortran] {
                    common::run_row_normalization_suite(build, |values| Array1::from_vec(values.to_vec()));
                }
                common::run_row_normalization_f32_suite(
                    |dense| Array2::from_shape_fn((dense.len(), dense[0].len()), |(i, j)| dense[i][j]),
                    |values| Array1::from_vec(values.to_vec()),
                );
                let mut storage = Array2::from_shape_fn((6, 6), |(i, j)| 1e12 + (i * 6 + j) as f64 / 4.0);
                common::check_row_normalization_view(&storage.t(), |values| Array1::from_vec(values.to_vec()));
                common::check_row_normalization_view(&storage.slice(s![..;-2, ..;3]), |values| Array1::from_vec(values.to_vec()));
                common::check_row_normalization_view(&storage.view_mut(), |values| Array1::from_vec(values.to_vec()));
                common::check_normalized_column_view(&storage.t());
                common::check_normalized_column_view(&storage.slice(s![..;-2, ..;3]));
                common::check_normalized_column_view(&storage.view_mut());
                let lazy = LazyMatrix::new(storage.slice(s![..;-2, ..;3]), RowNormalization::standardize()).unwrap();
                let coefficients = array![1.0, 99.0, -2.0, 99.0];
                let mut out = Array1::from_elem(6, 99.0);
                let expected = lazy.matvec(&array![1.0, -2.0]).unwrap();
                lazy.matvec_into(&coefficients.slice(s![..;2]), &mut out.slice_mut(s![..;-2])).unwrap();
                assert_eq!(out.slice(s![..;-2]), expected);
                assert!(out.slice(s![..;2]).iter().all(|&v| v == 99.0));
                let observations = array![1.0, 99.0, -2.0, 99.0, 0.5, 99.0];
                let mut out = Array1::from_elem(4, 99.0);
                let expected = lazy.mat_transpose_vec(&array![1.0, -2.0, 0.5]).unwrap();
                lazy.mat_transpose_vec_into(&observations.slice(s![..;2]), &mut out.slice_mut(s![..;-2])).unwrap();
                assert_eq!(out.slice(s![..;-2]), expected);
                assert!(out.slice(s![..;2]).iter().all(|&v| v == 99.0));
                use lazymatrix::{MatVecScaledInto, MatTransposeVecScaledInto};
                let chain = RowNormalization::standardize()
                    .then(ColumnNormalization::standardize()).fit_apply(storage.slice(s![..;-2, ..;3])).unwrap();
                macro_rules! check_fused_views {
                    ($op:expr) => {{
                        let op = $op;
                        let expected = op.matvec(&array![1.0,-2.0]).unwrap();
                        let mut out = Array1::from_elem(6,99.);
                        out.slice_mut(s![..;-2]).fill(f64::NAN);
                        op.matvec_scaled_into(-2.,&coefficients.slice(s![..;2]),0.,&mut out.slice_mut(s![..;-2])).unwrap();
                        for (actual,expected) in out.slice(s![..;-2]).iter().zip(expected.iter()) {
                            approx::assert_relative_eq!(*actual,-2.*expected,epsilon=1e-9);
                        }
                        assert!(out.slice(s![..;2]).iter().all(|&v|v==99.));
                        let expected = op.mat_transpose_vec(&array![1.0,-2.0,0.5]).unwrap();
                        let mut out = Array1::from_elem(4,99.);
                        out.slice_mut(s![..;-2]).fill(f64::NAN);
                        op.mat_transpose_vec_scaled_into(-2.,&observations.slice(s![..;2]),0.,&mut out.slice_mut(s![..;-2])).unwrap();
                        for (actual,expected) in out.slice(s![..;-2]).iter().zip(expected.iter()) {
                            approx::assert_relative_eq!(*actual,-2.*expected,epsilon=1e-9);
                        }
                        assert!(out.slice(s![..;2]).iter().all(|&v|v==99.));
                    }};
                }
                check_fused_views!(&lazy);
                check_fused_views!(&chain);
            }

            #[cfg(feature = "parallel")]
            #[test]
            fn parallel_weighted_gram_matches_serial() {
                let tm = common::random_matrix(679, 521, 129, 1.0);
                let matrix = build(&tm);
                common::check_parallel_gram(matrix.slice(s![..;-1, ..;-1]), true);
            }

            #[test]
            fn ndarray_backend_suite() {
                for build in [build, build_fortran] {
                    common::run_gram_suite(build);
                    common::run_fused_suite(build, |v| Array1::from_vec(v.to_vec()));
                    common::run_materialization_suite(build);
                common::run_materialization_suite(build_fortran);
                common::run_eager_product_suite::<_, Array2<f64>, _>(build, |v| Array1::from_vec(v.to_vec()), |v| v.to_vec());
                common::run_dense_centered_product_suite(build, |v| Array1::from_vec(v.to_vec()));
                    common::run_column_pipeline_suite(build, |values| Array1::from_vec(values.to_vec()));
                common::run_backend_suite(build, |v| Array1::from_vec(v.to_vec()), |v| v.to_vec());
                    common::run_logical_columns_suite(build);
                }
            }

            #[test]
            fn dense_column_reductions() {
                common::run_column_reductions_suite::<f32, _, _>(|v| Array2::from_shape_vec((v.len(), 1), v.to_vec()).unwrap(), |v| Array1::from_vec(v.to_vec()));
                common::run_column_reductions_suite::<f64, _, _>(|v| Array2::from_shape_vec((v.len(), 1), v.to_vec()).unwrap(), |v| Array1::from_vec(v.to_vec()));
            }

            #[test]
            fn reversed_column_reductions_preserve_borrowed_ranges() {
                fn reversed<F: lazymatrix::Scalar>(values: &[F]) -> Array2<F> {
                    Array2::from_shape_fn((values.len() + 6, 3).f(), |(i, j)| {
                        if j == 1 && (3..3 + values.len()).contains(&i) {
                            values[values.len() - 1 - (i - 3)]
                        } else { F::nan() }
                    }).slice_move(s![3..3 + values.len();-1, 1..2])
                }
                common::run_reversed_column_reductions_suite::<f32, _, _>(reversed, |v| Array1::from_vec(v.to_vec()));
                common::run_reversed_column_reductions_suite::<f64, _, _>(reversed, |v| Array1::from_vec(v.to_vec()));
            }

            #[test]
            fn vector_reductions() {
                fn strided<F: lazymatrix::Scalar>(v: &[F], stride: isize) -> Array1<F> {
                    let mut storage = Array1::from_elem(2 * v.len() + 4, F::nan());
                    let end = 2 + v.len() * stride.unsigned_abs();
                    let start = if stride > 0 { 2 } else { end - 1 };
                    for (i, &value) in v.iter().enumerate() {
                        storage[(start as isize + i as isize * stride) as usize] = value;
                    }
                    storage.slice_move(s![2..end;stride])
                }
                common::run_vector_reductions_suite::<f32, _>(|v| Array1::from_vec(v.to_vec()));
                common::run_vector_reductions_suite::<f64, _>(|v| Array1::from_vec(v.to_vec()));
                for stride in [1_isize, 2, -1, -2] {
                    common::run_vector_reductions_suite::<f32, _>(|v| strided(v, stride));
                    common::run_vector_reductions_suite::<f64, _>(|v| strided(v, stride));
                }
                let x = Array1::from_iter((0..129).map(|i| i as f64 / 8.0));
                let y = Array1::from_iter((0..129).map(|i| (i % 7) as f64 / 16.0));
                let xr = x.slice(s![..;-1]);
                let yr = y.slice(s![..;-1]);
                for (left, right) in [(xr, y.view()), (x.view(), yr), (xr, yr)] {
                    let expected: f64 = left.iter().zip(right.iter()).map(|(&a, &b)| a * b).sum();
                    assert_eq!(lazymatrix::DotProduct::dot(&left, &right), expected);
                }
            }

            #[test]
            fn dense_column_updates_preserve_arithmetic_order() {
                fn build<F: lazymatrix::Scalar>(values: &[F]) -> Array2<F> {
                    Array2::from_shape_fn((values.len() + 6, 3).f(), |(i, j)| {
                        if j == 1 && (3..3 + values.len()).contains(&i) {
                            values[i - 3]
                        } else { F::nan() }
                    }).slice_move(s![3..3 + values.len(), 1..2])
                }
                common::run_dense_column_updates_suite::<f32, _>(build);
                common::run_dense_column_updates_suite::<f64, _>(build);
            }

            #[test]
            fn column_updates_preserve_borrowed_and_strided_ranges() {
                fn check<F: lazymatrix::Scalar + 'static>() {
                    for rows in [0, 1, 7, 8, 9, 33] {
                        for source_stride in [1, 3] {
                            let storage = Array2::from_shape_fn((rows * source_stride + 6, 3).f(), |(i, j)| {
                                F::from_f64((7 * i + 3 * j) as f64 / 8.0 - 3.5).unwrap()
                            });
                            for source_reverse in [false, true] {
                                let mut source = storage.slice(s![3..3 + rows * source_stride;source_stride as isize, 1..2]);
                                if source_reverse { source.invert_axis(ndarray::Axis(0)); }
                                let matrix = LazyMatrix::from_column_parts(source, Some(vec![F::from_f64(0.375).unwrap()]), Some(vec![F::from_f64(-1.75).unwrap()]));
                                for destination_stride in [1, 3] {
                                    for destination_reverse in [false, true] {
                                        let mut output = Array1::from_elem(rows * destination_stride + 4, F::from_u32(17).unwrap());
                                        {
                                            let mut destination = output.slice_mut(s![2..2 + rows * destination_stride;destination_stride as isize]);
                                            destination.fill(F::from_f64(0.5).unwrap());
                                            if destination_reverse { destination.invert_axis(ndarray::Axis(0)); }
                                            matrix.column(0).scaled_add_to(F::from_f64(-0.125).unwrap(), &mut destination);
                                        }
                                        let mut expected = vec![17.0; output.len()];
                                        for i in 0..rows {
                                            let source_row = if source_reverse { rows - 1 - i } else { i };
                                            let destination_row = if destination_reverse { rows - 1 - i } else { i };
                                            let raw = storage[(3 + source_row * source_stride, 1)].to_f64().unwrap();
                                            expected[2 + destination_row * destination_stride] = 0.5 - 0.125 * (raw - 0.375) / -1.75;
                                        }
                                        for (i, (&actual, expected)) in output.iter().zip(expected).enumerate() {
                                            let actual = actual.to_f64().unwrap();
                                            if i < 2 || (i - 2) % destination_stride != 0 || (i - 2) / destination_stride >= rows {
                                                assert_eq!(actual, 17.0);
                                            } else {
                                                let epsilon = F::epsilon().to_f64().unwrap() * 16.0;
                                                approx::assert_relative_eq!(actual, expected, epsilon = epsilon, max_relative = epsilon);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                check::<f32>();
                check::<f64>();
            }

            #[test]
            fn contiguous_column_and_vector_slices_preserve_view_offsets() {
                use lazymatrix::{RawColumn, RawColumns};
                let storage = Array2::from_shape_fn((40, 3).f(), |(i, j)| (i + j*40) as f64);
                let matrix = storage.slice(s![3..36, 1..2]);
                let column = matrix.raw_column(0);
                let values = column.dense_values().unwrap();
                assert_eq!(values.len(), 33);
                assert_eq!(values.as_ptr(), &storage[(3, 1)] as *const f64);
                let input = storage.column(2);
                let input = input.slice(s![3..36]);
                let values = input.contiguous_values().unwrap();
                assert_eq!(values.len(), 33);
                assert_eq!(values.as_ptr(), &storage[(3, 2)] as *const f64);
                assert!(storage.slice(s![..;2, ..]).raw_column(0).dense_values().is_none());
                assert!(storage.slice(s![..;-1, ..]).raw_column(0).dense_values().is_none());
                assert!(storage.slice(s![..;-1, ..]).raw_column(0).centered_sum_squares(0.375).is_some());
                for stride in [2, -2] {
                    assert!(storage.slice(s![..;stride, ..]).raw_column(0).centered_sum_squares(0.375).is_none());
                }
                assert!(input.slice(s![..;-1]).contiguous_values().is_none());
                for vector in [input.slice(s![..;2]), input.slice(s![..;-2])] {
                    assert!(vector.contiguous_values().is_none());
                    let len = vector.len();
                    let matrix = LazyMatrix::from_column_parts(storage.slice(s![..len, ..]), Some(vec![0.375; 3]), Some(vec![-1.75; 3]));
                    let column = matrix.column(1);
                    let expected: f64 = (0..len).map(|i| (storage[(i, 1)] - 0.375)/-1.75 * vector[i]).sum();
                    approx::assert_relative_eq!(column.dot(&vector), expected, epsilon=1e-10, max_relative=1e-12);
                }
            }

            #[cfg(not(any(feature = "ndarray_v0_15-blas", feature = "ndarray_v0_16-blas", feature = "ndarray_v0_17-blas")))]
            #[test]
            fn dense_reductions_accept_native_reordering() {
                fn check<F: lazymatrix::Scalar + ndarray::LinalgScalar>() {
                    use lazymatrix::ColumnNormalizationParams;
                    let mut cancellation = vec![F::zero(); 16];
                    cancellation[0] = F::epsilon().recip() * F::from_u32(4).unwrap();
                    cancellation[1] = -cancellation[0];
                    cancellation[8] = F::one();
                    let overflow: Vec<F> = (0..8).map(|i| if i%2==0 {F::max_value()} else {-F::max_value()}).collect();
                    for values in [cancellation, overflow] {
                        let raw = Array2::from_shape_vec((values.len(), 1), values).unwrap();
                        for reverse in [false, true] {
                            let mut view = raw.view();
                            if reverse { view.invert_axis(ndarray::Axis(0)); }
                            let column = view.column(0);
                            let vector = Array1::from_elem(raw.nrows(), F::one());
                            let expected_dot = ndarray::linalg::Dot::dot(&column, &vector.view());
                            let expected_sum = column.into_dyn().sum();
                            let matrix = LazyMatrix::<_, ColumnNormalizationParams<F>>::from_column_parts(view, None, None);
                            let actual_dot = matrix.column(0).dot(&vector);
                            let actual_sum = matrix.column(0).sum();
                            if expected_dot.is_nan() { assert!(actual_dot.is_nan()); } else { assert_eq!(actual_dot, expected_dot); }
                            if expected_sum.is_nan() { assert!(actual_sum.is_nan()); } else { assert_eq!(actual_sum, expected_sum); }
                        }
                    }
                }
                check::<f32>();
                check::<f64>();
            }

            #[test]
            fn ndarray_gram_strides_tiles_and_f32() {
                use lazymatrix::WeightedGramInto;
                let storage = Array2::from_shape_fn((600, 74), |(i, j)| ((i + j * 3) % 13) as f64 + 1e9);
                let matrix = storage.slice(s![..;-2, ..;2]);
                let weight_storage = Array1::from_shape_fn(600, |i| (i % 7) as f64 - 3.0);
                let weights = weight_storage.slice(s![..;-2]);
                let lazy = LazyMatrix::from_column_parts(matrix, Some(vec![1e9; 37]), Some(vec![-2.0; 37]));
                let mut output = Array2::from_elem((74, 74), -99.0);
                lazy.weighted_gram_into(&weights, &mut output.slice_mut(s![..;-2, ..;2]))
                    .unwrap();
                let actual = common::GramOutput(
                    output
                        .slice(s![..;-2, ..;2])
                        .rows()
                        .into_iter()
                        .map(|r| r.to_vec())
                        .collect(),
                );
                let dense: Vec<_> = matrix.rows().into_iter().map(|r| r.to_vec()).collect();
                common::assert_gram(
                    &actual,
                    &materialize(&dense, lazy.normalization().centers(), lazy.normalization().scales()),
                    &weights.to_vec(),
                );
                assert!(output.slice(s![..;2, ..]).iter().all(|&x| x == -99.0));
                assert!(output.slice(s![.., 1..;2]).iter().all(|&x| x == -99.0));

                let matrix = array![[1.0_f32, 0.0], [2.0, 3.0]];
                let mut out = Array2::from_elem((2, 2).f(), f32::NAN);
                matrix
                    .weighted_gram_into(&[2.0_f32, -1.0], &mut out)
                    .unwrap();
                assert_eq!(out, array![[-2.0, -6.0], [-6.0, -9.0]]);
                let broadcast = matrix.row(0);
                let broadcast = broadcast.broadcast((3, 2)).unwrap();
                broadcast
                    .weighted_gram_into(&[1.0_f32; 3], &mut out)
                    .unwrap();
                assert_eq!(out, array![[3.0, 0.0], [0.0, 0.0]]);
            }

            fn check_matrix_view(matrix: ArrayView2<'_, f64>) {
                let dense: Vec<Vec<_>> = matrix.rows().into_iter().map(|row| row.to_vec()).collect();
                common::check_fused_operator(&matrix, &dense, matrix.ncols(), &|v| Array1::from_vec(v.to_vec()));
                let v = Array1::from_vec(common::random_vec(51, matrix.ncols()));
                let u = Array1::from_vec(common::random_vec(52, matrix.nrows()));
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
                        let reference = LazyMatrix::new(matrix.to_owned(), spec).unwrap();
                        assert_eq!(lazy.normalization().centers(), reference.normalization().centers());
                        assert_eq!(lazy.normalization().scales(), reference.normalization().scales());
                        let normalized = materialize(&dense, lazy.normalization().centers(), lazy.normalization().scales());
                        assert_close(
                            &lazy.matvec(&v).unwrap().to_vec(),
                            &dense_matvec(&normalized, &v.to_vec()),
                            1e-10,
                        );
                        assert_close(
                            &lazy.mat_transpose_vec(&u).unwrap().to_vec(),
                            &dense_tmatvec(&normalized, &u.to_vec()),
                            1e-10,
                        );
                        for j in 0..matrix.ncols() {
                            let column = lazy.column(j);
                            assert_eq!(column.raw().as_ptr(), &matrix[(0, j)] as *const f64);
                            assert_eq!(column.raw().strides()[0], matrix.strides()[0]);
                            let expected: f64 = normalized.iter().zip(&u).map(|(row, u)| row[j] * u).sum();
                            approx::assert_abs_diff_eq!(column.dot(&u.view()), expected, epsilon = 1e-10);
                        }
                    }
                }
            }

            #[test]
            fn ndarray_matrix_views_preserve_strides_and_borrow_storage() {
                let mut storage = Array2::from_shape_fn((8, 6), |(i, j)| (i * 6 + j) as f64 - 10.0);
                check_matrix_view(storage.view());
                check_matrix_view(storage.t());
                check_matrix_view(storage.slice(s![1..;2, ..;2]));
                check_matrix_view(storage.slice(s![..;-1, ..;-1]));
                let row = array![1.0, 2.0, 3.0];
                check_matrix_view(row.broadcast((4, 3)).unwrap());

                let lazy = LazyMatrix::new(
                    storage.view_mut(),
                    ColumnNormalization::new(Centering::Mean, Scaling::L2),
                )
                .unwrap();
                assert_eq!(lazy.nrows(), 8);
                assert_eq!(lazy.column(0).len(), 8);
            }

            #[test]
            fn ndarray_strided_inputs_and_outputs_match_dense_oracle() {
                let matrix = array![[1.0, 0.0], [2.0, 3.0], [-1.0, 4.0]];
                let dense = vec![vec![1.0, 0.0], vec![2.0, 3.0], vec![-1.0, 4.0]];
                let input_storage = array![2.0, -99.0, -1.0];
                let input = input_storage.slice(s![..;2]);
                let row_storage = array![3.0, -99.0, 2.0, -99.0, 1.0];
                let rows = row_storage.slice(s![..;-2]);
                let weights = row_storage.slice(s![..;2]);

                let mut raw_output = Array1::from_elem(6, f64::NAN);
                matrix
                    .matvec_into(&input, &mut raw_output.slice_mut(s![..;-2]))
                    .unwrap();
                assert_close(
                    &raw_output.slice(s![..;-2]).to_vec(),
                    &[2.0, 1.0, -6.0],
                    1e-12,
                );

                for center in [false, true] {
                    for scale in [false, true] {
                        let lazy = LazyMatrix::from_column_parts(matrix.view(), center.then(|| vec![0.5, -1.0]), scale.then(|| vec![2.0, 4.0]));
                        let normalized = materialize(&dense, lazy.normalization().centers(), lazy.normalization().scales());
                        let mut output = Array1::from_elem(6, -99.0);
                        output.slice_mut(s![..;-2]).fill(f64::NAN);
                        let owned_input = input.to_owned();
                        lazy.matvec_into(&owned_input, &mut output.slice_mut(s![..;-2]))
                            .unwrap();
                        assert_close(
                            &output.slice(s![..;-2]).to_vec(),
                            &dense_matvec(&normalized, &input.to_vec()),
                            1e-12,
                        );
                        assert_eq!(output.slice(s![..;2]).to_vec(), vec![-99.0; 3]);
                        assert_eq!(owned_input.to_vec(), input.to_vec());

                        let mut transpose_output = array![-99.0, f64::NAN, -99.0, f64::NAN];
                        lazy.mat_transpose_vec_into(&rows, &mut transpose_output.slice_mut(s![1..;2]))
                            .unwrap();
                        assert_close(
                            &transpose_output.slice(s![1..;2]).to_vec(),
                            &dense_tmatvec(&normalized, &rows.to_vec()),
                            1e-12,
                        );
                        assert_eq!(transpose_output.slice(s![..;2]).to_vec(), vec![-99.0; 2]);

                        let transposed = lazymatrix::Transpose::new(&lazy);
                        transpose_output.slice_mut(s![1..;2]).fill(f64::NAN);
                        transposed.matvec_into(&rows, &mut transpose_output.slice_mut(s![1..;2])).unwrap();
                        assert_close(
                            &transpose_output.slice(s![1..;2]).to_vec(),
                            &dense_tmatvec(&normalized, &rows.to_vec()),
                            1e-12,
                        );
                        assert_eq!(transpose_output.slice(s![..;2]).to_vec(), vec![-99.0; 2]);
                        output.slice_mut(s![..;-2]).fill(f64::NAN);
                        transposed.mat_transpose_vec_into(&owned_input, &mut output.slice_mut(s![..;-2])).unwrap();
                        assert_close(
                            &output.slice(s![..;-2]).to_vec(),
                            &dense_matvec(&normalized, &input.to_vec()),
                            1e-12,
                        );
                        assert_eq!(output.slice(s![..;2]).to_vec(), vec![-99.0; 3]);

                        let column = lazy.column(1);
                        let expected_dot: f64 = (0..3)
                            .map(|i| normalized[i][1] * rows[i] * weights[i])
                            .sum();
                        approx::assert_abs_diff_eq!(
                            column.weighted_dot(&rows, &weights),
                            expected_dot,
                            epsilon = 1e-12
                        );
                        let expected_norm: f64 = (0..3).map(|i| normalized[i][1].powi(2) * weights[i]).sum();
                        approx::assert_abs_diff_eq!(
                            column.weighted_norm_squared(&weights),
                            expected_norm,
                            epsilon = 1e-12
                        );
                        let mut destination = Array1::from_elem(6, 1.0);
                        column.scaled_add_to(-0.5, &mut destination.slice_mut(s![..;-2]));
                        let expected: Vec<_> = normalized.iter().map(|row| 1.0 - 0.5 * row[1]).collect();
                        assert_close(&destination.slice(s![..;-2]).to_vec(), &expected, 1e-12);
                        assert_eq!(destination.slice(s![..;2]).to_vec(), vec![1.0; 3]);
                    }
                }
            }

            #[test]
            fn ndarray_vector_traits_follow_logical_order() {
                let storage = array![3.0, -99.0, 4.0];
                let view = storage.slice(s![..;-2]);
                assert_eq!(VectorView::len(&view), 2);
                assert_eq!(VectorView::get(&view, 0), 4.0);
                assert_eq!(view.sum_entries(), 7.0);
                assert_eq!(view.dot_slice(&[2.0, 1.0]), 11.0);
                assert_eq!(DotProduct::dot(&view, &view), 25.0);
                assert_eq!(view.norm_l2(), 5.0);

                let mut destination = array![3.0, -99.0, 4.0];
                let mut other_storage = array![2.0, -99.0, 1.0];
                {
                    let mut view = destination.slice_mut(s![..;-2]);
                    view.scaled_add_assign(2.0, &other_storage.slice_mut(s![..;-2]));
                    view.scale_assign(2.0);
                    view.elem_div_assign(&[3.0, 7.0]);
                    view.sub_scalar_assign(1.0);
                    view.scaled_sub_slice(0.5, &[2.0, 4.0]);
                    assert_eq!(view.to_vec(), vec![2.0, -1.0]);
                    VectorViewMut::set(&mut view, 1, 8.0);
                }
                assert_eq!(destination.to_vec(), vec![8.0, -99.0, 2.0]);
            }

            #[test]
            fn ndarray_f32_normalization_and_products() {
                let quantiles = array![[1.0_f32], [3.0]];
                common::check_column_stats_f32(&quantiles);
                common::check_column_stats_f32(&quantiles.slice(s![..;-1, ..]));
                common::run_dense_centered_f32_suite(
                    |dense| Array2::from_shape_fn((dense.len(), dense[0].len()), |(i, j)| dense[i][j]),
                    |v| Array1::from_vec(v.to_vec()),
                );
                let matrix = array![[1.0_f32, 3.0], [3.0, 3.0]];
                let lazy = LazyMatrix::new(matrix, ColumnNormalization::new(Centering::Mean, Scaling::Sd { df: 0 })).unwrap();
                assert_eq!(lazy.normalization().centers(), Some([2.0, 3.0].as_slice()));
                assert_eq!(lazy.normalization().scales(), Some([1.0, 1.0].as_slice()));
                assert_eq!(
                    lazy.matvec(&array![2.0, 1.0]).unwrap().to_vec(),
                    vec![-2.0, 2.0]
                );
                assert_eq!(
                    lazy.mat_transpose_vec(&array![1.0, 2.0]).unwrap().to_vec(),
                    vec![1.0, 0.0]
                );
            }

            #[test]
            fn centered_products_preserve_variation_through_dense_views() {
                let mut storage = Array2::from_shape_fn((14, 6), |(i, j)| 1e12 + (i * 6 + j) as f64 / 4.0);
                let dense: Vec<Vec<_>> = storage.slice(s![..;-2, ..;2])
                    .rows().into_iter().map(|row| row.to_vec()).collect();
                for scales in [None, Some(vec![1.3, -2.7, 0.75])] {
                    common::check_dense_centered_products(
                        &storage.slice(s![..;-2, ..;2]), &dense, vec![1e12; 3], scales.clone(),
                        &[0.3, -0.1, 0.7], &[0.25; 7], |v| Array1::from_vec(v.to_vec()),
                    );
                    common::check_dense_centered_products(
                        &storage.slice_mut(s![..;-2, ..;2]), &dense, vec![1e12; 3], scales,
                        &[0.3, -0.1, 0.7], &[0.25; 7], |v| Array1::from_vec(v.to_vec()),
                    );
                }
            }

            #[test]
            fn uncentered_products_overwrite_strided_outputs_across_panel_boundaries() {
                use lazymatrix::{MatTransposeVecScaledInto, MatVecScaledInto};
                use ndarray::ShapeBuilder;

                let columns = Array2::from_shape_fn((131, 133).f(), |(i, j)| {
                    ((i + 3 * j) % 17) as f64 - 8.0
                });
                for matrix in [columns.view(), columns.t(), columns.slice(s![.., ..;-1])] {
                    let (rows, cols) = matrix.dim();
                    let x = Array1::from_shape_fn(2 * cols, |i| (i % 7) as f64 - 3.0);
                    let x = x.slice(s![..;2]);
                    let u = Array1::from_shape_fn(2 * rows, |i| (i % 11) as f64 - 5.0);
                    let u = u.slice(s![..;-2]);
                    for scales in [None, Some((0..cols).map(|j| [2.0, -0.5][j % 2]).collect())] {
                        let lazy = LazyMatrix::from_column_parts(matrix, None, scales);
                        let scale = |j| lazy.normalization().scales().map_or(1.0, |s| s[j]);
                        let mut forward = Array1::from_elem(2 * rows, f64::NAN);
                        let mut transpose = Array1::from_elem(2 * cols, f64::NAN);
                        lazy.matvec_scaled_into(2.0, &x, 0.0, &mut forward.slice_mut(s![..;-2])).unwrap();
                        lazy.mat_transpose_vec_scaled_into(-2.0, &u, 0.0, &mut transpose.slice_mut(s![..;2])).unwrap();
                        for (i, &actual) in forward.slice(s![..;-2]).iter().enumerate() {
                            let expected: f64 = (0..cols).map(|j| matrix[(i, j)] * (x[j] / scale(j))).sum();
                            assert_eq!(actual, 2.0 * expected);
                        }
                        for (j, &actual) in transpose.slice(s![..;2]).iter().enumerate() {
                            let expected: f64 = (0..rows).map(|i| matrix[(i, j)] * u[i]).sum();
                            assert_eq!(actual, -2.0 * (expected / scale(j)));
                        }
                        assert!(forward.slice(s![..;2]).iter().all(|v| v.is_nan()));
                        assert!(transpose.slice(s![1..;2]).iter().all(|v| v.is_nan()));
                    }
                }
            }

            #[test]
            fn ndarray_infinite_statistics_preserve_ieee_values() {
                let matrix = array![[f64::INFINITY, f64::NEG_INFINITY], [1.0, 1.0]];
                assert_eq!(
                    matrix.col_means().unwrap(),
                    vec![f64::INFINITY, f64::NEG_INFINITY]
                );
                assert!(matrix.col_sds(0).unwrap().iter().all(|x| x.is_nan()));
                assert_eq!(matrix.col_maxabs().unwrap(), vec![f64::INFINITY; 2]);
                assert_eq!(matrix.col_ranges().unwrap(), vec![f64::INFINITY; 2]);
            }

            #[test]
            fn row_major_column_statistics_match_column_order() {
                use lazymatrix::{Execution, MatrixShape, Simd};
                macro_rules! check {
                    ($ty:ty, $offset:expr, $width:expr) => {{
                        let width = $width;
                        let entry = |(i, j)| match j {
                            0 => <$ty>::MAX,
                            1 => -0.0,
                            2 => <$ty>::INFINITY,
                            3 if i == 2 => <$ty>::NAN,
                            4 if i == 0 => -0.0,
                            4 => 0.0,
                            5 if i != 36 => 0.1,
                            _ => $offset + ((13 * i + 3 * j) % 17) as $ty,
                        };
                        let row_major = Array2::from_shape_fn((37, width), entry);
                        let column_major = Array2::from_shape_fn((37, width).f(), entry);
                        let portable = (&row_major).with_execution(Execution::serial().with_simd(Simd::Portable));
                        let centers = portable.col_means().unwrap();
                        for (actual, expected) in [
                            (
                                row_major.col_means().unwrap(),
                                column_major.col_means().unwrap(),
                            ),
                            (
                                row_major.col_sds(1).unwrap(),
                                column_major.col_sds(1).unwrap(),
                            ),
                            (row_major.col_mins().unwrap(), column_major.col_mins().unwrap()),
                            (row_major.col_ranges().unwrap(), column_major.col_ranges().unwrap()),
                            (row_major.col_maxabs().unwrap(), column_major.col_maxabs().unwrap()),
                            (row_major.col_l1().unwrap(), column_major.col_l1().unwrap()),
                            (row_major.col_l1().unwrap(), portable.col_l1().unwrap()),
                            (row_major.col_l2().unwrap(), column_major.col_l2().unwrap()),
                            (row_major.col_l2().unwrap(), portable.col_l2().unwrap()),
                            (row_major.col_maxabs_centered(&centers).unwrap(), column_major.col_maxabs_centered(&centers).unwrap()),
                            (row_major.col_l1_centered(&centers).unwrap(), column_major.col_l1_centered(&centers).unwrap()),
                            (row_major.col_l1_centered(&centers).unwrap(), portable.col_l1_centered(&centers).unwrap()),
                            (row_major.col_l2_centered(&centers).unwrap(), column_major.col_l2_centered(&centers).unwrap()),
                            (row_major.col_l2_centered(&centers).unwrap(), portable.col_l2_centered(&centers).unwrap()),
                        ] {
                            for (actual, expected) in actual.into_iter().zip(expected) {
                                if expected.is_nan() {
                                    assert!(actual.is_nan());
                                } else {
                                    assert_eq!(actual.to_bits(), expected.to_bits());
                                }
                            }
                        }
                    }};
                }
                for width in [19, 31, 32, 33, 63, 64, 65] {
                    check!(f32, 1e6_f32, width);
                    check!(f64, 1e12_f64, width);
                }
            }

            #[test]
            fn large_row_major_traversal_keeps_coordinates_in_reversed_views() {
                use lazymatrix::MatrixTraversal;

                let source = Array2::from_shape_fn((264, 133), |(i, j)| (i * 133 + j) as f64);
                let source = source.slice(s![..;-1, ..;-1]);
                let (rows, cols) = (2..262, 3..131);
                let mut visited = 0;
                source
                    .for_each_entry(rows.clone(), cols.clone(), |i, j, value| {
                        let row = rows.start + visited / cols.len();
                        let column = cols.start + visited % cols.len();
                        assert_eq!((i, j), (row, column));
                        assert_eq!(value, source[(i, j)]);
                        visited += 1;
                    })
                    .unwrap();
                assert_eq!(visited, rows.len() * cols.len());
            }

            $extra!();
        }
    };
}

#[cfg(feature = "ndarray_v0_15")]
backend_suite!(v0_15, ndarray_0_15, no_extra_tests);

#[cfg(feature = "ndarray_v0_16")]
backend_suite!(v0_16, ndarray_0_16, no_extra_tests);

#[cfg(feature = "ndarray_v0_17")]
backend_suite!(v0_17, ndarray_0_17, mmap_tests);
