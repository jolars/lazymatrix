//! Ordered pipelines work for dependency-light dense consumers.

use lazymatrix::{
    Centering, ColumnNormalization, ColumnNormalizationParams, FittedRowNormalization, LazyMatrix,
    MatTransposeVec, MatTransposeVecInto, MatVec, MatVecInto, MatrixErrorType, MatrixRead,
    MatrixShape, NormalizationChain, NormalizationChainParams, NormalizationParams,
    NormalizationRecipe, PrepareNewSamples, RowNormalization, RowNormalizationParams, Scaling,
};
use std::{cell::Cell, convert::Infallible};

struct Dense<F = f64> {
    nrows: usize,
    ncols: usize,
    values: Vec<F>,
    reads: Cell<usize>,
}
impl<F> Dense<F> {
    fn new(nrows: usize, ncols: usize, values: Vec<F>) -> Self {
        assert_eq!(nrows * ncols, values.len());
        Self {
            nrows,
            ncols,
            values,
            reads: Cell::new(0),
        }
    }
}
impl<F> MatrixShape for Dense<F> {
    fn nrows(&self) -> usize {
        self.nrows
    }
    fn ncols(&self) -> usize {
        self.ncols
    }
}
impl<F> MatrixErrorType for Dense<F> {
    type Error = Infallible;
}
impl<F: lazymatrix::Scalar> MatrixRead<F> for Dense<F> {
    fn get(&self, i: usize, j: usize) -> F {
        self.reads.set(self.reads.get() + 1);
        self.values[i * self.ncols + j]
    }
}

impl<F: lazymatrix::Scalar> lazymatrix::MatrixWrite<F> for Dense<F> {
    fn set(&mut self, row: usize, column: usize, value: F) {
        self.values[row * self.ncols + column] = value;
    }
}
impl<F: lazymatrix::Scalar> lazymatrix::MatrixOwned<F> for Dense<F> {
    fn zeros(rows: usize, columns: usize) -> Self {
        Self::new(rows, columns, vec![F::zero(); rows * columns])
    }
}

fn fit_chain<M, P, A, B>(recipe: NormalizationChain<A, B>, data: &M) -> Result<P, M::Error>
where
    M: MatrixShape + MatrixErrorType,
    P: NormalizationParams,
    NormalizationChain<A, B>: NormalizationRecipe<M, P, Error = M::Error>,
{
    recipe.fit(data)
}

fn fit_apply_chain<M, P, A, B>(
    recipe: NormalizationChain<A, B>,
    data: M,
) -> Result<LazyMatrix<M, P>, M::Error>
where
    M: MatrixShape + MatrixErrorType,
    P: NormalizationParams,
    NormalizationChain<A, B>: NormalizationRecipe<M, P, Error = M::Error>,
{
    recipe.fit_apply(data)
}

fn first_stage<A, B>(params: &NormalizationChainParams<A, B>) -> &A {
    params.first()
}

fn next_stage<A, B>(params: &NormalizationChainParams<A, B>) -> &B {
    params.next()
}

fn rebuild_chain<A, B>(params: NormalizationChainParams<A, B>) -> NormalizationChainParams<A, B>
where
    NormalizationChainParams<A, B>: NormalizationParams,
{
    let (first, next) = params.into_parts();
    NormalizationChainParams::from_parts(first, next)
}

fn borrow_chain<A, B>(
    params: &NormalizationChainParams<A, B>,
) -> <NormalizationChainParams<A, B> as NormalizationParams>::View<'_>
where
    NormalizationChainParams<A, B>: NormalizationParams,
{
    params.view()
}

fn apply_chain<M, A, B>(
    params: NormalizationChainParams<A, B>,
    data: M,
) -> LazyMatrix<M, NormalizationChainParams<A, B>>
where
    M: MatrixShape,
    NormalizationChainParams<A, B>: NormalizationParams,
{
    params.apply_frozen(data)
}

fn prepare_samples<M, P>(params: P, data: M) -> Result<LazyMatrix<M, P::Params>, M::Error>
where
    M: MatrixShape + MatrixErrorType,
    P: PrepareNewSamples<M>,
{
    params.for_new_samples(data)
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn generic_consumers_fit_borrow_inspect_and_prepare_with_public_bounds() {
    let training = Dense::new(2, 3, vec![1_f32, 3., 8., -2., 5., 3.]);
    let validation = Dense::new(1, 3, vec![5_f32, 1., -1.]);
    let recipe = RowNormalization::standardize().then(ColumnNormalization::standardize());
    let params = rebuild_chain(fit_chain(recipe, &training).unwrap());
    let columns_pointer = next_stage(&params).scales().unwrap().as_ptr();
    let rows_pointer = first_stage(&params)
        .parameters()
        .centers()
        .unwrap()
        .as_ptr();
    let reads = training.reads.get();
    let borrowed = borrow_chain(&params);
    let operator = apply_chain(borrowed, &training);
    assert_eq!(training.reads.get(), reads);
    assert_eq!(
        operator
            .normalization()
            .first()
            .parameters()
            .centers()
            .unwrap()
            .as_ptr(),
        rows_pointer
    );
    let prepared = prepare_samples(borrow_chain(&params), &validation).unwrap();
    assert_eq!(prepared.normalization().first().parameters().nrows(), 1);
    assert_eq!(
        prepared.normalization().next().scales().unwrap().as_ptr(),
        columns_pointer
    );
    let repeated = fit_apply_chain(recipe, &training).unwrap();
    assert_eq!(
        operator.matvec(&vec![1., -2., 3.]).unwrap(),
        repeated.matvec(&vec![1., -2., 3.]).unwrap()
    );

    let columns = next_stage(&params);
    let reads = validation.reads.get();
    let prepared = prepare_samples(NormalizationParams::view(columns), &validation).unwrap();
    assert_eq!(validation.reads.get(), reads);
    assert_eq!(
        prepared.normalization().scales().unwrap().as_ptr(),
        columns_pointer
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn f32_preparation_owns_new_rows_and_borrows_training_columns() {
    let training = Dense::new(2, 3, vec![1_f32, 3., 8., -2., 5., 3.]);
    let recipe = ColumnNormalization::standardize().then(RowNormalization::standardize());
    let fitted = recipe.fit(&training).unwrap();
    let pointer = fitted.first().scales().unwrap().as_ptr();
    let valid = fitted
        .view()
        .for_new_samples(Dense::new(1, 3, vec![5_f32, 1., -1.]))
        .unwrap();
    assert_eq!(
        valid.normalization().first().scales().unwrap().as_ptr(),
        pointer
    );
    let x = vec![1_f32, -2., 3.];
    let u = vec![0.25_f32];
    let forward = valid.matvec(&x).unwrap();
    let transpose = valid.mat_transpose_vec(&u).unwrap();
    let adjoint: f32 = x.iter().zip(transpose).map(|(a, b)| a * b).sum();
    approx::assert_relative_eq!(forward[0] * u[0], adjoint, epsilon = 1e-6);
    let rhs = Dense::new(3, 17, (0..51).map(|i| (i % 7) as f32 - 2.).collect());
    let u = Dense::new(1, 17, (0..17).map(|i| i as f32 / 4.).collect());
    let batch: Dense<f32> = lazymatrix::MatMat::matmat(&valid, &rhs).unwrap();
    let transposed: Dense<f32> =
        lazymatrix::MatTransposeMat::mat_transpose_mat(&valid, &u).unwrap();
    for k in 0..17 {
        let expected = valid
            .matvec(&(0..3).map(|i| rhs.get(i, k)).collect::<Vec<_>>())
            .unwrap();
        let expected_t = valid.mat_transpose_vec(&vec![u.get(0, k)]).unwrap();
        approx::assert_relative_eq!(batch.get(0, k), expected[0], epsilon = 1e-6);
        for (j, value) in expected_t.into_iter().enumerate() {
            approx::assert_relative_eq!(transposed.get(j, k), value, epsilon = 1e-6);
        }
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn weighted_mixed_chains_need_only_dense_indexed_access() {
    use lazymatrix::{WeightedColumnSumsInto, WeightedGramInto};
    let data = Dense::new(
        2,
        3,
        vec![
            100_001_f32,
            100_003.,
            100_005.,
            200_001.,
            200_005.,
            200_009.,
        ],
    );
    let params = NormalizationChainParams::from_parts(
        FittedRowNormalization::from_parts(
            RowNormalization::standardize(),
            RowNormalizationParams::from_parts(
                2,
                Some(vec![100_000_f32, 200_000.]),
                Some(vec![-2., 4.]),
            ),
        ),
        NormalizationChainParams::from_parts(
            ColumnNormalizationParams::from_parts(
                3,
                Some(vec![0.25_f32, -0.5, 0.75]),
                Some(vec![2., 4., -2.]),
            ),
            FittedRowNormalization::from_parts(
                RowNormalization::min_max(),
                RowNormalizationParams::from_parts(2, Some(vec![1_f32, -0.5]), Some(vec![2., -4.])),
            ),
        ),
    );
    let weights = [0.5_f32, -2.];
    let expected = [[-0.6875_f32, -0.625, 0.3125], [-0.125, -0.234375, 0.0625]];
    let op = params.view().apply_frozen(&data);
    let mut gram = Dense::new(3, 3, vec![f32::NAN; 9]);
    let mut sums = vec![f32::NAN; 3];
    op.weighted_gram_into(&weights, &mut gram).unwrap();
    op.weighted_column_sums_into(&weights, &mut sums).unwrap();
    for j in 0..3 {
        let sum: f32 = (0..2).map(|i| expected[i][j] * weights[i]).sum();
        approx::assert_abs_diff_eq!(sums[j], sum, epsilon = 1e-6);
        for k in 0..3 {
            let product: f32 = (0..2)
                .map(|i| (expected[i][j] * weights[i]) * expected[i][k])
                .sum();
            approx::assert_abs_diff_eq!(gram.get(j, k), product, epsilon = 1e-6);
        }
    }
    let owned = params.apply_frozen(&data);
    owned
        .weighted_column_sums_into(&weights, &mut sums)
        .unwrap();
    let mut borrowed = owned;
    let reference = &mut borrowed;
    reference.weighted_gram_into(&weights, &mut gram).unwrap();
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn new_samples_refit_later_rows_after_frozen_training_columns() {
    let training = Dense::new(3, 3, vec![1., 3., 8., -2., 5., 3., 6., 4., 0.]);
    let validation = Dense::new(2, 3, vec![10., 1., 5., -8., 20., 0.]);
    let fitted = RowNormalization::min_max()
        .then(ColumnNormalization::standardize())
        .then(RowNormalization::new(Centering::Mean, Scaling::L1))
        .fit(&training)
        .unwrap();
    let op = fitted.view().for_new_samples(&validation).unwrap();
    let columns = fitted.first().next();
    let last = op.normalization().next().parameters();
    let x = vec![0.5, -2., 1.];
    let actual = op.matvec(&x).unwrap();
    for (i, raw) in validation.values.chunks(3).enumerate() {
        let min = raw.iter().copied().fold(f64::INFINITY, f64::min);
        let max = raw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let prefix: Vec<_> = raw
            .iter()
            .enumerate()
            .map(|(j, &value)| {
                (((value - min) / (max - min)) - columns.centers().unwrap()[j])
                    / columns.scales().unwrap()[j]
            })
            .collect();
        let mean = prefix.iter().sum::<f64>() / 3.;
        let l1 = prefix.iter().map(|v| (v - mean).abs()).sum::<f64>();
        approx::assert_relative_eq!(last.centers().unwrap()[i], mean, epsilon = 1e-12);
        approx::assert_relative_eq!(last.scales().unwrap()[i], l1, epsilon = 1e-12);
        let expected: f64 = prefix
            .iter()
            .zip(&x)
            .map(|(v, x)| ((v - mean) / l1) * x)
            .sum();
        approx::assert_relative_eq!(actual[i], expected, epsilon = 1e-12);
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn duke_order_and_new_samples_reuse_training_columns() {
    let training = Dense::new(3, 2, vec![1., 3., 7., 3., 2., 8.]);
    let validation = Dense::new(2, 2, vec![100., 120., 20., 10.]);
    let recipe = RowNormalization::standardize().then(ColumnNormalization::standardize());
    let fitted = recipe.fit(&training).unwrap();
    assert_eq!(fitted.first().recipe(), RowNormalization::standardize());
    assert_eq!(
        fitted.first().parameters().centers().unwrap(),
        &[2., 5., 5.]
    );
    let reads = training.reads.get();
    let train = fitted.view().apply_frozen(&training);
    assert_eq!(training.reads.get(), reads);
    let valid = fitted.view().for_new_samples(&validation).unwrap();
    assert_eq!(
        valid
            .normalization()
            .first()
            .parameters()
            .centers()
            .unwrap(),
        &[110., 15.]
    );
    assert_eq!(
        valid.normalization().next().centers().unwrap().as_ptr(),
        fitted.next().centers().unwrap().as_ptr(),
    );
    let x = vec![2., -1.];
    let expected = train.matvec(&x).unwrap();
    let actual = valid.matvec(&x).unwrap();
    approx::assert_relative_eq!(actual[0], expected[0], epsilon = 1e-12);
    approx::assert_relative_eq!(actual[1], expected[1], epsilon = 1e-12);
    let reads = validation.reads.get();
    valid.matvec(&x).unwrap();
    assert_eq!(validation.reads.get() - reads, 4);
    let (data, params) = valid.into_parts();
    let reads = validation.reads.get();
    let restored = LazyMatrix::from_parts(data, params);
    assert_eq!(validation.reads.get(), reads);
    assert_eq!(restored.matvec(&x).unwrap(), actual);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn constructors_and_arbitrary_tree_shapes_agree() {
    let data = Dense::new(3, 3, vec![1., 2., 8., 4., -1., 7., 3., 8., 2.]);
    let row = RowNormalization::standardize();
    let column = ColumnNormalization::new(Centering::Mean, Scaling::L2);
    let left = LazyMatrix::new(&data, row.then(column).then(row)).unwrap();
    let right = row.then(column.then(row)).fit_apply(&data).unwrap();
    assert_eq!(
        left.matvec(&vec![1., -2., 3.]).unwrap(),
        right.matvec(&vec![1., -2., 3.]).unwrap()
    );
    let new = Dense::new(1, 3, vec![10., 1., -4.]);
    let left = left.into_parts().1.for_new_samples(&new).unwrap();
    let right = right.into_parts().1.for_new_samples(&new).unwrap();
    assert_eq!(
        left.mat_transpose_vec(&vec![2.]).unwrap(),
        right.mat_transpose_vec(&vec![2.]).unwrap()
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn mixed_column_panels_preserve_order_and_nonfinite_values() {
    fn check<F: lazymatrix::Scalar + Send + Sync>(rows: usize, cols: usize) {
        let data = Dense::new(
            rows,
            cols,
            (0..rows * cols)
                .map(|index| {
                    let (i, j) = (index / cols, index % cols);
                    match j % 9 {
                        0 => F::from_f64(0.1).unwrap(),
                        1 => F::max_value(),
                        2 => -F::zero(),
                        3 if i == 17 => F::nan(),
                        4 if i == 32 => F::infinity(),
                        5 if i % 2 == 0 => F::neg_infinity(),
                        6 => F::from_f64([1e16, 1., -1e16][i % 3]).unwrap(),
                        7 => F::from_f64(1e12 + i as f64 / 4.).unwrap(),
                        _ => F::from_usize((i * 3 + j * 7) % 17).unwrap(),
                    }
                })
                .collect(),
        );
        let row = RowNormalization::new(Centering::None, Scaling::None);
        let equal = |actual: F, expected: F| {
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual, expected);
                assert_eq!(actual.is_sign_negative(), expected.is_sign_negative());
            }
        };
        for column in [
            ColumnNormalization::new(Centering::Mean, Scaling::None),
            ColumnNormalization::new(Centering::None, Scaling::Sd { df: 0 }),
            ColumnNormalization::new(Centering::Mean, Scaling::Sd { df: 1 }),
            ColumnNormalization::new(Centering::Mean, Scaling::Sd { df: rows }),
        ] {
            let fitted = row.then(column).fit(&data).unwrap();
            let params = fitted.next();
            assert_eq!(params.centers().is_some(), column.center != Centering::None);
            assert_eq!(params.scales().is_some(), column.scale != Scaling::None);
            for j in 0..cols {
                let values = (0..rows).map(|i| data.get(i, j));
                let first = data.get(0, j);
                let mean = if first.is_finite() && values.clone().all(|v| v == first) {
                    F::zero() + first
                } else {
                    values.clone().fold(F::zero(), |sum, v| sum + v) / F::from_usize(rows).unwrap()
                };
                if let Some(centers) = params.centers() {
                    equal(centers[j], mean);
                }
                if let (Scaling::Sd { df }, Some(scales)) = (column.scale, params.scales()) {
                    let divisor = if df < rows {
                        F::from_usize(rows - df).unwrap()
                    } else {
                        F::nan()
                    };
                    let squares = values.fold(F::zero(), |sum, v| {
                        let deviation = v - mean;
                        sum + deviation * deviation
                    });
                    let scale = (squares / divisor).sqrt();
                    equal(scales[j], if scale == F::zero() { F::one() } else { scale });
                }
            }
        }
    }
    check::<f32>(37, 65);
    check::<f64>(37, 65);
    check::<f64>(7, 137);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn explicit_stages_preserve_ieee_values_and_ownership() {
    let row =
        RowNormalizationParams::from_parts(2, Some(vec![-0., -2.]), Some(vec![-2., f64::INFINITY]));
    let pointer = row.centers().unwrap().as_ptr();
    let column = ColumnNormalizationParams::from_parts(2, None, Some(vec![-1., 2.]));
    let params = NormalizationChainParams::from_parts(
        FittedRowNormalization::from_parts(RowNormalization::standardize(), row),
        column,
    );
    assert_eq!(
        params.first().parameters().centers().unwrap()[0].to_bits(),
        (-0_f64).to_bits()
    );
    let data = Dense::new(2, 2, vec![2., 4., -2., 6.]);
    let reads = data.reads.get();
    let op = params.apply_frozen(&data);
    assert_eq!(data.reads.get(), reads);
    assert_eq!(
        op.normalization()
            .first()
            .parameters()
            .centers()
            .unwrap()
            .as_ptr(),
        pointer
    );
    assert_eq!(op.matvec(&vec![1., 1.]).unwrap(), vec![0., 0.]);
}

#[test]
fn dimensions_are_checked_before_reads_or_writes() {
    let training = Dense::new(2, 3, vec![1.; 6]);
    let params = RowNormalization::standardize()
        .then(ColumnNormalization::standardize())
        .fit(&training)
        .unwrap();
    let wrong = Dense::new(1, 2, vec![1.; 2]);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = params.view().for_new_samples(&wrong);
    }));
    assert!(result.is_err());
    assert_eq!(wrong.reads.get(), 0);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        params.view().apply_frozen(&wrong);
    }));
    assert!(result.is_err());
    assert_eq!(wrong.reads.get(), 0);
    let op = params.apply_frozen(&training);
    let reads = training.reads.get();
    let mut out = vec![99.; 2];
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        op.matvec_into(&vec![1.; 2], &mut out).unwrap();
    }));
    assert!(result.is_err());
    assert_eq!(out, vec![99.; 2]);
    assert_eq!(training.reads.get(), reads);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        op.matvec(&vec![1.; 2]).unwrap();
    }));
    assert!(result.is_err());
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        op.mat_transpose_vec(&vec![1.; 3]).unwrap();
    }));
    assert!(result.is_err());
    assert_eq!(training.reads.get(), reads);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn empty_and_repeated_row_chains_need_no_design_workspace() {
    for (nrows, ncols) in [(0, 3), (4, 0), (0, 0)] {
        let data = Dense::new(nrows, ncols, vec![]);
        let recipe = RowNormalization::robust().then(RowNormalization::standardize());
        let op = recipe.fit_apply(&data).unwrap();
        let mut forward = vec![99.; nrows];
        op.matvec_into(&vec![1.; ncols], &mut forward).unwrap();
        assert_eq!(forward, vec![0.; nrows]);
        let mut transpose = vec![99.; ncols];
        op.mat_transpose_vec_into(&vec![1.; nrows], &mut transpose)
            .unwrap();
        assert_eq!(transpose, vec![0.; ncols]);
        assert_eq!(data.reads.get(), 0);
    }
}

#[test]
fn fused_f32_pipeline_preserves_saved_stages_and_coefficients() {
    use lazymatrix::{MatTransposeVecScaledInto, MatVecScaledInto};
    let data = Dense::new(2, 3, vec![1_f32, 3., 8., -2., 5., 3.]);
    let recipe = RowNormalization::standardize().then(ColumnNormalization::standardize());
    let op = recipe.fit_apply(&data).unwrap();
    let x = vec![1_f32, -2., 3.];
    let u = vec![0.5_f32, 2.];
    let mut out = vec![3_f32; 2];
    let mut out_t = vec![3_f32; 3];
    let expected = op.matvec(&x).unwrap();
    let expected_t = op.mat_transpose_vec(&u).unwrap();
    op.matvec_scaled_into(-2., &x, 0.5, &mut out).unwrap();
    op.mat_transpose_vec_scaled_into(-2., &u, 0.5, &mut out_t)
        .unwrap();
    let mut scratch = vec![f32::NAN; 2];
    let mut scratch_t = vec![f32::NAN; 3];
    let mut workspace_out = vec![3_f32; 2];
    let mut workspace_out_t = vec![3_f32; 3];
    op.matvec_scaled_with_workspace(-2., &x, 0.5, &mut workspace_out, &mut scratch)
        .unwrap();
    op.mat_transpose_vec_scaled_with_workspace(-2., &u, 0.5, &mut workspace_out_t, &mut scratch_t)
        .unwrap();
    for (actual, expected) in out
        .iter()
        .chain(&out_t)
        .chain(&workspace_out)
        .chain(&workspace_out_t)
        .zip(expected.iter().chain(&expected_t).cycle())
    {
        approx::assert_relative_eq!(*actual, -2. * expected + 1.5, epsilon = 1e-6);
    }
}

#[cfg(all(feature = "parallel", feature = "ndarray_all"))]
#[path = "common/backend_aliases.rs"]
mod backend_aliases;

#[cfg(all(feature = "parallel", feature = "ndarray_all"))]
#[test]
fn large_pipelines_preserve_fitting_products_and_view_coordinates() {
    use backend_aliases::ndarray::Array2;
    use lazymatrix::{
        Execution, MatMatInto, MatTransposeMatInto, MatTransposeVecScaledInto, MatVecScaledInto,
        RectangularProducts, WeightedColumnSumsInto, WeightedGramInto,
    };

    fn close(a: impl IntoIterator<Item = f64>, b: impl IntoIterator<Item = f64>) {
        let (a, b): (Vec<_>, Vec<_>) = (a.into_iter().collect(), b.into_iter().collect());
        assert_eq!(a.len(), b.len());
        for (a, b) in a.into_iter().zip(b) {
            approx::assert_relative_eq!(a, b, epsilon = 1e-10, max_relative = 1e-10);
        }
    }

    fn products<O>(op: &O)
    where
        O: MatrixShape
            + MatVecInto<Vec<f64>, Vec<f64>>
            + MatTransposeVecInto<Vec<f64>, Vec<f64>>
            + MatMatInto<f64>
            + MatTransposeMatInto<f64>
            + WeightedColumnSumsInto<f64>
            + WeightedGramInto<f64>
            + RectangularProducts<Scalar = f64>,
        O::Error: std::fmt::Debug,
    {
        let serial = op.with_execution(Execution::serial());
        let (n, p) = (op.nrows(), op.ncols());
        let vector = |len| {
            (0..len)
                .map(|i| (i % 7) as f64 / 8. - 0.25)
                .collect::<Vec<_>>()
        };
        let (x, weights) = (vector(p), vector(n));
        let mut y = vec![0.; n];
        let mut t = vec![0.; p];
        let (mut sy, mut st) = (y.clone(), t.clone());
        op.matvec_into(&x, &mut y).unwrap();
        serial.matvec_into(&x, &mut sy).unwrap();
        close(y.iter().copied(), sy.iter().copied());
        op.mat_transpose_vec_into(&weights, &mut t).unwrap();
        serial.mat_transpose_vec_into(&weights, &mut st).unwrap();
        close(t.iter().copied(), st.iter().copied());

        for transpose in [false, true] {
            let (rows, depth) = if transpose { (p, n) } else { (n, p) };
            let rhs = Array2::from_shape_fn((depth, 19), |(i, k)| ((i + k) % 17) as f64 / 32.);
            let mut a = Array2::zeros((rows, 19));
            let mut b = a.clone();
            if transpose {
                op.mat_transpose_mat_into(&rhs, &mut a).unwrap();
                serial.mat_transpose_mat_into(&rhs, &mut b).unwrap();
            } else {
                op.matmat_into(&rhs, &mut a).unwrap();
                serial.matmat_into(&rhs, &mut b).unwrap();
            }
            close(a.iter().copied(), b.iter().copied());
        }

        op.weighted_column_sums_into(&weights, &mut t).unwrap();
        serial.weighted_column_sums_into(&weights, &mut st).unwrap();
        close(t.iter().copied(), st.iter().copied());
        let mut gram = Array2::zeros((p, p));
        let mut expected = gram.clone();
        op.weighted_gram_into(&weights, &mut gram).unwrap();
        serial.weighted_gram_into(&weights, &mut expected).unwrap();
        close(gram.iter().copied(), expected.iter().copied());

        let (rows, columns) = (3..n - 2, 2..p - 1);
        let view = lazymatrix::Submatrix::new(op, rows.clone(), columns.clone());
        let selected_serial = lazymatrix::Submatrix::new(&serial, rows.clone(), columns.clone());
        let (x, w) = (vector(columns.len()), vector(rows.len()));
        let mut a = vec![0.25; rows.len()];
        let mut b = a.clone();
        view.matvec_scaled_into(0.75, &x, -0.5, &mut a).unwrap();
        selected_serial
            .matvec_scaled_into(0.75, &x, -0.5, &mut b)
            .unwrap();
        close(a, b);
        let mut a = vec![0.125; columns.len()];
        let mut b = a.clone();
        view.mat_transpose_vec_scaled_into(-0.75, &w, 0.5, &mut a)
            .unwrap();
        selected_serial
            .mat_transpose_vec_scaled_into(-0.75, &w, 0.5, &mut b)
            .unwrap();
        close(a, b);
        let x = vec![0.0; columns.len()];
        let mut a = vec![f64::NAN; rows.len()];
        let mut b = a.clone();
        view.matvec_scaled_into(-1.0, &x, 0.0, &mut a).unwrap();
        selected_serial
            .matvec_scaled_into(-1.0, &x, 0.0, &mut b)
            .unwrap();
        assert!(a.iter().zip(b).all(|(&a, b)| a.to_bits() == b.to_bits()));
    }

    let (n, p) = (4099, 129);
    let source = Array2::from_shape_fn((n, p), |(i, j)| 1e12 + ((i * 3 + j * 7) % 19) as f64 / 8.);
    let rows = RowNormalization::standardize();
    let cols = ColumnNormalization::standardize();
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            products(&rows.fit_apply(&source).unwrap());
            let recipe = rows.then(cols).then(rows);
            let automatic = recipe.fit(&source).unwrap();
            let serial = recipe
                .fit(&source.view().with_execution(Execution::serial()))
                .unwrap();
            assert_eq!(automatic.first().next(), serial.first().next());
            close(
                automatic
                    .next()
                    .parameters()
                    .scales()
                    .unwrap()
                    .iter()
                    .copied(),
                serial.next().parameters().scales().unwrap().iter().copied(),
            );
            let validation = source.slice(backend_aliases::ndarray::s![..;-1, ..;-1]);
            let a = automatic.view().for_new_samples(validation).unwrap();
            let b = serial
                .view()
                .for_new_samples(validation.with_execution(Execution::serial()))
                .unwrap();
            close(
                a.normalization()
                    .next()
                    .parameters()
                    .scales()
                    .unwrap()
                    .iter()
                    .copied(),
                b.normalization()
                    .next()
                    .parameters()
                    .scales()
                    .unwrap()
                    .iter()
                    .copied(),
            );
            products(&a);

            #[cfg(feature = "sprs_all")]
            {
                let mut sparse = backend_aliases::sprs::TriMat::new((n, p));
                for i in 0..n {
                    for j in 0..p {
                        if (i * 3 + j * 7) % 10 < 6 {
                            sparse.add_triplet(i, j, ((i + j) % 13) as f64 / 8. - 0.5);
                        }
                    }
                }
                products(&rows.fit_apply(sparse.to_csr::<usize>()).unwrap());
                let csc = sparse.to_csc::<usize>();
                let recipe = cols.then(ColumnNormalization::new(Centering::None, Scaling::L2));
                let fit = recipe.fit(&csc).unwrap();
                let expected = recipe
                    .fit(&(&csc).with_execution(Execution::serial()))
                    .unwrap();
                close(
                    fit.next().scales().unwrap().iter().copied(),
                    expected.next().scales().unwrap().iter().copied(),
                );
                products(&fit.apply_frozen(csc));
            }
        });
}

#[cfg(feature = "parallel")]
#[test]
fn serial_policy_keeps_each_chain_stage_on_the_calling_thread() {
    use lazymatrix::{Execution, MatrixOwned, WeightedGramInto};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Probe(AtomicUsize);
    impl MatrixShape for Probe {
        fn nrows(&self) -> usize {
            4109
        }
        fn ncols(&self) -> usize {
            67
        }
    }
    impl MatrixErrorType for Probe {
        type Error = Infallible;
    }
    impl MatrixRead<f64> for Probe {
        fn get(&self, i: usize, j: usize) -> f64 {
            ((i * 3 + j * 7) % 17) as f64 / 8.
        }
        fn with_shared_read(&self, visit: &mut dyn FnMut(&(dyn MatrixRead<f64> + Sync))) {
            self.0.fetch_add(1, Ordering::Relaxed);
            visit(self);
        }
    }

    let data = Probe(AtomicUsize::new(0));
    let rows = RowNormalization::standardize();
    let recipe = rows.then(ColumnNormalization::standardize()).then(rows);
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            let fit = recipe.fit(&data).unwrap();
            let shares = data.0.swap(0, Ordering::Relaxed);
            assert_eq!(shares, 3);
            let serial = (&data).with_execution(Execution::serial());
            let nested = (&serial).with_execution(Execution::default());
            recipe.fit(&nested).unwrap();
            fit.view().for_new_samples(&nested).unwrap();
            assert_eq!(data.0.swap(0, Ordering::Relaxed), 0);

            let op = fit.for_new_samples(&data).unwrap();
            assert_eq!(data.0.swap(0, Ordering::Relaxed), 2);
            let x = vec![1.; op.ncols()];
            let mut y = vec![0.; op.nrows()];
            (&op)
                .with_execution(Execution::serial())
                .matvec_into(&x, &mut y)
                .unwrap();
            let w = vec![1.; op.nrows()];
            let mut gram = Dense::zeros(op.ncols(), op.ncols());
            op.weighted_gram_with_execution(&w, &mut gram, &Execution::serial())
                .unwrap();
            assert_eq!(data.0.swap(0, Ordering::Relaxed), 0);
            op.matvec_into(&x, &mut y).unwrap();
            assert_eq!(data.0.swap(0, Ordering::Relaxed), 1);
        });
}
