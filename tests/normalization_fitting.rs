//! Fitting and application work for external consumers without backend dependencies.

use std::{cell::Cell, convert::Infallible};

mod dense_rows {
    include!("common/dense_rows.rs");
}
dense_rows::implement!(Dense<F>);

use lazymatrix::{
    Centering, ColumnNormalization, ColumnNormalizationFitError, ColumnNormalizationOverrides,
    ColumnNormalizationParams, ColumnNormalizationParamsError, ColumnNormalizationParamsView,
    ColumnNormalizationStats, ColumnStats, LazyMatrix, MatTransposeVecInto, MatVecInto,
    MatrixErrorType, MatrixRead, MatrixShape, NormalizationParams, NormalizationRecipe,
    QuantileRange, RowNormalization, RowNormalizationParams, RowNormalizationParamsView, Scalar,
    Scaling,
};

struct Statistics<F> {
    centers: Vec<F>,
    scales: Vec<F>,
    calls: Cell<usize>,
    serial: Cell<Option<bool>>,
}

impl<F> MatrixShape for Statistics<F> {
    fn nrows(&self) -> usize {
        2
    }

    fn ncols(&self) -> usize {
        2
    }
}

impl<F> MatrixErrorType for Statistics<F> {
    type Error = Infallible;
}

macro_rules! unused_statistics {
    ($scalar:ty; $($name:ident $(($arg:ident: $ty:ty))?),* $(,)?) => {
        $(fn $name(&self $(, $arg: $ty)?) -> Result<Vec<$scalar>, Self::Error> {
            $(let _ = $arg;)?
            panic!("fitting must use the combined statistics hook");
        })*
    };
}

impl<F: Scalar> ColumnStats<F> for Statistics<F> {
    fn normalization_stats_with_execution(
        &self,
        spec: ColumnNormalization,
        execution: &lazymatrix::Execution,
    ) -> Result<ColumnNormalizationStats<F>, Self::Error> {
        self.serial.set(Some(execution.is_serial()));
        self.normalization_stats(spec)
    }

    fn normalization_stats(
        &self,
        spec: ColumnNormalization,
    ) -> Result<ColumnNormalizationStats<F>, Self::Error> {
        assert_eq!(spec, ColumnNormalization::standardize());
        self.calls.set(self.calls.get() + 1);
        Ok((Some(self.centers.clone()), Some(self.scales.clone())))
    }

    unused_statistics!(F;
        col_medians,
        col_quantile_ranges(range: QuantileRange),
        col_means,
        col_sds(df: usize),
        col_mins,
        col_ranges,
        col_maxabs,
        col_l1,
        col_l2,
        col_l1_centered(centers: &[F]),
        col_l2_centered(centers: &[F]),
        col_maxabs_centered(centers: &[F]),
    );
}

impl<F: Scalar> lazymatrix::RowStats<F> for Statistics<F> {
    fn row_normalization_stats(
        &self,
        spec: RowNormalization,
    ) -> Result<lazymatrix::RowNormalizationStats<F>, Self::Error> {
        assert_eq!(spec, RowNormalization::standardize());
        self.calls.set(self.calls.get() + 1);
        Ok((Some(self.centers.clone()), Some(self.scales.clone())))
    }
}

#[test]
fn execution_preserves_combined_scans_and_borrowed_handles() {
    use lazymatrix::Execution;

    let source = Statistics {
        centers: vec![1.0_f64; 2],
        scales: vec![2.0; 2],
        calls: Cell::new(0),
        serial: Cell::new(None),
    };
    let serial = (&source).with_execution(Execution::serial());
    assert!(serial.execution().is_serial());
    assert!(std::ptr::eq(*serial.as_inner(), &source));
    assert_eq!(source.calls.get(), 0);

    let design = ColumnNormalization::standardize()
        .fit_apply(serial)
        .unwrap();
    assert_eq!(design.normalization().centers(), Some([1.0; 2].as_slice()));
    assert_eq!(source.calls.get(), 1);
    assert_eq!(source.serial.take(), Some(true));
    let (configured, params) = design.into_parts();
    let automatic = configured.with_execution(Execution::default());
    assert!(!automatic.execution().is_serial());
    let reapplied = params.apply(&automatic);
    assert_eq!(reapplied.ncols(), 2);
    assert_eq!(source.calls.get(), 1);
    RowNormalization::standardize().fit(&automatic).unwrap();
    assert_eq!(source.calls.get(), 2);
    let recipe = ColumnNormalization::standardize();
    recipe.fit(&source).unwrap();
    assert_eq!(source.serial.take(), Some(false));
    recipe.fit(&automatic).unwrap();
    assert_eq!(source.serial.take(), Some(false));
    recipe
        .fit_with_overrides(&source, ColumnNormalizationOverrides::default())
        .unwrap();
    assert_eq!(source.serial.take(), Some(false));
    assert!(std::ptr::eq(automatic.into_inner(), &source));
}

#[test]
fn calibrated_quantile_endpoints_panic_before_reading_storage() {
    let source = Statistics {
        centers: vec![0.0_f64; 2],
        scales: vec![1.0; 2],
        calls: Cell::new(0),
        serial: Cell::new(None),
    };
    for range in [QuantileRange::new(0.0, 0.75), QuantileRange::new(0.25, 1.0)] {
        let scale = Scaling::QuantileRange {
            range,
            unit_variance: true,
        };
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                ColumnNormalization::new(lazymatrix::Centering::Median, scale).fit(&source)
            }))
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                RowNormalization::new(lazymatrix::Centering::Median, scale).fit(&source)
            }))
            .is_err()
        );
        assert_eq!(source.calls.get(), 0);
    }
}

#[test]
fn row_calibration_reuses_scans_and_preserves_zero_scale_fallback() {
    let source = Dense {
        values: [[1.0_f32, 3.0], [4.0, 4.0]],
        reads: Cell::new(0),
    };
    let raw = RowNormalization::robust().fit(&source).unwrap();
    let raw_reads = source.reads.replace(0);
    let calibrated = RowNormalization::new(
        lazymatrix::Centering::Median,
        Scaling::QuantileRange {
            range: QuantileRange::default(),
            unit_variance: true,
        },
    )
    .fit(&source)
    .unwrap();
    assert_eq!(source.reads.get(), raw_reads);
    assert_eq!(calibrated.centers(), raw.centers());
    approx::assert_relative_eq!(
        calibrated.scales().unwrap()[0],
        (1.0 / 1.3489795003921634) as f32,
        epsilon = 1e-7
    );
    assert_eq!(calibrated.scales().unwrap()[1], 1.0);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn row_fitting_forwards_shared_hooks_and_replaces_only_zero_scales() {
    let mut source = Statistics {
        centers: vec![1.0, 2.0],
        scales: vec![-0.0, f64::INFINITY],
        calls: Cell::new(0),
        serial: Cell::new(None),
    };
    let spec = RowNormalization::standardize();
    let params = spec.fit(&&source).unwrap();
    assert_eq!(params.centers().unwrap(), &[1.0, 2.0]);
    assert_eq!(params.scales().unwrap(), &[1.0, f64::INFINITY]);
    assert_eq!(source.calls.get(), 1);
    assert_eq!(spec.fit(&&mut source).unwrap(), params);
    assert_eq!(source.calls.get(), 2);
    let erased: &dyn lazymatrix::RowStats<f64, Error = Infallible> = &source;
    assert_eq!(spec.fit(erased).unwrap(), params);
    assert_eq!(source.calls.get(), 3);
}

struct Dense<F> {
    values: [[F; 2]; 2],
    reads: Cell<usize>,
}

impl<F> MatrixShape for Dense<F> {
    fn nrows(&self) -> usize {
        2
    }

    fn ncols(&self) -> usize {
        2
    }
}

impl<F> MatrixErrorType for Dense<F> {
    type Error = Infallible;
}

impl<F: Scalar> MatrixRead<F> for Dense<F> {
    fn get(&self, row: usize, column: usize) -> F {
        self.reads.set(self.reads.get() + 1);
        self.values[row][column]
    }
}

fn fit_recipe<M, P, R>(data: &M, recipe: R) -> Result<P, R::Error>
where
    M: MatrixShape + MatrixErrorType + ?Sized,
    P: NormalizationParams,
    R: NormalizationRecipe<M, P>,
{
    recipe.fit(data)
}

fn parameter_view<P: NormalizationParams>(parameters: &P) -> P::View<'_> {
    parameters.view()
}

trait StatisticsSource<F: Scalar>: ColumnStats<F> + MatrixShape {}
impl<F: Scalar> StatisticsSource<F> for Statistics<F> {}

trait DenseSource<F: Scalar>: lazymatrix::RowStats<F> {}
impl<F: Scalar> DenseSource<F> for Dense<F> {}

fn check_fitting<F: Scalar>() {
    let value = |value| F::from_f64(value).unwrap();
    let columns = {
        let source = Statistics {
            centers: vec![value(1.0), value(2.0)],
            scales: vec![-F::zero(), value(2.0)],
            calls: Cell::new(0),
            serial: Cell::new(None),
        };
        let params = ColumnNormalization::standardize().fit(&source).unwrap();
        let fitted = LazyMatrix::from_parts(&source, params);
        assert_eq!(source.calls.get(), 1);

        let generic = fit_recipe(&source, ColumnNormalization::standardize()).unwrap();
        assert_eq!(fitted.normalization(), &generic);
        let erased: &dyn StatisticsSource<F, Error = Infallible> = &source;
        assert_eq!(
            ColumnNormalization::standardize().fit(erased).unwrap(),
            generic
        );
        assert_eq!(
            fit_recipe(erased, ColumnNormalization::standardize()).unwrap(),
            generic
        );
        fitted.into_parts().1
    };
    let _: &ColumnNormalizationParams<F> = &columns;
    assert_eq!(columns.ncols(), 2);
    assert_eq!(columns.centers().unwrap(), &[value(1.0), value(2.0)]);
    assert_eq!(columns.scales().unwrap(), &[F::one(), value(2.0)]);

    let rows = {
        let source = Dense {
            values: [[value(1.0), value(3.0)], [value(10.0), value(14.0)]],
            reads: Cell::new(0),
        };
        let params = RowNormalization::standardize().fit(&source).unwrap();
        let reads = source.reads.get();
        let fitted = LazyMatrix::from_parts(&source, params);
        assert_eq!(source.reads.get(), reads);

        let generic = fit_recipe(&source, RowNormalization::standardize()).unwrap();
        assert_eq!(fitted.normalization(), &generic);
        let erased: &dyn DenseSource<F, Error = Infallible> = &source;
        assert_eq!(
            RowNormalization::standardize().fit(erased).unwrap(),
            generic
        );
        assert_eq!(
            fit_recipe(erased, RowNormalization::standardize()).unwrap(),
            generic
        );
        fitted.into_parts().1
    };
    let _: &RowNormalizationParams<F> = &rows;
    assert_eq!(rows.nrows(), 2);
    assert_eq!(rows.centers().unwrap(), &[value(2.0), value(12.0)]);
    assert_eq!(rows.scales().unwrap(), &[F::one(), value(2.0)]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn fitting_infers_f32_and_owns_parameters() {
    check_fitting::<f32>();
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn fitting_infers_f64_and_owns_parameters() {
    check_fitting::<f64>();
}

fn borrowed_columns<'a, M: MatrixShape, F: Scalar>(
    params: &'a ColumnNormalizationParams<F>,
    data: M,
) -> LazyMatrix<M, ColumnNormalizationParamsView<'a, F>> {
    params.view().apply(data)
}

fn borrowed_rows<'a, M: MatrixShape, F: Scalar>(
    params: &'a RowNormalizationParams<F>,
    data: M,
) -> LazyMatrix<M, RowNormalizationParamsView<'a, F>> {
    params.view().apply_frozen(data)
}

fn owned_columns<M: MatrixShape + ColumnStats<F>, F: Scalar>(
    recipe: ColumnNormalization,
    data: M,
) -> Result<LazyMatrix<M, ColumnNormalizationParams<F>>, M::Error> {
    recipe.fit_apply(data)
}

fn owned_rows<M: lazymatrix::RowStats<F>, F: Scalar>(
    recipe: RowNormalization,
    data: M,
) -> Result<LazyMatrix<M, RowNormalizationParams<F>>, M::Error> {
    recipe.fit_apply(data)
}

fn check_application<F: Scalar>() {
    let value = |v| F::from_f64(v).unwrap();
    let source = Statistics {
        centers: vec![value(1.0), value(2.0)],
        scales: vec![value(-2.0), value(3.0)],
        calls: Cell::new(0),
        serial: Cell::new(None),
    };
    let params = fit_recipe(&source, ColumnNormalization::standardize()).unwrap();
    let centers = params.centers().unwrap().as_ptr();
    let scales = params.scales().unwrap().as_ptr();
    let first = borrowed_columns(&params, &source);
    let second = params.view().apply(Shape(7, 2));
    let (raw, view) = first.into_parts();
    let rebuilt = LazyMatrix::from_parts(raw, view);
    for view in [rebuilt.normalization(), second.normalization()] {
        assert_eq!(view.centers().unwrap().as_ptr(), centers);
        assert_eq!(view.scales().unwrap().as_ptr(), scales);
        assert_eq!(view.ncols(), 2);
    }
    let (ncols, c, s) = view.into_parts();
    assert_eq!(ncols, 2);
    assert_eq!(c.unwrap().as_ptr(), centers);
    assert_eq!(s.unwrap().as_ptr(), scales);
    assert_eq!(source.calls.get(), 1);
    let moved = params.apply(&source);
    assert_eq!(moved.normalization().centers().unwrap().as_ptr(), centers);
    assert_eq!(moved.normalization().scales().unwrap().as_ptr(), scales);
    let fitted = owned_columns(ColumnNormalization::standardize(), source).unwrap();
    assert_eq!(fitted.data().calls.get(), 2);

    let mut source = Dense {
        values: [[value(1.0), value(3.0)], [value(10.0), value(14.0)]],
        reads: Cell::new(0),
    };
    let params = fit_recipe(&source, RowNormalization::standardize()).unwrap();
    let reads = source.reads.get();
    let centers = params.centers().unwrap().as_ptr();
    let scales = params.scales().unwrap().as_ptr();
    let first = borrowed_rows(&params, &source);
    let second = params.view().apply_frozen(Shape(2, 7));
    assert_eq!(first.normalization().centers().unwrap().as_ptr(), centers);
    assert_eq!(second.normalization().scales().unwrap().as_ptr(), scales);
    assert_eq!(source.reads.get(), reads);
    let mut forward = vec![F::nan(); 2];
    let mut transpose = vec![F::nan(); 2];
    first
        .matvec_into(&vec![F::one(), value(2.0)], &mut forward)
        .unwrap();
    first
        .mat_transpose_vec_into(&vec![F::one(), value(2.0)], &mut transpose)
        .unwrap();
    assert_eq!(forward, vec![F::one(); 2]);
    assert_eq!(transpose, vec![value(-3.0), value(3.0)]);
    let after_products = source.reads.get();
    let (_, view) = first.into_parts();
    let (nrows, c, s) = view.into_parts();
    assert_eq!(nrows, 2);
    assert_eq!(c.unwrap().as_ptr(), centers);
    assert_eq!(s.unwrap().as_ptr(), scales);
    assert_eq!(source.reads.get(), after_products);
    let moved = params.apply_frozen(&mut source);
    assert_eq!(moved.normalization().centers().unwrap().as_ptr(), centers);
    assert_eq!(moved.normalization().scales().unwrap().as_ptr(), scales);
    assert_eq!(moved.data().reads.get(), after_products);
    let fitted = owned_rows(RowNormalization::standardize(), source).unwrap();
    assert_eq!(fitted.data().reads.get(), after_products + reads);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn application_infers_f32_and_shares_or_moves_vectors() {
    check_application::<f32>();
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn application_infers_f64_and_shares_or_moves_vectors() {
    check_application::<f64>();
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn parameter_parts_preserve_identity_dimensions_and_owned_vectors() {
    for dimension in [0, 7] {
        let columns = ColumnNormalizationParams::<f64>::from_parts(dimension, None, None);
        assert_eq!(
            parameter_view(&columns).into_parts(),
            (dimension, None, None)
        );
        let (ncols, centers, scales) = columns.into_parts();
        let rebuilt = ColumnNormalizationParams::from_parts(ncols, centers, scales);
        assert_eq!(rebuilt.ncols(), dimension);
        assert_eq!(rebuilt.view().apply(Shape(3, dimension)).ncols(), dimension);

        let rows = RowNormalizationParams::<f32>::from_parts(dimension, None, None);
        assert_eq!(parameter_view(&rows).into_parts(), (dimension, None, None));
        let (nrows, centers, scales) = rows.into_parts();
        let rebuilt = RowNormalizationParams::from_parts(nrows, centers, scales);
        assert_eq!(rebuilt.nrows(), dimension);
        assert_eq!(
            rebuilt.view().apply_frozen(Shape(dimension, 3)).nrows(),
            dimension
        );
    }

    let centers = vec![1., 2.];
    let scales = vec![-2., 3.];
    let centers_pointer = centers.as_ptr();
    let scales_pointer = scales.as_ptr();
    let columns = ColumnNormalizationParams::from_parts(2, Some(centers), Some(scales));
    let (ncols, centers, scales) = columns.into_parts();
    assert_eq!(ncols, 2);
    assert_eq!(centers.as_ref().unwrap().as_ptr(), centers_pointer);
    assert_eq!(scales.as_ref().unwrap().as_ptr(), scales_pointer);
    let columns = ColumnNormalizationParams::from_parts(ncols, centers, scales);
    assert_eq!(
        parameter_view(&columns).centers().unwrap().as_ptr(),
        centers_pointer
    );
    assert_eq!(
        parameter_view(&columns).scales().unwrap().as_ptr(),
        scales_pointer
    );
}

struct Shape(usize, usize);

impl MatrixShape for Shape {
    fn nrows(&self) -> usize {
        self.0
    }
    fn ncols(&self) -> usize {
        self.1
    }
}

impl MatrixErrorType for Shape {
    type Error = Infallible;
}

struct FirstRow;

impl<M, F> NormalizationRecipe<M, ColumnNormalizationParams<F>> for FirstRow
where
    M: MatrixRead<F> + MatrixErrorType + ?Sized,
    F: Scalar,
{
    type Error = Infallible;

    fn fit(self, data: &M) -> Result<ColumnNormalizationParams<F>, Self::Error> {
        let centers = (0..data.ncols())
            .map(|j| {
                if data.nrows() == 0 {
                    F::zero()
                } else {
                    data.get(0, j)
                }
            })
            .collect();
        Ok(ColumnNormalizationParams::from_parts(
            data.ncols(),
            Some(centers),
            None,
        ))
    }
}

struct FirstColumn;

impl<M, F> NormalizationRecipe<M, RowNormalizationParams<F>> for FirstColumn
where
    M: MatrixRead<F> + MatrixErrorType + ?Sized,
    F: Scalar,
{
    type Error = Infallible;

    fn fit(self, data: &M) -> Result<RowNormalizationParams<F>, Self::Error> {
        let centers = (0..data.nrows())
            .map(|i| {
                if data.ncols() == 0 {
                    F::zero()
                } else {
                    data.get(i, 0)
                }
            })
            .collect();
        Ok(RowNormalizationParams::from_parts(
            data.nrows(),
            Some(centers),
            None,
        ))
    }
}

fn check_custom_recipes<F: Scalar>() {
    let value = |v| F::from_f64(v).unwrap();
    let mut source = Dense {
        values: [[value(1.), value(3.)], [value(10.), value(14.)]],
        reads: Cell::new(0),
    };
    let columns = fit_recipe(&source, FirstRow).unwrap();
    assert_eq!(columns.centers().unwrap(), &[value(1.), value(3.)]);
    assert!(columns.scales().is_none());
    assert_eq!(
        LazyMatrix::new(&source, FirstRow).unwrap().normalization(),
        &columns
    );
    let columns = FirstRow.fit_apply(&mut source).unwrap();
    assert_eq!(
        columns.normalization().centers().unwrap(),
        &[value(1.), value(3.)]
    );

    let rows = fit_recipe(&source, FirstColumn).unwrap();
    assert_eq!(rows.centers().unwrap(), &[value(1.), value(10.)]);
    assert!(rows.scales().is_none());
    assert_eq!(
        LazyMatrix::new(&source, FirstColumn)
            .unwrap()
            .normalization(),
        &rows
    );
    source.reads.set(0);
    let rows = FirstColumn.fit_apply(source).unwrap();
    assert_eq!(rows.data().reads.get(), 2);
    let mut out = vec![F::nan(); 2];
    rows.matvec_into(&vec![value(2.), value(3.)], &mut out)
        .unwrap();
    assert_eq!(out, vec![value(6.), value(12.)]);
    rows.mat_transpose_vec_into(&vec![value(2.), value(3.)], &mut out)
        .unwrap();
    assert_eq!(out, vec![F::zero(), value(16.)]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn custom_recipes_infer_f32_without_builtin_fitting_capabilities() {
    check_custom_recipes::<f32>();
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn custom_recipes_infer_f64_without_builtin_fitting_capabilities() {
    check_custom_recipes::<f64>();
}

struct Precomputed<P>(P);

impl<M: MatrixErrorType + ?Sized, P: NormalizationParams> NormalizationRecipe<M, P>
    for Precomputed<P>
{
    type Error = Infallible;

    fn fit(self, _: &M) -> Result<P, Self::Error> {
        Ok(self.0)
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn custom_recipes_can_return_borrowed_parameters_and_chains() {
    let columns = ColumnNormalizationParams::from_parts(2, Some(vec![1., 3.]), None);
    let rows = RowNormalizationParams::from_parts(2, None, Some(vec![-2., 4.]));
    let lazy = Precomputed(columns.view()).fit_apply(Shape(2, 2)).unwrap();
    assert_eq!(
        lazy.normalization().centers().unwrap().as_ptr(),
        columns.centers().unwrap().as_ptr()
    );
    let lazy = LazyMatrix::new(Shape(2, 2), Precomputed(rows.view())).unwrap();
    assert_eq!(
        lazy.normalization().scales().unwrap().as_ptr(),
        rows.scales().unwrap().as_ptr()
    );

    let row_stage = lazymatrix::FittedRowNormalization::from_parts(
        RowNormalization::standardize(),
        rows.view(),
    );
    let params = lazymatrix::NormalizationChainParams::from_parts(row_stage, columns.view());
    let lazy = Precomputed(params).fit_apply(Shape(2, 2)).unwrap();
    assert_eq!(lazy.normalization().first().parameters(), &rows.view());
    assert_eq!(lazy.normalization().next(), &columns.view());
}

#[test]
fn custom_recipes_validate_dimensions_when_building_operators() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let source = Dense {
        values: [[1., 2.], [3., 4.]],
        reads: Cell::new(0),
    };
    let columns = ColumnNormalizationParams::<f64>::from_parts(3, None, None);
    let rows = RowNormalizationParams::<f64>::from_parts(3, None, None);
    for apply in [false, true] {
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                if apply {
                    Precomputed(columns.view()).fit_apply(&source).unwrap();
                } else {
                    LazyMatrix::new(&source, Precomputed(columns.view())).unwrap();
                }
            }))
            .is_err()
        );
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                if apply {
                    Precomputed(rows.view()).fit_apply(&source).unwrap();
                } else {
                    LazyMatrix::new(&source, Precomputed(rows.view())).unwrap();
                }
            }))
            .is_err()
        );
    }
    assert_eq!(source.reads.get(), 0);
}

#[test]
fn application_checks_the_fitted_axis_without_reading_data() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    for n in [0, 2] {
        for active in [false, true] {
            let centers = active.then(|| vec![-0.0; n]);
            let scales = active.then(|| vec![-2.0; n]);
            let columns =
                ColumnNormalizationParams::<f64>::from_parts(n, centers.clone(), scales.clone());
            let rows = RowNormalizationParams::<f64>::from_parts(n, centers, scales);
            let column_view = columns.view();
            let row_view = rows.view();
            assert_eq!(column_view.apply(Shape(7, n)).nrows(), 7);
            assert_eq!(row_view.apply_frozen(Shape(n, 7)).ncols(), 7);
            assert!(catch_unwind(AssertUnwindSafe(|| column_view.apply(Shape(n, n + 1)))).is_err());
            assert!(
                catch_unwind(AssertUnwindSafe(|| row_view.apply_frozen(Shape(n + 1, n)))).is_err()
            );
            assert!(catch_unwind(AssertUnwindSafe(|| columns.apply(Shape(n, n + 1)))).is_err());
            assert!(catch_unwind(AssertUnwindSafe(|| rows.apply_frozen(Shape(n + 1, n)))).is_err());
        }
    }
}

#[test]
fn views_preserve_explicit_ieee_values() {
    let centers = vec![-0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
    let scales = vec![-2.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
    let columns =
        ColumnNormalizationParams::try_from_parts(4, Some(centers.clone()), Some(scales.clone()))
            .unwrap();
    let rows = RowNormalizationParams::from_parts(4, Some(centers.clone()), Some(scales.clone()));
    let c = columns.view().apply(Shape(3, 4));
    let r = rows.view().apply_frozen(Shape(4, 3));
    for (actual, expected) in [
        (c.normalization().centers(), &centers),
        (c.normalization().scales(), &scales),
        (r.normalization().centers(), &centers),
        (r.normalization().scales(), &scales),
    ] {
        assert_eq!(
            actual
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}

#[test]
fn supplied_column_parts_are_checked_before_fitting() {
    use ColumnNormalizationParamsError::*;

    for (centers, scales, error) in [
        (
            Some(vec![1.0]),
            None,
            CenterLength {
                expected: 2,
                actual: 1,
            },
        ),
        (
            None,
            Some(vec![1.0, 2.0, 3.0]),
            ScaleLength {
                expected: 2,
                actual: 3,
            },
        ),
        (None, Some(vec![0.0, 1.0]), ZeroScale { column: 0 }),
        (None, Some(vec![1.0, -0.0]), ZeroScale { column: 1 }),
    ] {
        assert_eq!(
            ColumnNormalizationParams::try_from_parts(2, centers.clone(), scales.clone()),
            Err(error)
        );
        assert_eq!(
            ColumnNormalization::standardize().fit_with_overrides(
                &Failing,
                ColumnNormalizationOverrides {
                    centers: centers.as_deref(),
                    scales: scales.as_deref(),
                },
            ),
            Err(ColumnNormalizationFitError::InvalidOverrides(error))
        );
    }

    let centers = vec![1.0, 2.0];
    let scales = vec![-3.0, 4.0];
    let (centers_ptr, scales_ptr) = (centers.as_ptr(), scales.as_ptr());
    let params = ColumnNormalizationParams::try_from_parts(2, Some(centers), Some(scales)).unwrap();
    assert_eq!(params.centers().unwrap().as_ptr(), centers_ptr);
    assert_eq!(params.scales().unwrap().as_ptr(), scales_ptr);
}

#[test]
fn fully_supplied_column_parameters_skip_fitting_and_own_values() {
    let recipe = ColumnNormalization::new(
        Centering::Mean,
        Scaling::QuantileRange {
            range: QuantileRange::new(0.0, 1.0),
            unit_variance: true,
        },
    );
    let params = {
        let centers = [-0.0_f32, f32::NAN];
        let scales = [-2.0_f32, f32::INFINITY];
        recipe
            .fit_with_overrides(
                &Failing,
                ColumnNormalizationOverrides {
                    centers: Some(&centers),
                    scales: Some(&scales),
                },
            )
            .unwrap()
    };
    assert_eq!(params.centers().unwrap()[0].to_bits(), (-0.0_f32).to_bits());
    assert!(params.centers().unwrap()[1].is_nan());
    assert_eq!(params.scales(), Some([-2.0, f32::INFINITY].as_slice()));

    let inactive = ColumnNormalization::default()
        .fit_with_overrides(&Failing, ColumnNormalizationOverrides::<f32>::default())
        .unwrap();
    assert_eq!(inactive.into_parts(), (2, None, None));
}

struct RequestedStatistics {
    expected: ColumnNormalization,
    result: ColumnNormalizationStats<f32>,
}

impl MatrixShape for RequestedStatistics {
    fn nrows(&self) -> usize {
        3
    }

    fn ncols(&self) -> usize {
        2
    }
}

impl MatrixErrorType for RequestedStatistics {
    type Error = Infallible;
}

impl ColumnStats<f32> for RequestedStatistics {
    fn normalization_stats(
        &self,
        spec: ColumnNormalization,
    ) -> Result<ColumnNormalizationStats<f32>, Self::Error> {
        assert_eq!(spec, self.expected);
        Ok(self.result.clone())
    }

    unused_statistics!(f32;
        col_medians, col_quantile_ranges(range: QuantileRange), col_means,
        col_sds(df: usize), col_mins, col_ranges, col_maxabs, col_l1, col_l2,
        col_l1_centered(centers: &[f32]), col_l2_centered(centers: &[f32]),
        col_maxabs_centered(centers: &[f32]),
    );
}

#[test]
fn partial_overrides_request_only_unsupplied_statistics() {
    let recipe = ColumnNormalization::standardize();
    let centers = [1.0_f32, 2.0];
    let scales = [3.0_f32, -4.0];
    let source = RequestedStatistics {
        expected: ColumnNormalization::new(Centering::None, Scaling::Sd { df: 0 }),
        result: (None, Some(vec![-0.0, f32::INFINITY])),
    };
    let params = recipe
        .fit_with_overrides(
            &source,
            ColumnNormalizationOverrides {
                centers: Some(&centers),
                scales: None,
            },
        )
        .unwrap();
    assert_eq!(params.centers(), Some(centers.as_slice()));
    assert_eq!(params.scales(), Some([1.0, f32::INFINITY].as_slice()));

    let source = RequestedStatistics {
        expected: ColumnNormalization::new(Centering::Mean, Scaling::None),
        result: (Some(centers.to_vec()), None),
    };
    let params = recipe
        .fit_with_overrides(
            &source,
            ColumnNormalizationOverrides {
                centers: None,
                scales: Some(&scales),
            },
        )
        .unwrap();
    assert_eq!(params.centers(), Some(centers.as_slice()));
    assert_eq!(params.scales(), Some(scales.as_slice()));
}

#[test]
fn override_fitting_reports_malformed_statistics_and_backend_errors() {
    let recipe = ColumnNormalization::standardize();
    for (centers, scales) in [(Some(vec![1.0]), None), (None, Some(vec![1.0; 3]))] {
        let expected = ColumnNormalizationFitError::InvalidStatistics {
            expected_centers: Some(2),
            actual_centers: centers.as_ref().map(Vec::len),
            expected_scales: Some(2),
            actual_scales: scales.as_ref().map(Vec::len),
        };
        let source = RequestedStatistics {
            expected: recipe,
            result: (centers, scales),
        };
        assert_eq!(
            recipe.fit_with_overrides(&source, ColumnNormalizationOverrides::default()),
            Err(expected)
        );
    }

    let source = RequestedStatistics {
        expected: ColumnNormalization::new(Centering::Mean, Scaling::None),
        result: (Some(vec![1.0; 2]), Some(vec![1.0; 2])),
    };
    assert_eq!(
        recipe.fit_with_overrides(
            &source,
            ColumnNormalizationOverrides {
                centers: None,
                scales: Some(&[2.0, 3.0]),
            },
        ),
        Err(ColumnNormalizationFitError::InvalidStatistics {
            expected_centers: Some(2),
            actual_centers: Some(2),
            expected_scales: None,
            actual_scales: Some(2),
        })
    );

    let error = recipe
        .fit_with_overrides(&Failing, ColumnNormalizationOverrides::<f32>::default())
        .unwrap_err();
    assert_eq!(error, ColumnNormalizationFitError::Backend(ReadError));
    assert!(std::error::Error::source(&error).unwrap().is::<ReadError>());
}

#[derive(Debug, PartialEq)]
struct ReadError;

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("injected read failure")
    }
}
impl std::error::Error for ReadError {}

#[derive(Debug, PartialEq)]
enum FitError<E> {
    TooFewRows,
    Backend(E),
}

impl<E: std::fmt::Display> std::fmt::Display for FitError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooFewRows => f.write_str("too few training rows"),
            Self::Backend(error) => error.fmt(f),
        }
    }
}

impl<E: std::error::Error> std::error::Error for FitError<E> {}

struct MinimumRows(usize);

impl<M, F> NormalizationRecipe<M, ColumnNormalizationParams<F>> for MinimumRows
where
    M: ColumnStats<F> + MatrixShape + ?Sized,
    F: Scalar,
{
    type Error = FitError<M::Error>;

    fn fit(self, data: &M) -> Result<ColumnNormalizationParams<F>, Self::Error> {
        if data.nrows() < self.0 {
            return Err(FitError::TooFewRows);
        }
        ColumnNormalization::standardize()
            .fit(data)
            .map_err(FitError::Backend)
    }
}

#[derive(Debug)]
struct Failing;

impl MatrixShape for Failing {
    fn nrows(&self) -> usize {
        2
    }
    fn ncols(&self) -> usize {
        2
    }
}
impl MatrixErrorType for Failing {
    type Error = ReadError;
}
impl<F: Scalar> ColumnStats<F> for Failing {
    fn normalization_stats(
        &self,
        _: ColumnNormalization,
    ) -> Result<ColumnNormalizationStats<F>, ReadError> {
        Err(ReadError)
    }
    unused_statistics!(F;
        col_medians, col_quantile_ranges(range: QuantileRange), col_means,
        col_sds(df: usize), col_mins, col_ranges, col_maxabs, col_l1, col_l2,
        col_l1_centered(centers: &[F]), col_l2_centered(centers: &[F]),
        col_maxabs_centered(centers: &[F]),
    );
}
impl MatVecInto<Vec<f64>> for Failing {
    fn matvec_into(&self, _: &Vec<f64>, out: &mut Vec<f64>) -> Result<(), ReadError> {
        out[0] = 42.0;
        Err(ReadError)
    }
}
impl<F: Scalar> lazymatrix::RowStats<F> for Failing {
    fn row_normalization_stats(
        &self,
        _: RowNormalization,
    ) -> Result<lazymatrix::RowNormalizationStats<F>, ReadError> {
        Err(ReadError)
    }
}

#[test]
fn custom_fitting_errors_wrap_backend_failures_and_leave_product_errors_unchanged() {
    let source = Statistics {
        centers: vec![1., 2.],
        scales: vec![1., 2.],
        calls: Cell::new(0),
        serial: Cell::new(None),
    };
    assert_eq!(
        fit_recipe(&source, MinimumRows(3)),
        Err(FitError::TooFewRows)
    );
    assert!(matches!(
        LazyMatrix::new(&source, MinimumRows(3)),
        Err(FitError::TooFewRows)
    ));
    assert!(matches!(
        MinimumRows(3).fit_apply(&source),
        Err(FitError::TooFewRows)
    ));
    assert_eq!(source.calls.get(), 0);

    let fitted: Result<ColumnNormalizationParams<f32>, _> = fit_recipe(&Failing, MinimumRows(2));
    assert_eq!(fitted, Err(FitError::Backend(ReadError)));
    let fitted: Result<LazyMatrix<_, ColumnNormalizationParams<f64>>, _> =
        MinimumRows(2).fit_apply(Failing);
    assert!(matches!(fitted, Err(FitError::Backend(ReadError))));

    let lazy = MinimumRows(2).fit_apply(source).unwrap();
    assert_eq!(lazy.data().calls.get(), 1);
    let (_, params) = lazy.into_parts();
    let lazy = Precomputed(params).fit_apply(Failing).unwrap();
    let mut out = vec![99.; 2];
    let product: Result<(), ReadError> = lazy.matvec_into(&vec![1.; 2], &mut out);
    assert_eq!(product, Err(ReadError));
}

macro_rules! failing_row_product {
    ($method:ident) => {
        fn $method<
            X: lazymatrix::VectorView<F> + ?Sized,
            Y: lazymatrix::VectorViewMut<F> + ?Sized,
        >(
            &self,
            x: &X,
            centers: Option<&[F]>,
            scales: Option<&[F]>,
            out: &mut Y,
        ) -> Result<(), ReadError> {
            assert_eq!(x.len(), 2);
            assert_eq!(out.len(), 2);
            if let Some(c) = centers {
                assert_eq!(c.len(), 2);
            }
            if let Some(s) = scales {
                assert_eq!(s.len(), 2);
                assert!(s.iter().all(|&v| v != F::zero()));
            }
            out.set(0, F::from_u32(42).unwrap());
            Err(ReadError)
        }
    };
}
impl<F: Scalar> lazymatrix::RowNormalizationKernel<F> for Failing {
    failing_row_product!(row_normalized_matvec_into);
    failing_row_product!(row_normalized_transpose_into);
}
impl MatTransposeVecInto<Vec<f64>> for Failing {
    fn mat_transpose_vec_into(&self, _: &Vec<f64>, out: &mut Vec<f64>) -> Result<(), ReadError> {
        out[0] = 42.0;
        Err(ReadError)
    }
}

#[test]
fn fitting_and_borrowed_products_preserve_backend_errors() {
    let recipe = ColumnNormalization::standardize();
    let fitted: Result<ColumnNormalizationParams<f32>, _> = recipe.fit(&Failing);
    assert_eq!(fitted.unwrap_err(), ReadError);
    let fitted: Result<LazyMatrix<_, ColumnNormalizationParams<f64>>, _> =
        recipe.fit_apply(Failing);
    assert_eq!(fitted.unwrap_err(), ReadError);
    let params = ColumnNormalizationParams::from_parts(2, Some(vec![3.0; 2]), Some(vec![2.0; 2]));
    let lazy = params.view().apply(Failing);
    let mut out = vec![99.0; 2];
    assert_eq!(lazy.matvec_into(&vec![1.0; 2], &mut out), Err(ReadError));
    assert_eq!(out, vec![42.0, 99.0]);
    out.fill(99.0);
    assert_eq!(
        lazy.mat_transpose_vec_into(&vec![1.0; 2], &mut out),
        Err(ReadError)
    );
    assert_eq!(out, vec![42.0, 99.0]);
    let recipe = RowNormalization::standardize();
    let fitted: Result<RowNormalizationParams<f32>, _> = recipe.fit(&Failing);
    assert_eq!(fitted.unwrap_err(), ReadError);
    let fitted: Result<LazyMatrix<_, RowNormalizationParams<f64>>, _> = recipe.fit_apply(Failing);
    assert_eq!(fitted.unwrap_err(), ReadError);
    let params = RowNormalizationParams::from_parts(2, Some(vec![3.0; 2]), Some(vec![2.0; 2]));
    let rows = params.view().apply_frozen(Failing);
    out.fill(99.0);
    assert_eq!(rows.matvec_into(&vec![1.0; 2], &mut out), Err(ReadError));
    assert_eq!(out, vec![42.0, 99.0]);
    out.fill(99.0);
    assert_eq!(
        rows.mat_transpose_vec_into(&vec![1.0; 2], &mut out),
        Err(ReadError)
    );
    assert_eq!(out, vec![42.0, 99.0]);
}
