#[path = "common/backend_aliases.rs"]
mod backend_aliases;

#[cfg(feature = "ndarray_all")]
#[test]
fn selection_inherits_fitted_parameters_and_nests_locally() {
    use backend_aliases::ndarray::array;
    use lazymatrix::{LazyMatrix, MatTransposeVec, MatVec};
    let data = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
    let lazy = LazyMatrix::from_column_parts(data, Some(vec![1.0, 2.0, 3.0]), Some(vec![2.0; 3]));
    let view = lazy.submatrix(1..3, 1..3);
    assert!(std::ptr::eq(view.as_inner(), &lazy));
    let selected_centers = &view.as_inner().normalization().centers().unwrap()[view.column_range()];
    assert_eq!(selected_centers, [2.0, 3.0].as_slice());
    assert_eq!(
        selected_centers.as_ptr(),
        lazy.normalization().centers().unwrap()[1..].as_ptr()
    );
    assert_eq!(view.matvec(&vec![1.0, 2.0]).unwrap(), vec![4.5, 9.0]);
    assert_eq!(
        view.mat_transpose_vec(&vec![1.0, 2.0]).unwrap(),
        vec![7.5, 7.5]
    );
    let nested = view.submatrix(1..2, 0..1);
    assert_eq!(nested.matvec(&vec![2.0]).unwrap(), vec![6.0]);
}

use lazymatrix::{
    LazyMatrix, MatrixErrorType, MatrixShape, MatrixWrite, SubmatrixKernel, VectorView,
    VectorViewMut,
};
use std::cell::Cell;
use std::ops::Range;

struct FailingSource {
    calls: Cell<usize>,
}
impl MatrixShape for FailingSource {
    fn nrows(&self) -> usize {
        4
    }
    fn ncols(&self) -> usize {
        3
    }
}
impl MatrixErrorType for FailingSource {
    type Error = std::io::Error;
}
impl SubmatrixKernel<f64> for FailingSource {
    fn submatrix_matvec_into<X: VectorView<f64> + ?Sized, Y: VectorViewMut<f64> + ?Sized>(
        &self,
        _: Range<usize>,
        _: Range<usize>,
        _: Option<&[f64]>,
        _: Option<&[f64]>,
        _: f64,
        _: &X,
        _: f64,
        out: &mut Y,
    ) -> Result<(), Self::Error> {
        self.calls.set(self.calls.get() + 1);
        out.set(0, 42.0);
        Err(std::io::Error::other("read failed"))
    }
    fn submatrix_transpose_into<X: VectorView<f64> + ?Sized, Y: VectorViewMut<f64> + ?Sized>(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
        centers: Option<&[f64]>,
        scales: Option<&[f64]>,
        alpha: f64,
        x: &X,
        beta: f64,
        out: &mut Y,
    ) -> Result<(), Self::Error> {
        self.submatrix_matvec_into(rows, columns, centers, scales, alpha, x, beta, out)
    }
    fn materialize_submatrix_into<O: MatrixWrite<f64> + ?Sized>(
        &self,
        _: Range<usize>,
        _: Range<usize>,
        _: Option<&[f64]>,
        _: Option<&[f64]>,
        out: &mut O,
    ) -> Result<(), Self::Error> {
        self.calls.set(self.calls.get() + 1);
        out.set(0, 0, 42.0);
        Err(std::io::Error::other("read failed"))
    }
}

#[test]
fn invalid_ranges_and_zero_alpha_never_evaluate_the_source() {
    use lazymatrix::{MatTransposeVecScaledInto, MatVecScaledInto};
    let source = FailingSource {
        calls: Cell::new(0),
    };
    let lazy = LazyMatrix::from_column_parts(source, Some(vec![f64::NAN; 3]), Some(vec![-2.0; 3]));
    let view = lazy.submatrix(1..3, 1..3);
    let mut out = vec![f64::NAN; 2];
    view.matvec_scaled_into(0.0, &vec![f64::NAN; 2], 0.0, &mut out)
        .unwrap();
    assert_eq!(out, vec![0.0; 2]);
    out.fill(3.0);
    view.mat_transpose_vec_scaled_into(0.0, &vec![f64::NAN; 2], -2.0, &mut out)
        .unwrap();
    assert_eq!(out, vec![-6.0; 2]);
    for (rows, cols) in [
        (Range { start: 2, end: 1 }, 0..1),
        (0..5, 0..1),
        (0..1, 0..4),
        (0..0, 4..4),
    ] {
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lazy.submatrix(rows, cols)))
                .is_err()
        );
    }
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| view.submatrix(0..3, 0..1)))
            .is_err()
    );
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| view.matvec_scaled_into(
            0.0,
            &vec![0.0; 3],
            0.0,
            &mut out
        )))
        .is_err()
    );
    let mut wrong_output = vec![99.0];
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || view.mat_transpose_vec_scaled_into(0.0, &vec![0.0; 2], 0.0, &mut wrong_output)
        ))
        .is_err()
    );
    assert_eq!(wrong_output, vec![99.0]);
    assert_eq!(lazy.data().calls.get(), 0);
}

#[test]
fn product_errors_preserve_source_type_without_postprocessing() {
    use lazymatrix::{MatTransposeVecInto, MatVecInto};
    let lazy = LazyMatrix::from_column_parts(
        FailingSource {
            calls: Cell::new(0),
        },
        Some(vec![1.0; 3]),
        Some(vec![2.0; 3]),
    );
    let view = lazy.submatrix(1..3, 1..3);
    let mut out = vec![99.0; 2];
    let error: std::io::Error = view.matvec_into(&vec![1.0; 2], &mut out).unwrap_err();
    assert_eq!(error.to_string(), "read failed");
    assert_eq!(out, vec![42.0, 99.0]);
    out.fill(99.0);
    view.mat_transpose_vec_into(&vec![1.0; 2], &mut out)
        .unwrap_err();
    assert_eq!(out, vec![42.0, 99.0]);
    assert_eq!(lazy.data().calls.get(), 2);
}

#[cfg(feature = "ndarray_all")]
#[test]
fn selected_dense_entries_exclude_nonfinite_values_and_preserve_small_variations() {
    use backend_aliases::ndarray::{Array2, array, s};
    use lazymatrix::{
        MatTransposeVec, MatVec, MatVecInto, WeightedColumnSumsInto, WeightedGramInto,
    };
    let data = array![
        [f64::NAN, f64::INFINITY, f64::NAN],
        [f64::NAN, 1e12 + 0.25, 1e12 + 0.5],
        [f64::NAN, 1e12 + 0.75, 1e12 + 1.0]
    ];
    let lazy = LazyMatrix::from_column_parts(
        data.slice(s![..;-1, ..]),
        Some(vec![f64::NAN, 1e12, 1e12]),
        None,
    );
    let view = lazy.submatrix(0..2, 1..3);
    assert_eq!(view.matvec(&vec![1.0, 2.0]).unwrap(), vec![2.75, 1.25]);
    assert_eq!(
        view.mat_transpose_vec(&vec![1.0, 2.0]).unwrap(),
        vec![1.25, 2.0]
    );
    let x = array![99.0, 2.0, 99.0, 1.0];
    let mut out = array![99.0, f64::NAN, 99.0, f64::NAN];
    view.matvec_into(&x.slice(s![..;-2]), &mut out.slice_mut(s![1..;2]))
        .unwrap();
    assert_eq!(out.to_vec(), vec![99.0, 2.75, 99.0, 1.25]);
    let eager = view.to_eager::<Array2<f64>>().unwrap();
    assert_eq!(eager.data(), &array![[0.75, 1.0], [0.25, 0.5]]);
    assert_eq!(eager.matvec(&array![1.0, 2.0]).unwrap(), array![2.75, 1.25]);
    let weights = array![2.0, 99.0, -1.0, 99.0];
    let weights = weights.slice(s![..;2]);
    let mut sums = array![99.0, f64::NAN, 99.0, f64::NAN];
    view.weighted_column_sums_into(&weights, &mut sums.slice_mut(s![1..;2]))
        .unwrap();
    assert_eq!(sums, array![99.0, 1.25, 99.0, 1.5]);
    let mut gram = Array2::from_elem((4, 4), 99.0);
    view.weighted_gram_into(&weights, &mut gram.slice_mut(s![..;2, ..;2]))
        .unwrap();
    assert_eq!(
        gram.slice(s![..;2, ..;2]),
        array![[1.0625, 1.375], [1.375, 1.75]]
    );
    assert!(gram.slice(s![1..;2, ..]).iter().all(|&v| v == 99.0));
    assert!(gram.slice(s![.., 1..;2]).iter().all(|&v| v == 99.0));
}

#[test]
fn weighted_operations_validate_before_reads_and_preserve_the_error_type() {
    use lazymatrix::{WeightedColumnSumsInto, WeightedGramInto};
    let lazy = LazyMatrix::from_column_parts(
        FailingSource {
            calls: Cell::new(0),
        },
        Some(vec![1.0; 3]),
        Some(vec![-2.0; 3]),
    );
    let view = lazy.submatrix(1..3, 1..3);
    let mut sums = [99.0; 2];
    let mut gram = Output {
        rows: 2,
        columns: 2,
        values: vec![99.0; 4],
    };
    let rejected = |result: std::thread::Result<_>| assert!(result.is_err());
    rejected(std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        || {
            view.weighted_column_sums_into(&[1.0], &mut sums).unwrap();
        },
    )));
    rejected(std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        || {
            view.weighted_gram_into(&[1.0], &mut gram).unwrap();
        },
    )));
    for scales in [[0.0, 1.0], [-0.0, 1.0]] {
        rejected(std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || {
                lazy.data()
                    .submatrix_weighted_gram_into(
                        1..3,
                        1..3,
                        None,
                        Some(&scales),
                        &[1.0; 2],
                        &mut gram,
                    )
                    .unwrap();
            },
        )));
        rejected(std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || {
                lazy.data()
                    .submatrix_weighted_column_sums_into(
                        1..3,
                        1..3,
                        None,
                        Some(&scales),
                        &[1.0; 2],
                        &mut sums,
                    )
                    .unwrap();
            },
        )));
    }
    assert_eq!(lazy.data().calls.get(), 0);
    assert_eq!(sums, [99.0; 2]);
    assert_eq!(gram.values, [99.0; 4]);
    let error: std::io::Error = view
        .weighted_column_sums_into(&[1.0; 2], &mut sums)
        .unwrap_err();
    assert_eq!(error.to_string(), "read failed");
    let error: std::io::Error = view.weighted_gram_into(&[1.0; 2], &mut gram).unwrap_err();
    assert_eq!(error.to_string(), "read failed");
    assert_eq!(sums, [99.0; 2]);
    assert_eq!(gram.values, [99.0; 4]);
    assert_eq!(lazy.data().calls.get(), 2);
}

struct BoundedSource {
    reads: Cell<usize>,
}
impl MatrixShape for BoundedSource {
    fn nrows(&self) -> usize {
        1_000_000
    }
    fn ncols(&self) -> usize {
        1_000_000
    }
}
impl MatrixErrorType for BoundedSource {
    type Error = std::convert::Infallible;
}
impl SubmatrixKernel<f64> for BoundedSource {
    fn submatrix_matvec_into<X: VectorView<f64> + ?Sized, Y: VectorViewMut<f64> + ?Sized>(
        &self,
        _: Range<usize>,
        _: Range<usize>,
        _: Option<&[f64]>,
        _: Option<&[f64]>,
        _: f64,
        _: &X,
        _: f64,
        _: &mut Y,
    ) -> Result<(), Self::Error> {
        unreachable!()
    }
    fn submatrix_transpose_into<X: VectorView<f64> + ?Sized, Y: VectorViewMut<f64> + ?Sized>(
        &self,
        _: Range<usize>,
        _: Range<usize>,
        _: Option<&[f64]>,
        _: Option<&[f64]>,
        _: f64,
        _: &X,
        _: f64,
        _: &mut Y,
    ) -> Result<(), Self::Error> {
        unreachable!()
    }
    fn materialize_submatrix_into<O: MatrixWrite<f64> + ?Sized>(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
        centers: Option<&[f64]>,
        scales: Option<&[f64]>,
        out: &mut O,
    ) -> Result<(), Self::Error> {
        assert!(rows.len() <= 32 && columns.len() <= 32);
        assert!(rows.start >= 17 && rows.end <= 86);
        assert!(columns.start >= 11 && columns.end <= 78);
        self.reads.set(self.reads.get() + 1);
        for (i, row) in rows.enumerate() {
            for (j, column) in columns.clone().enumerate() {
                let mut value = (row + column) as f64;
                if let Some(centers) = centers {
                    value -= centers[j];
                }
                if let Some(scales) = scales {
                    value /= scales[j];
                }
                out.set(i, j, value);
            }
        }
        Ok(())
    }
}

#[test]
fn weighted_operations_read_bounded_panels_from_large_sources() {
    let source = BoundedSource {
        reads: Cell::new(0),
    };
    let weights: Vec<_> = (0..69).map(|i| (i % 5) as f64 - 2.0).collect();
    let mut gram = Output {
        rows: 67,
        columns: 67,
        values: vec![f64::NAN; 67 * 67],
    };
    let mut sums = vec![f64::NAN; 67];
    source
        .submatrix_weighted_gram_into(
            17..86,
            11..78,
            Some(&[10.0; 67]),
            Some(&[-2.0; 67]),
            &weights,
            &mut gram,
        )
        .unwrap();
    source
        .submatrix_weighted_column_sums_into(
            17..86,
            11..78,
            Some(&[10.0; 67]),
            Some(&[-2.0; 67]),
            &weights,
            &mut sums,
        )
        .unwrap();
    for (j, &sum) in sums.iter().enumerate() {
        let at = |i: usize, column: usize| -((17 + i + 11 + column) as f64 - 10.0) / 2.0;
        let expected: f64 = (0..69).map(|i| at(i, j) * weights[i]).sum();
        approx::assert_abs_diff_eq!(sum, expected);
        for k in 0..67 {
            let expected: f64 = (0..69).map(|i| (at(i, j) * weights[i]) * at(i, k)).sum();
            approx::assert_abs_diff_eq!(gram.values[j * 67 + k], expected);
        }
    }
    assert!(source.reads.get() > 0);
}

struct Output {
    rows: usize,
    columns: usize,
    values: Vec<f64>,
}
impl MatrixShape for Output {
    fn nrows(&self) -> usize {
        self.rows
    }
    fn ncols(&self) -> usize {
        self.columns
    }
}
impl MatrixWrite<f64> for Output {
    fn set(&mut self, i: usize, j: usize, value: f64) {
        self.values[i * self.columns + j] = value;
    }
}

#[test]
fn materialization_validates_output_before_source_reads_and_preserves_errors() {
    let lazy = LazyMatrix::from_column_parts(
        FailingSource {
            calls: Cell::new(0),
        },
        Some(vec![1.0; 3]),
        None,
    );
    let view = lazy.submatrix(1..3, 1..3).clone();
    let mut out = Output {
        rows: 1,
        columns: 2,
        values: vec![99.0; 2],
    };
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = view.to_eager_into(&mut out);
        }))
        .is_err()
    );
    assert_eq!(lazy.data().calls.get(), 0);
    assert_eq!(out.values, vec![99.0; 2]);
    let mut out = Output {
        rows: 2,
        columns: 2,
        values: vec![99.0; 4],
    };
    let result = view.to_eager_into(&mut out);
    assert!(matches!(result, Err(error) if error.to_string() == "read failed"));
    assert_eq!(out.values, vec![42.0, 99.0, 99.0, 99.0]);
}

#[cfg(feature = "sprs_all")]
#[test]
fn sparse_submatrices_support_alternate_indices_and_exclude_nonfinite_entries() {
    use backend_aliases::sprs::{CsMatI, TriMatI};
    use lazymatrix::{MatTransposeVec, MatVec, SprsCsc, SprsCsr};
    let mut triplets = TriMatI::<_, u32>::new((4, 3));
    for (i, j, v) in [
        (0, 1, f64::NAN),
        (1, 0, f64::NAN),
        (1, 1, 4.0),
        (2, 2, 6.0),
        (3, 2, f64::INFINITY),
    ] {
        triplets.add_triplet(i, j, v);
    }
    let csc: CsMatI<_, u32, u64> = triplets.to_csc();
    let csr = csc.to_csr();
    let wrapped_csc = SprsCsc::try_new(csc.view()).unwrap();
    let wrapped_csr = SprsCsr::try_new(csr.view()).unwrap();
    fn check<M: SubmatrixKernel<f64>>(matrix: M) {
        let lazy = LazyMatrix::from_column_parts(
            matrix,
            Some(vec![f64::NAN, 1.0, 2.0]),
            Some(vec![f64::NAN, 2.0, -2.0]),
        );
        let view = lazy.submatrix(1..3, 1..3);
        assert_eq!(view.matvec(&vec![1.0, 2.0]).unwrap(), vec![3.5, -4.5]);
        assert_eq!(
            view.mat_transpose_vec(&vec![1.0, 2.0]).unwrap(),
            vec![0.5, -3.0]
        );
        let nested = lazy.submatrix(0..4, 0..3).submatrix(1..3, 1..3);
        assert_eq!(nested.matvec(&vec![1.0, 2.0]).unwrap(), vec![3.5, -4.5]);
    }
    check(&csc);
    check(&csr);
    check(wrapped_csc);
    check(wrapped_csr);
}

#[cfg(all(feature = "parallel", feature = "ndarray_all", feature = "sprs_all"))]
#[test]
fn parallel_indexed_and_rectangular_gram_preserve_values_and_policy() {
    use backend_aliases::{ndarray, sprs};
    use lazymatrix::{Execution, SprsCsc, SprsCsr, WeightedGramInto};

    struct Weights<'a> {
        values: &'a [f64],
        reads: Cell<usize>,
    }

    impl VectorView<f64> for Weights<'_> {
        fn len(&self) -> usize {
            self.values.len()
        }

        fn get(&self, i: usize) -> f64 {
            self.reads.set(self.reads.get() + 1);
            self.values[i]
        }
    }

    fn check<O: WeightedGramInto<f64>>(
        op: &O,
        weights: &[f64],
        actual_entry: impl Fn(usize, usize) -> f64,
    ) {
        let p = op.ncols();
        let weights = Weights {
            values: weights,
            reads: Cell::new(0),
        };
        let mut serial = ndarray::Array2::from_elem((p, p), f64::NAN);
        let mut automatic = serial.clone();
        op.weighted_gram_into(&weights, &mut automatic).unwrap();
        assert_eq!(weights.reads.replace(0), op.nrows());
        op.weighted_gram_with_execution(&weights, &mut serial, &Execution::serial())
            .unwrap();
        assert!(weights.reads.get() > op.nrows());
        for j in 0..p {
            for k in j..p {
                let mut expected = 0.0;
                for (i, &weight) in weights.values.iter().enumerate() {
                    expected += (actual_entry(i, j) * weight) * actual_entry(i, k);
                }
                for actual in [automatic[(j, k)], automatic[(k, j)], serial[(j, k)]] {
                    if expected.is_nan() {
                        assert!(actual.is_nan());
                    } else {
                        assert_eq!(actual.to_bits(), expected.to_bits());
                    }
                }
            }
        }
    }

    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            use ndarray::{Array2, ShapeBuilder};
            let (n, p) = (600, 70);
            let data =
                Array2::from_shape_fn((n, p).f(), |(i, j)| 1e12 + ((i + j) % 17) as f64 / 8.0);
            let mut triplets = sprs::TriMat::new((n, p));
            for ((i, j), &value) in data.indexed_iter() {
                if (i * 3 + j) % 13 == 0 {
                    triplets.add_triplet(i, j, value - 1e12);
                }
            }
            let csc = triplets.to_csc::<usize>();
            let csr = triplets.to_csr::<usize>();
            let scales: Vec<_> = (0..p)
                .map(|j| if j % 3 == 0 { -2.0 } else { 4.0 })
                .collect();
            let dense =
                LazyMatrix::from_column_parts(&data, Some(vec![1e12; p]), Some(scales.clone()));
            let csc = LazyMatrix::from_column_parts(
                SprsCsc::try_new(csc.view()).unwrap(),
                Some(vec![0.125; p]),
                Some(scales.clone()),
            );
            let csr = LazyMatrix::from_column_parts(
                SprsCsr::try_new(csr.view()).unwrap(),
                Some(vec![0.125; p]),
                Some(scales.clone()),
            );
            let mut weights = (0..n).map(|i| [-0.5, 1.0, 2.0][i % 3]).collect::<Vec<_>>();
            weights[32] = f64::INFINITY;

            // Repeated indices exercise source-coordinate normalization.
            let selected = (0..65).map(|j| (j * 3 + 2) % 30).collect::<Vec<_>>();
            check(&dense.select_columns(&selected), &weights, |i, j| {
                let j = selected[j];
                (data[(i, j)] - 1e12) / scales[j]
            });
            check(&csc.select_columns(&selected), &weights, |i, j| {
                let j = selected[j];
                (csc.data().as_inner().get(i, j).copied().unwrap_or(0.0) - 0.125) / scales[j]
            });

            let rows = 3..n - 2;
            let columns = 2..p - 3;
            let w = &weights[rows.clone()];
            check(
                &dense.submatrix(rows.clone(), columns.clone()),
                w,
                |i, j| {
                    let j = j + columns.start;
                    (data[(i + rows.start, j)] - 1e12) / scales[j]
                },
            );
            let sparse_entry = |i, j| {
                let j = j + columns.start;
                (csc.data()
                    .as_inner()
                    .get(i + rows.start, j)
                    .copied()
                    .unwrap_or(0.0)
                    - 0.125)
                    / scales[j]
            };
            check(
                &csc.submatrix(rows.clone(), columns.clone()),
                w,
                sparse_entry,
            );
            check(
                &csr.submatrix(rows.clone(), columns.clone()),
                w,
                sparse_entry,
            );
        });
}

#[cfg(all(
    feature = "parallel",
    feature = "sprs_all",
    any(
        feature = "ndarray_all",
        feature = "faer_all",
        feature = "nalgebra_all"
    )
))]
fn check_parallel_borrowed_products<M>(
    make_dense: impl FnOnce(usize, usize, fn(usize, usize) -> f64) -> M,
) where
    M: lazymatrix::RawColumns<f64>
        + lazymatrix::IndexedRowSource<f64>
        + lazymatrix::MatrixRead<f64>
        + SubmatrixKernel<f64>
        + Sync,
{
    use backend_aliases::sprs;
    use lazymatrix::{
        Execution, IndexedRows, MatTransposeVecScaledInto, MatVecScaledInto, SprsCsc,
    };

    fn check<O>(view: &O)
    where
        O: MatVecScaledInto<Vec<f64>, Vec<f64>, f64>
            + MatTransposeVecScaledInto<Vec<f64>, Vec<f64>, f64>,
    {
        let serial = view.with_execution(Execution::serial());
        let rows: Vec<_> = (0..view.nrows()).map(|i| (i % 11) as f64 / 8.0).collect();
        let columns: Vec<_> = (0..view.ncols()).map(|j| (j % 7) as f64 / 8.0).collect();
        for (alpha, beta) in [(1.0, 0.0), (-0.5, 2.0)] {
            let initial = if beta == 0.0 { f64::NAN } else { 3.0 };
            let mut out = vec![initial; rows.len()];
            let mut expected = out.clone();
            serial
                .matvec_scaled_into(alpha, &columns, beta, &mut expected)
                .unwrap();
            view.matvec_scaled_into(alpha, &columns, beta, &mut out)
                .unwrap();
            assert_eq!(out, expected);

            let mut out = vec![initial; columns.len()];
            let mut expected = out.clone();
            serial
                .mat_transpose_vec_scaled_into(alpha, &rows, beta, &mut expected)
                .unwrap();
            view.mat_transpose_vec_scaled_into(alpha, &rows, beta, &mut out)
                .unwrap();
            assert_eq!(out, expected);
        }
    }

    let (n, p) = (4099, 259);
    let centers: Vec<_> = (0..p).map(|j| (j % 9) as f64 / 4.0).collect();
    let scales: Vec<_> = (0..p)
        .map(|j| if j % 3 == 0 { -2.0 } else { 1.5 })
        .collect();
    let data = make_dense(n, p, |i, j| {
        if (i * 13 + j * 7) % 7 == 0 {
            ((i + j) % 13) as f64
        } else {
            0.0
        }
    });
    let mut triplets = sprs::TriMat::new((n, p));
    for i in 0..n {
        for j in 0..p {
            let value = data.get(i, j);
            if value != 0.0 {
                triplets.add_triplet(i, j, value);
            }
        }
    }
    // These entries are outside the rectangle and the selected index sets.
    triplets.add_triplet(0, 0, f64::NAN);
    triplets.add_triplet(n - 1, p - 1, f64::INFINITY);
    let csc = triplets.to_csc::<usize>();
    let csr = csc.to_csr();
    let csc_design = LazyMatrix::from_column_parts(
        SprsCsc::try_new(csc.view()).unwrap(),
        Some(centers.clone()),
        Some(scales.clone()),
    );
    let csr_design =
        LazyMatrix::from_column_parts(csr.view(), Some(centers.clone()), Some(scales.clone()));
    let dense = LazyMatrix::from_column_parts(&data, Some(centers.clone()), Some(scales.clone()));
    let rows: Vec<_> = (1..n - 1).step_by(2).collect();
    let columns: Vec<_> = (1..p - 1).rev().chain((2..p - 1).step_by(2)).collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    pool.install(|| {
        check(&dense.select_columns(&columns));
        check(&csc_design.select_columns(&columns));
        check(&IndexedRows::new(csc.view(), &rows));
        check(&IndexedRows::new(csr.view(), &rows));
        let inner = IndexedRows::new(&data, &rows);
        let subset: Vec<_> = (0..rows.len()).step_by(2).collect();
        let nested = IndexedRows::new(inner, &subset);
        let dense_rows = LazyMatrix::from_column_parts(nested, Some(centers), Some(scales));
        check(&dense_rows);
        check(
            &dense
                .submatrix(1..n - 1, 1..p - 1)
                .submatrix(0..n - 3, 0..p - 3),
        );
        check(&csc_design.submatrix(1..n - 1, 1..p - 1));
        check(&csr_design.submatrix(1..n - 1, 1..p - 1));
    });
}

#[cfg(all(
    feature = "parallel",
    feature = "sprs_all",
    any(
        feature = "ndarray_all",
        feature = "faer_all",
        feature = "nalgebra_all"
    )
))]
macro_rules! check_parallel_views {
    ($feature:literal, $test:ident, $make:expr) => {
        #[cfg(feature = $feature)]
        #[test]
        fn $test() {
            check_parallel_borrowed_products($make);
        }
    };
}

#[cfg(all(
    feature = "parallel",
    feature = "sprs_all",
    any(
        feature = "ndarray_all",
        feature = "faer_all",
        feature = "nalgebra_all"
    )
))]
mod borrowed_products {
    use super::{backend_aliases, check_parallel_borrowed_products};

    check_parallel_views!("ndarray_v0_15", ndarray_15, |n, p, f| {
        backend_aliases::ndarray_0_15::Array2::from_shape_fn((n, p), |(i, j)| f(i, j))
    });
    check_parallel_views!("ndarray_v0_16", ndarray_16, |n, p, f| {
        backend_aliases::ndarray_0_16::Array2::from_shape_fn((n, p), |(i, j)| f(i, j))
    });
    check_parallel_views!("ndarray_v0_17", ndarray_17, |n, p, f| {
        backend_aliases::ndarray_0_17::Array2::from_shape_fn((n, p), |(i, j)| f(i, j))
    });
    check_parallel_views!(
        "faer_v0_22",
        faer_22,
        backend_aliases::faer_0_22::Mat::from_fn
    );
    check_parallel_views!(
        "faer_v0_23",
        faer_23,
        backend_aliases::faer_0_23::Mat::from_fn
    );
    check_parallel_views!(
        "faer_v0_24",
        faer_24,
        backend_aliases::faer_0_24::Mat::from_fn
    );
    check_parallel_views!(
        "nalgebra_v0_32",
        nalgebra_32,
        backend_aliases::nalgebra_0_32::DMatrix::from_fn
    );
    check_parallel_views!(
        "nalgebra_v0_33",
        nalgebra_33,
        backend_aliases::nalgebra_0_33::DMatrix::from_fn
    );
    check_parallel_views!(
        "nalgebra_v0_34",
        nalgebra_34,
        backend_aliases::nalgebra_0_34::DMatrix::from_fn
    );
    check_parallel_views!(
        "nalgebra_v0_35",
        nalgebra_35,
        backend_aliases::nalgebra_0_35::DMatrix::from_fn
    );
}
