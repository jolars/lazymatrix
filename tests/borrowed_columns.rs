use lazymatrix::{
    ColumnNormalizationParams, Columns, FittedRowNormalization, LazyMatrix,
    MatTransposeVecScaledInto, MatVecScaledInto, MatrixErrorType, MatrixShape,
    NormalizationChainParams, RawColumn, RawColumns, RowNormalization, RowNormalizationParams,
    Scalar, SparseColumns, WeightedColumnWorkspace,
};
use std::cell::Cell;

#[path = "common/runner.rs"]
mod common;

struct Csc<'a, F> {
    nrows: usize,
    offsets: &'a [usize],
    rows: &'a [usize],
    values: &'a [F],
    scans: Cell<usize>,
}

impl<F> MatrixShape for Csc<'_, F> {
    fn nrows(&self) -> usize {
        self.nrows
    }
    fn ncols(&self) -> usize {
        self.offsets.len() - 1
    }
}

impl<F> MatrixErrorType for Csc<'_, F> {
    type Error = std::convert::Infallible;
}

impl<F: Scalar> SparseColumns<F> for Csc<'_, F> {
    fn sparse_column(&self, j: usize) -> (&[usize], &[F]) {
        assert!(j < self.ncols());
        let range = self.offsets[j]..self.offsets[j + 1];
        (&self.rows[range.clone()], &self.values[range])
    }
}

impl<F: Scalar> RawColumns<F> for Csc<'_, F> {
    type Column<'a>
        = Column<'a, F>
    where
        Self: 'a;
    fn raw_column(&self, j: usize) -> Self::Column<'_> {
        let (rows, values) = self.sparse_column(j);
        Column {
            len: self.nrows,
            rows,
            values,
            scans: &self.scans,
        }
    }
}

#[derive(Clone, Copy)]
struct Column<'a, F> {
    len: usize,
    rows: &'a [usize],
    values: &'a [F],
    scans: &'a Cell<usize>,
}

impl<F: Scalar> RawColumn<F> for Column<'_, F> {
    fn len(&self) -> usize {
        self.len
    }
    fn stored_len(&self) -> usize {
        self.values.len()
    }
    fn for_each_stored(&self, mut visit: impl FnMut(usize, F)) {
        self.scans.set(self.scans.get() + 1);
        for (&row, &value) in self.rows.iter().zip(self.values) {
            visit(row, value);
        }
    }
}

#[test]
fn default_dense_checked_affine_add_preserves_offset_first_order() {
    struct DenseColumn<'a>(&'a [f64]);
    impl RawColumn<f64> for DenseColumn<'_> {
        fn len(&self) -> usize {
            self.0.len()
        }
        fn stored_len(&self) -> usize {
            self.0.len()
        }
        fn dense_values(&self) -> Option<&[f64]> {
            Some(self.0)
        }
        fn for_each_stored(&self, mut visit: impl FnMut(usize, f64)) {
            for (i, &value) in self.0.iter().enumerate() {
                visit(i, value);
            }
        }
    }
    let values = [-f64::MAX; 65];
    let mut output = [f64::MAX; 65];
    let column = DenseColumn(&values);
    // The default applies the offset to every row before visiting raw entries.
    // That order overflows here, whereas the built-in dense overrides stay finite.
    assert!(!column.affine_add_to_checked(1.0, f64::MAX, &mut output));
    assert_eq!(output, [f64::INFINITY; 65]);
}

#[test]
fn checked_affine_add_checks_implicit_rows_and_handles_duplicates() {
    let matrix = Csc {
        nrows: 4,
        offsets: &[0, 3],
        rows: &[2, 0, 2],
        values: &[1., 3., -0.5],
        scans: Cell::new(0),
    };
    let column = matrix.raw_column(0);
    let mut out = [1., 2., 3., 4.];
    assert!(column.affine_add_to_checked(2., -0.5, &mut out));
    assert_eq!(out, [6.5, 1.5, 3.5, 3.5]);

    let mut out = [1., f64::NAN, 3., 4.];
    assert!(!column.affine_add_to_checked(2., 0., &mut out));
    assert!(out[1].is_nan());
    assert_eq!([out[0], out[2], out[3]], [7., 4., 4.]);
}

#[test]
fn views_borrow_only_storage_and_saved_parameters() {
    let rows = [99, 2, 0, 2, 1, 2, 99];
    let values = [99., 1e16, 0., -1e16, -0., 1., 99.];
    let matrix = Csc {
        nrows: 4,
        offsets: &[1, 6, 6],
        rows: &rows,
        values: &values,
        scans: Cell::new(0),
    };
    let row_params = RowNormalizationParams::from_parts(
        4,
        Some(vec![2., -3., 4., 1.]),
        Some(vec![-0.5, 4., 2., -2.]),
    );
    let column_params =
        ColumnNormalizationParams::from_parts(2, Some(vec![1., -2.]), Some(vec![2., -4.]));
    let params = NormalizationChainParams::from_parts(
        FittedRowNormalization::from_parts(RowNormalization::standardize(), row_params.view()),
        column_params.view(),
    );
    let op = params.view().apply_frozen(&matrix);
    let column = op.column(0);
    assert_eq!(matrix.scans.get(), 0);
    assert_eq!(column.raw().values.as_ptr(), values[1..].as_ptr());
    assert!(std::ptr::eq(column.normalization(), op.normalization()));
    assert_eq!(
        column
            .normalization()
            .first()
            .parameters()
            .centers()
            .unwrap()
            .as_ptr(),
        row_params.centers().unwrap().as_ptr()
    );
    assert_eq!(
        column.normalization().next().scales().unwrap().as_ptr(),
        column_params.scales().unwrap().as_ptr()
    );
    let expected = [1.5, -0.125, -1.25, -0.25];
    common::check_normalized_column(&column, &expected);
    common::check_normalized_column(&Columns::column(&op, 0), &expected);
    let column_op = LazyMatrix::from_column_parts(&matrix, Some(vec![1., 0.]), Some(vec![2., 1.]));
    for (i, expected) in [-0.5, -0.5, 0., -0.5].into_iter().enumerate() {
        assert_eq!(column_op.column(0).get(i), expected);
    }

    let erased: &dyn SparseColumns<f64> = &matrix;
    let sparse_op = params.apply_frozen(erased);
    let sparse = sparse_op.sparse_column(0);
    assert_eq!(sparse.row_indices(), &[2, 0, 2, 1, 2]);
    assert_eq!(sparse.row_indices().as_ptr(), rows[1..].as_ptr());
    assert_eq!(sparse.values().as_ptr(), values[1..].as_ptr());
    assert_eq!(sparse.values()[3].to_bits(), (-0.0_f64).to_bits());
    common::check_normalized_column(&sparse, &expected);
    assert_eq!(
        sparse
            .stored_corrections()
            .map(|(i, _)| i)
            .collect::<Vec<_>>(),
        vec![2, 0, 2, 1, 2]
    );
    let empty = sparse_op.sparse_column(1);
    assert!(!empty.is_empty());
    assert!(empty.values().is_empty());
    for i in 0..4 {
        let background =
            ((0. - row_params.centers().unwrap()[i]) / row_params.scales().unwrap()[i] + 2.) / -4.;
        assert_eq!(empty.get(i), background);
        assert_eq!(empty.implicit_value(i), background);
    }

    fn copyable<T: Copy>(_: T) {}
    let owned = NormalizationChainParams::from_parts(
        FittedRowNormalization::from_parts(RowNormalization::standardize(), row_params),
        column_params,
    )
    .apply_frozen(&matrix);
    copyable(owned.column(0));
    copyable(owned.sparse_column(0));
    common::check_normalized_column(&owned.column(0), &expected);
}

#[test]
fn affine_parts_expose_scaled_sparse_contributions_without_scanning() {
    let matrix = Csc {
        nrows: 3,
        offsets: &[0, 2],
        rows: &[0, 0],
        values: &[2., 6.],
        scans: Cell::new(0),
    };
    let op = LazyMatrix::from_column_parts(&matrix, Some(vec![2.]), Some(vec![4.]));
    let column = op.column(0);
    let (multiplier, offset) = column.affine_parts(-3.);
    assert_eq!((multiplier, offset), (-0.75, 1.5));
    assert_eq!(matrix.scans.get(), 0);

    let mut output = [0.; 3];
    column.scaled_add_to(-3., &mut output[..]);
    assert_eq!(output, [-4.5, 1.5, 1.5]);
}

#[test]
fn logical_entries_preserve_nonfinite_values_and_signed_zeros() {
    let matrix = Csc {
        nrows: 4,
        offsets: &[0, 4, 4],
        rows: &[0, 1, 2, 3],
        values: &[f32::MAX, f32::INFINITY, f32::NAN, -0.],
        scans: Cell::new(0),
    };
    let identity = LazyMatrix::from_row_parts(&matrix, None, None);
    assert_eq!(identity.column(0).get(3).to_bits(), (-0.0_f32).to_bits());
    let negative = LazyMatrix::from_row_parts(&matrix, None, Some(vec![-2.; 4]));
    assert_eq!(negative.column(0).get(3).to_bits(), 0.0_f32.to_bits());
    let op = LazyMatrix::from_row_parts(
        &matrix,
        Some(vec![f32::MAX, 0., 0., -0.]),
        Some(vec![0.5, 2., 1., -2.]),
    );
    let column = op.sparse_column(0);
    assert_eq!(column.get(0), 0.);
    assert_eq!(column.get(1), f32::INFINITY);
    assert!(column.get(2).is_nan());
    assert_eq!(column.get(3).to_bits(), (-0.0_f32).to_bits());
    assert_eq!(column.implicit_value(0), f32::NEG_INFINITY);
    assert_eq!(column.stored_corrections().next().unwrap().1, f32::INFINITY);
    assert!(column.sum().is_nan());
    assert!(column.norm_squared().is_nan());
    assert!(column.dot(&[1.; 4][..]).is_nan());
    let mut out = vec![0.; 4];
    column.scaled_add_to(0., &mut out);
    assert_eq!(out[0], 0.);
    assert!(out[1].is_nan());
    assert!(out[2].is_nan());

    let chain = NormalizationChainParams::from_parts(
        FittedRowNormalization::from_parts(
            RowNormalization::standardize(),
            RowNormalizationParams::from_parts(4, None, Some(vec![2.; 4])),
        ),
        ColumnNormalizationParams::from_parts(2, Some(vec![f32::INFINITY, f32::NAN]), None),
    )
    .apply_frozen(&matrix);
    assert!(chain.column(0).get(1).is_nan());
    assert!(chain.column(1).implicit_value(0).is_nan());
    assert!(
        chain
            .sparse_column(0)
            .stored_corrections()
            .nth(1)
            .unwrap()
            .1
            .is_infinite()
    );
}

#[test]
fn coalescing_preserves_stored_signed_zero_and_sparse_scan_bounds() {
    for indices in [&[0, 1, 2][..], &[2, 0, 2, 1][..], &[2, 0, 1][..]] {
        let values: Vec<f64> = indices
            .iter()
            .map(|&i| if i == 1 { -0.0 } else { 0.0 })
            .collect();
        let matrix = Csc {
            nrows: 4,
            offsets: &[0, indices.len()],
            rows: indices,
            values: &values,
            scans: Cell::new(0),
        };
        let op = LazyMatrix::from_row_parts(&matrix, None, None);
        let column = op.column(0);
        assert_eq!(column.get(1).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(column.get(3).to_bits(), 0.0_f64.to_bits());
        matrix.scans.set(0);
        let mut out = vec![-0.0; 4];
        column.scaled_add_to(1., &mut out);
        assert_eq!(out[1].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(out[3].to_bits(), 0.0_f64.to_bits());
        assert!(matrix.scans.get() <= 2);
    }
}

#[test]
fn column_operations_keep_stage_order_and_normalize_before_squaring() {
    let matrix = Csc {
        nrows: 1,
        offsets: &[0, 1],
        rows: &[0],
        values: &[f32::MAX],
        scans: Cell::new(0),
    };
    let params = NormalizationChainParams::from_parts(
        FittedRowNormalization::from_parts(
            RowNormalization::standardize(),
            RowNormalizationParams::from_parts(1, None, Some(vec![1e-30])),
        ),
        ColumnNormalizationParams::from_parts(1, None, Some(vec![1e30])),
    );
    let op = params.apply_frozen(&matrix);
    assert_eq!(op.column(0).get(0), f32::INFINITY);
    assert_eq!(op.column(0).sum(), f32::INFINITY);
    assert_eq!(
        op.column(0).dot_with_sum(&vec![1.], f32::NAN),
        f32::INFINITY
    );
    assert_eq!(
        op.sparse_column(0).stored_corrections().next().unwrap().1,
        f32::INFINITY
    );
    let mut out = vec![0.];
    op.column(0).scaled_add_to(1., &mut out);
    assert_eq!(out[0], f32::INFINITY);

    let matrix = Csc {
        nrows: 2,
        offsets: &[0, 1],
        rows: &[0],
        values: &[1e200],
        scans: Cell::new(0),
    };
    let op = LazyMatrix::from_row_parts(&matrix, None, Some(vec![1e200; 2]));
    assert_eq!(op.column(0).norm_squared(), 1.);
    assert_eq!(op.column(0).weighted_norm_squared(&vec![1., 1.]), 1.);
}

#[test]
fn weighted_reductions_preserve_small_implicit_contributions() {
    let matrix = Csc {
        nrows: 2,
        offsets: &[0, 1],
        rows: &[0],
        values: &[1.],
        scans: Cell::new(0),
    };
    let params = RowNormalizationParams::from_parts(2, Some(vec![1., -2.]), None);
    let op = params.apply_frozen(&matrix);
    let column = op.column(0);
    assert_eq!(column.weighted_norm_squared(&vec![1e20, 1.]), 4.);
    assert_eq!(
        column.weighted_norm_squared_with_sum(&vec![1e20, 1.], f64::NAN),
        4.
    );
    assert_eq!(
        column.weighted_dot_with_sum(&vec![1., 1.], &vec![1e20, -1.], f64::NAN),
        -2.
    );
    assert!(
        column
            .weighted_norm_squared(&vec![f64::INFINITY, 1.])
            .is_nan()
    );
}

#[test]
fn weighted_column_summaries_preserve_sparse_gaps_and_reuse_workspace() {
    let params = ColumnNormalizationParams::from_parts(2, Some(vec![1., 0.]), Some(vec![-1., -2.]));
    let mut workspace = WeightedColumnWorkspace::new();
    let mut sums = [f64::NAN; 2];
    let mut squares = [f64::NAN; 2];
    for nrows in [513, 67, 5] {
        let rows = [0, nrows - 2, nrows - 1, 1, nrows - 1];
        let matrix = Csc {
            nrows,
            offsets: &[0, 3, 5],
            rows: &rows,
            values: &[1., 1., 0., 4., 0.],
            scans: Cell::new(0),
        };
        let op = params.view().apply(&matrix);
        for (sample, expected_sums, expected_squares) in [
            ([1e20, 1., 2., 1e20, 4.], [7., -2.], [7., 4.]),
            ([-1e20, -3., -2., -1e20, -4.], [-9., 6.], [-9., -12.]),
            ([1e20, 1., -2., -1e20, 4.], [3., -2.], [3., 4.]),
        ] {
            let mut weights = vec![0.; nrows];
            for (i, weight) in [0, 1, 2, nrows - 2, nrows - 1].into_iter().zip(sample) {
                weights[i] = weight;
            }
            matrix.scans.set(0);
            op.weighted_column_sums_and_squared_norms_with_workspace(
                &weights,
                &mut sums,
                &mut squares,
                &mut workspace,
            )
            .unwrap();
            assert_eq!(sums, expected_sums);
            assert_eq!(squares, expected_squares);
            assert_eq!(matrix.scans.get(), 2);
        }
    }
}

#[test]
fn weighted_column_summaries_coalesce_before_normalization() {
    let op = LazyMatrix::from_column_parts(
        Csc {
            nrows: 3,
            offsets: &[0, 4],
            rows: &[1, 0, 1, 1],
            values: &[1e16, 5., -1e16, 3.],
            scans: Cell::new(0),
        },
        Some(vec![1.]),
        Some(vec![2.]),
    );
    let mut sums = [f64::NAN];
    let mut squares = [f64::NAN];
    op.weighted_column_sums_and_squared_norms_into(&[1., -2., 4.], &mut sums, &mut squares)
        .unwrap();
    assert_eq!(sums, [-2.]);
    assert_eq!(squares, [3.]);
}

#[test]
fn weighted_column_summaries_preserve_exceptional_gap_arithmetic() {
    let check = |actual: f64, expected: f64| {
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else if expected == 0. || expected.is_infinite() {
            assert_eq!(actual, expected);
        } else {
            approx::assert_relative_eq!(actual, expected, epsilon = 0., max_relative = 1e-15);
        }
    };
    for (center, scale, weights) in [
        (0., 1., [f64::INFINITY, 1., 0., 2.]),
        (1., f64::NAN, [1.; 4]),
        (-1e308, 1e-308, [0., 1., 1., 1.]),
        (-1e-154, 1., [1e308; 4]),
        (-0.25, 1., [f64::from_bits(1); 4]),
        (-1e200, 1., [1e200, -1e200, 1., 1.]),
    ] {
        let op = LazyMatrix::from_column_parts(
            Csc {
                nrows: 4,
                offsets: &[0, 0],
                rows: &[],
                values: &[],
                scans: Cell::new(0),
            },
            Some(vec![center]),
            Some(vec![scale]),
        );
        let logical = (0. - center) / scale;
        let mut sums = [0.];
        let mut squares = [0.];
        op.weighted_column_sums_and_squared_norms_into(&weights, &mut sums, &mut squares)
            .unwrap();
        check(sums[0], weights.iter().map(|w| w * logical).sum());
        check(
            squares[0],
            weights.iter().map(|w| (w * logical) * logical).sum(),
        );
    }
}

#[test]
fn weighted_column_summaries_validate_all_lengths_before_writing() {
    let op = LazyMatrix::from_column_parts(
        Csc {
            nrows: 0,
            offsets: &[0, 0],
            rows: &[],
            values: &[] as &[f64],
            scans: Cell::new(0),
        },
        None,
        None,
    );
    for (weights, sum_len, squares_len) in [(vec![1.], 1, 1), (vec![], 0, 1), (vec![], 1, 0)] {
        let mut sums = vec![2.; sum_len];
        let mut squares = vec![3.; squares_len];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            op.weighted_column_sums_and_squared_norms_into(&weights, &mut sums, &mut squares)
        }));
        assert!(result.is_err());
        assert_eq!(sums, vec![2.; sum_len]);
        assert_eq!(squares, vec![3.; squares_len]);
    }
}

#[test]
fn selected_column_products_visit_only_requested_columns() {
    let matrix = Csc {
        nrows: 4,
        offsets: &[0, 1, 2, 4],
        rows: &[0, 1, 1, 3],
        values: &[3., f64::NAN, 4., 8.],
        scans: Cell::new(0),
    };
    let op = LazyMatrix::from_column_parts(
        &matrix,
        Some(vec![1., f64::NAN, 2.]),
        Some(vec![1., 1., 2.]),
    );
    let selected = op.select_columns(&[2, 0, 2]);
    assert_eq!(matrix.scans.get(), 0);
    let mut out = [f64::NAN; 4];
    selected
        .matvec_into(&[1., 2., 3.][..], &mut out[..])
        .unwrap();
    assert_eq!(out, [0., 2., -6., 10.]);
    assert_eq!(matrix.scans.get(), 3);

    let mut transpose = [f64::NAN; 3];
    selected
        .mat_transpose_vec_into(&[1., 2., 3., 4.], &mut transpose)
        .unwrap();
    assert_eq!(transpose, [10., -7., 10.]);
    assert_eq!(matrix.scans.get(), 6);

    selected
        .matvec_scaled_into(0., &[f64::NAN; 3], 0., &mut out)
        .unwrap();
    selected
        .mat_transpose_vec_scaled_into(-0., &[f64::NAN; 4], -2., &mut transpose)
        .unwrap();
    assert_eq!(out, [0.; 4]);
    assert_eq!(transpose, [-20., 14., -20.]);
    assert_eq!(matrix.scans.get(), 6);

    let mut wrong = [9.; 3];
    let panics = |f: &mut dyn FnMut()| {
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err());
    };
    panics(&mut || {
        op.select_columns(&[3]);
    });
    panics(&mut || {
        selected.matvec_into(&[1.; 3], &mut wrong).unwrap();
    });
    panics(&mut || {
        selected
            .mat_transpose_vec_into(&[1.; 3], &mut wrong)
            .unwrap();
    });
    assert_eq!(wrong, [9.; 3]);
    assert_eq!(matrix.scans.get(), 6);
}

#[test]
fn selected_column_products_coalesce_raw_duplicates_before_arithmetic() {
    let op = LazyMatrix::from_column_parts(
        Csc {
            nrows: 4,
            offsets: &[0, 5],
            rows: &[2, 0, 2, 1, 2],
            values: &[1e16, 5., -1e16, 0., 3.],
            scans: Cell::new(0),
        },
        Some(vec![1.]),
        Some(vec![2.]),
    );
    let selected = op.select_columns(&[0, 0]);
    let mut forward = [0.; 4];
    let mut transpose = [0.; 2];
    selected.matvec_into(&[1., 2.], &mut forward).unwrap();
    selected
        .mat_transpose_vec_into(&[1., 2., 3., 4.], &mut transpose)
        .unwrap();
    assert_eq!(forward, [6., -1.5, 3., -1.5]);
    assert_eq!(transpose, [2., 2.]);

    let weights = [0.5, -2., 3., 1.];
    let mut gram = common::GramOutput(vec![vec![0.; 2]; 2]);
    lazymatrix::WeightedGramInto::weighted_gram_into(&selected, &weights, &mut gram).unwrap();
    assert_eq!(gram.0, vec![vec![4.75; 2]; 2]);
    let mut sums = [0.; 2];
    selected
        .weighted_column_sums_with_workspace(
            &weights,
            &mut sums,
            &mut WeightedColumnWorkspace::new(),
        )
        .unwrap();
    assert_eq!(sums, [4.5; 2]);

    lazymatrix::WeightedGramInto::weighted_gram_into(
        &selected,
        &[1., 1., 1., f64::INFINITY],
        &mut gram,
    )
    .unwrap();
    assert!(gram.0.iter().flatten().all(|v| *v == f64::INFINITY));
}

#[test]
fn selected_column_products_apply_implicit_zeros_in_exceptional_arithmetic() {
    let check = |actual: f64, expected: f64| {
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_eq!(actual, expected);
        }
    };
    for (rows, raw, center, scale, coefficient, input) in [
        (
            &[0][..],
            &[2.][..],
            0.,
            1.,
            f64::INFINITY,
            [f64::INFINITY, 1., 0., 1.],
        ),
        (&[0][..], &[f64::INFINITY][..], 0., 1., 0., [0., 1., 2., 3.]),
        (&[][..], &[][..], -1e200, 1., 1., [1e200, -1e200, 1., 1.]),
        (&[][..], &[][..], -0.25, 1., 1., [f64::from_bits(1); 4]),
        (
            &[0, 1, 2, 3][..],
            &[1e308; 4][..],
            1e308,
            1e-300,
            1.,
            [1.; 4],
        ),
    ] {
        let offsets = [0, rows.len()];
        let op = LazyMatrix::from_column_parts(
            Csc {
                nrows: 4,
                offsets: &offsets,
                rows,
                values: raw,
                scans: Cell::new(0),
            },
            Some(vec![center]),
            Some(vec![scale]),
        );
        let selected = op.select_columns(&[0]);
        let mut forward = [f64::NAN; 4];
        let mut transpose = [f64::NAN; 1];
        let logical: Vec<_> = (0..4)
            .map(|i| {
                let raw = rows.iter().position(|&r| r == i).map_or(0., |j| raw[j]);
                (raw - center) / scale
            })
            .collect();
        selected.matvec_into(&[coefficient], &mut forward).unwrap();
        selected
            .mat_transpose_vec_into(&input, &mut transpose)
            .unwrap();
        for (&value, output) in logical.iter().zip(forward) {
            check(output, coefficient * value);
        }
        check(
            transpose[0],
            logical.iter().zip(input).map(|(&x, y)| x * y).sum(),
        );
    }
}

#[test]
fn logical_column_bounds_and_dimensions_panic_even_for_identity_parameters() {
    for nrows in [0, 2] {
        let matrix = Csc {
            nrows,
            offsets: &[0, 0],
            rows: &[],
            values: &[] as &[f64],
            scans: Cell::new(0),
        };
        let op = LazyMatrix::from_row_parts(&matrix, None, None);
        let column = op.column(0);
        assert_eq!(column.len(), nrows);
        assert_eq!(column.is_empty(), nrows == 0);
        common::check_normalized_column(&column, &vec![0.; nrows]);
        let panic = |f: &dyn Fn()| {
            assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err())
        };
        for row in [nrows, usize::MAX] {
            panic(&|| {
                column.get(row);
            });
            panic(&|| {
                column.normalize_value(row, 0.);
            });
            panic(&|| {
                column.implicit_value(row);
            });
        }
        for j in [1, usize::MAX] {
            panic(&|| {
                op.column(j);
            });
            panic(&|| {
                op.sparse_column(j);
            });
        }
        let wrong = vec![0.; nrows + 1];
        let right = vec![0.; nrows];
        panic(&|| {
            column.dot(&wrong);
        });
        panic(&|| {
            column.dot_with_sum(&wrong, 0.);
        });
        panic(&|| {
            column.weighted_dot(&right, &wrong);
        });
        panic(&|| {
            column.weighted_dot(&wrong, &right);
        });
        panic(&|| {
            column.weighted_dot_with_sum(&wrong, &right, 0.);
        });
        panic(&|| {
            column.weighted_norm_squared(&wrong);
        });
        panic(&|| {
            column.weighted_norm_squared_with_sum(&wrong, 0.);
        });
        panic(&|| {
            column.scaled_add_to(0., &mut wrong.clone());
        });
        let columns = LazyMatrix::from_column_parts(&matrix, None, None);
        panic(&|| {
            columns.column(0).get(nrows);
        });
    }
}

#[test]
fn uncentered_sparse_dots_distinguish_nonfinite_gaps_from_finite_overflow() {
    let matrix = Csc {
        nrows: 3,
        offsets: &[0, 2],
        rows: &[0, 0],
        values: &[0.25, 0.75],
        scans: Cell::new(0),
    };
    let design = LazyMatrix::from_column_parts(matrix, None, None);
    let col = design.column(0);
    let ones = vec![1.; 3];
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let v = vec![1., value, 1.];
        assert!(col.dot(&v).is_nan());
        assert!(col.dot_with_sum(&v, value).is_nan());
        assert!(col.weighted_dot(&ones, &v).is_nan());
        assert!(col.weighted_dot_with_sum(&v, &ones, value).is_nan());
    }
    let v = vec![1., f64::MAX, f64::MAX];
    assert_eq!(col.dot(&v), 1.);
    assert_eq!(col.weighted_dot(&ones, &v), 1.);
    assert_eq!(col.dot(&vec![f64::INFINITY, 1., 1.]), f64::INFINITY);
    assert!(col.dot(&vec![f64::INFINITY, f64::INFINITY, 1.]).is_nan());
}
