use std::{
    cell::Cell,
    io,
    ops::{ControlFlow, Range},
};

#[path = "common/runner.rs"]
mod common;

use approx::assert_abs_diff_eq;
use lazymatrix::{
    BufferedMatrix, Centering, ColumnNormalization, ColumnStats, DenseBlock, LazyMatrix,
    MatTransposeVec, MatTransposeVecInto, MatVec, MatVecInto, MatrixErrorType, MatrixShape,
    MatrixTraversal, ReadBlock, Scalar, Scaling,
};

struct Reader<F> {
    shape: [usize; 2],
    values: Vec<F>,
    columns: Vec<Vec<F>>,
    reads: Cell<usize>,
    fail_at: Option<usize>,
    cells: Cell<usize>,
}

impl<F> Reader<F> {
    fn new(shape: [usize; 2], values: Vec<F>) -> Self {
        Self {
            shape,
            values,
            columns: Vec::new(),
            reads: Cell::new(0),
            fail_at: None,
            cells: Cell::new(0),
        }
    }
}
impl<F> MatrixShape for Reader<F> {
    fn nrows(&self) -> usize {
        self.shape[0]
    }
    fn ncols(&self) -> usize {
        self.shape[1]
    }
}
impl<F> MatrixErrorType for Reader<F> {
    type Error = io::Error;
}
impl<F: Scalar> ReadBlock<F> for Reader<F> {
    fn borrow_column(&self, j: usize) -> Option<lazymatrix::BlockColumn<'_, F>> {
        self.columns
            .get(j)
            .map(|values| lazymatrix::BlockColumn::new(values))
    }

    fn read_block<'a>(
        &self,
        rows: Range<usize>,
        cols: Range<usize>,
        buffer: &'a mut [F],
    ) -> io::Result<DenseBlock<'a, F>> {
        self.cells.set(self.cells.get() + rows.len() * cols.len());
        self.reads.set(self.reads.get() + 1);
        if self.fail_at == Some(self.reads.get()) {
            buffer[0] = F::nan();
            return Err(io::Error::other("read failed"));
        }
        let dst = &mut buffer[..rows.len() * cols.len()];
        for (row, chunk) in rows.clone().zip(dst.chunks_exact_mut(cols.len())) {
            let start = row * self.ncols() + cols.start;
            chunk.copy_from_slice(&self.values[start..start + cols.len()]);
        }
        Ok(DenseBlock::new(dst, rows.len(), cols.len()))
    }
}

fn reader() -> Reader<f64> {
    Reader::new([3, 3], (1..=9).map(f64::from).collect())
}

#[test]
fn scans_clip_edges_reuse_storage_and_stop_early() {
    let source = reader();
    assert_eq!(source.block_access(), None);
    let mut buffer = [-1.; 5];
    let ptr = buffer.as_ptr();
    let matrix = BufferedMatrix::with_buffer(&source, [2, 2], &mut buffer);
    let mut seen = Vec::new();
    let stop = matrix
        .scan(|i, j, b| {
            assert_eq!(b.values().as_ptr(), ptr);
            seen.push((i, j, b.nrows(), b.ncols()));
            if i == 2 {
                ControlFlow::Break(b.get(0, 0))
            } else {
                ControlFlow::Continue(())
            }
        })
        .unwrap();
    assert_eq!(stop, ControlFlow::Break(7.));
    assert_eq!(seen, [(0, 0, 2, 2), (0, 2, 2, 1), (2, 0, 1, 2)]);
    assert_eq!(source.reads.get(), 3);
    assert_eq!(buffer[4], -1.);
}

#[test]
fn normalized_products_agree_across_block_shapes() {
    for shape in [[1, 1], [2, 2], [4, 1], [1, 4], [5, 5]] {
        let matrix = BufferedMatrix::new(reader(), shape);
        let design =
            LazyMatrix::from_column_parts(matrix, Some(vec![1., 2., 3.]), Some(vec![1., -2., 3.]));
        let x = vec![2., 4., 3.];
        let y = vec![3., 1., -1.];
        let ax = design.matvec(&x).unwrap();
        let aty = design.mat_transpose_vec(&y).unwrap();
        assert_abs_diff_eq!(ax.as_slice(), &[0., 3., 6.][..]);
        assert_abs_diff_eq!(aty.as_slice(), &[-3., 1.5, -1.][..]);
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(u, v)| u * v).sum::<f64>();
        assert_abs_diff_eq!(dot(&ax, &y), dot(&x, &aty));
    }
}

#[test]
fn failed_block_is_discarded_and_retry_overwrites_output() {
    let mut source = reader();
    source.fail_at = Some(2);
    let matrix = BufferedMatrix::new(source, [2, 2]);
    let mut out = [f64::NAN; 3];
    let x = [1.; 3];
    assert!(matrix.matvec_into(&x, &mut out).is_err());
    assert_eq!(matrix.reader().reads.get(), 2);
    matrix.matvec_into(&x, &mut out).unwrap();
    assert_abs_diff_eq!(&out[..], &[6., 15., 24.][..]);
    matrix.mat_transpose_vec_into(&x, &mut out).unwrap();
    assert_abs_diff_eq!(&out[..], &[12., 15., 18.][..]);
}

#[test]
fn empty_axes_skip_reads_and_clear_outputs() {
    for [n, p] in [[0, 0], [0, 3], [2, 0]] {
        let matrix = BufferedMatrix::new(Reader::<f32>::new([n, p], vec![]), [2, 2]);
        let mut y = vec![f32::NAN; n];
        let mut x = vec![f32::NAN; p];
        matrix.matvec_into(&x, &mut y).unwrap();
        matrix.mat_transpose_vec_into(&y, &mut x).unwrap();
        assert_eq!(x, vec![0.; p]);
        assert_eq!(y, vec![0.; n]);
        assert_eq!(matrix.into_inner().reads.get(), 0);
    }
}

#[test]
fn invalid_dimensions_panic_before_io() {
    let source = reader();
    for shape in [[0, 1], [1, 0], [usize::MAX, 2], [2, 2]] {
        assert!(
            std::panic::catch_unwind(|| {
                BufferedMatrix::with_buffer(reader(), shape, &mut [0.; 3]);
            })
            .is_err()
        );
    }
    let matrix = BufferedMatrix::new(&source, [1, 1]);
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            matrix.matvec_into(&[0.; 2], &mut [0.; 3]).unwrap();
        }))
        .is_err()
    );
    assert_eq!(source.reads.get(), 0);
}

#[cfg(feature = "faer_all")]
macro_rules! faer_product {
    ($name:ident, $backend:ident) => {
        #[test]
        fn $name() {
            use $backend::Col;
            let matrix = BufferedMatrix::new(reader(), [2, 2]);
            let x = Col::<f64>::from_fn(3, |_| 1.);
            let mut out = Col::<f64>::zeros(3);
            matrix.matvec_into(&x, &mut out).unwrap();
            assert_abs_diff_eq!(out[2], 24.);
            matrix.mat_transpose_vec_into(&x, &mut out).unwrap();
            assert_abs_diff_eq!(out[2], 18.);
        }
    };
}
#[cfg(feature = "faer_v0_22")]
faer_product!(faer22, faer_0_22);
#[cfg(feature = "faer_v0_23")]
faer_product!(faer23, faer_0_23);
#[cfg(feature = "faer_v0_24")]
faer_product!(faer24, faer);

#[test]
fn block_only_reader_matches_dense_oracle() {
    let build = |tm: &common::TestMatrix| {
        BufferedMatrix::new(
            Reader::new(
                [tm.nrows, tm.ncols],
                tm.dense.iter().flatten().copied().collect(),
            ),
            [3, 2],
        )
    };
    common::run_backend_suite(build, |x| x.to_vec(), |x| x.clone());
    common::run_normalized_materialization_suite(build);
    common::check_column_stats_f32(&BufferedMatrix::new(
        Reader::new([2, 1], vec![1f32, 3.]),
        [1, 1],
    ));
}

#[test]
fn traversal_reads_only_the_requested_cells_in_source_coordinates() {
    let matrix = BufferedMatrix::new(
        Reader::new([5, 4], (0..20).map(f64::from).collect()),
        [2, 2],
    );
    let mut seen = Vec::new();
    matrix
        .for_each_entry(1..4, 1..4, |i, j, v| {
            assert_eq!(v, (i * 4 + j) as f64);
            seen.push((i, j));
        })
        .unwrap();
    seen.sort_unstable();
    assert_eq!(
        seen,
        (1..4)
            .flat_map(|i| (1..4).map(move |j| (i, j)))
            .collect::<Vec<_>>()
    );
    assert_eq!(matrix.reader().cells.get(), 9);
    assert_eq!(matrix.reader().reads.get(), 4);
    matrix
        .for_each_entry(2..2, 0..4, |_, _, _| panic!())
        .unwrap();
    matrix
        .for_each_entry(0..5, 2..2, |_, _, _| panic!())
        .unwrap();
    for (rows, cols) in [
        (0..0, 0..5),
        (0..6, 1..1),
        (Range { start: 2, end: 1 }, 0..4),
    ] {
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                matrix.for_each_entry(rows, cols, |_, _, _| {}).unwrap();
            }))
            .is_err()
        );
    }
    assert_eq!(matrix.reader().reads.get(), 4);
}

#[test]
fn fitting_shares_passes_and_retries_failed_quantile_scans() {
    let make = || Reader::new([5, 3], (1..=15).map(f64::from).collect());
    let matrix = BufferedMatrix::new(make(), [2, 2]);
    let quantiles = Scaling::QuantileRange {
        range: Default::default(),
        unit_variance: false,
    };
    for (center, scale, passes) in [
        (Centering::None, Scaling::None, 0),
        (Centering::Min, Scaling::Range, 1),
        (Centering::Mean, Scaling::Range, 1),
        (Centering::None, Scaling::L2, 1),
        (Centering::Mean, Scaling::L1, 2),
        (Centering::Min, Scaling::Sd { df: 1 }, 2),
        (Centering::Median, quantiles, 3),
    ] {
        matrix.reader().reads.set(0);
        matrix
            .normalization_stats(ColumnNormalization::new(center, scale))
            .unwrap();
        assert_eq!(matrix.reader().reads.get(), 6 * passes);
    }

    let mut source = make();
    source.fail_at = Some(14);
    let matrix = BufferedMatrix::new(source, [2, 2]);
    let spec = ColumnNormalization::new(Centering::Median, quantiles);
    assert!(LazyMatrix::new(&matrix, spec).is_err());
    assert_eq!(matrix.reader().reads.get(), 14);
    let fitted = LazyMatrix::new(&matrix, spec).unwrap();
    assert_eq!(fitted.normalization().centers().unwrap(), [7., 8., 9.]);
    assert_eq!(fitted.normalization().scales().unwrap(), [6.; 3]);
}

#[test]
fn centered_products_preserve_variation_before_summation() {
    // At this offset, adding the raw entries first loses the difference of two.
    let base = 1e16;
    for shape in [[1, 1], [2, 2]] {
        let source = Reader::new([2, 2], vec![base, base + 2., base + 2., base]);
        let matrix = BufferedMatrix::new(source, shape);
        for (spec, expected) in [
            (ColumnNormalization::min_max(), 1.0),
            (ColumnNormalization::new(Centering::Min, Scaling::None), 2.0),
        ] {
            let design = LazyMatrix::new(&matrix, spec).unwrap();
            let x = vec![1., 1.];
            let y = vec![1., 1.];
            let ax = design.matvec(&x).unwrap();
            let aty = design.mat_transpose_vec(&y).unwrap();
            assert_abs_diff_eq!(&ax[..], &[expected; 2][..]);
            assert_abs_diff_eq!(&aty[..], &[expected; 2][..]);
            let mut out = vec![f64::NAN; 2];
            design.matvec_into(&x, &mut out).unwrap();
            assert_eq!(out, ax);
            design.mat_transpose_vec_into(&y, &mut out).unwrap();
            assert_eq!(out, aty);
        }
    }
}

#[test]
#[should_panic(expected = "input dimension mismatch")]
fn forward_checks_length_before_allocating() {
    let matrix = BufferedMatrix::new(Reader::<f64>::new([usize::MAX, 0], vec![]), [1, 1]);
    matrix.matvec(&vec![1.]).unwrap();
}

#[test]
#[should_panic(expected = "input dimension mismatch")]
fn transpose_checks_length_before_allocating() {
    let matrix = BufferedMatrix::new(Reader::<f64>::new([0, usize::MAX], vec![]), [1, 1]);
    matrix.mat_transpose_vec(&vec![1.]).unwrap();
}

#[test]
fn scaled_forward_keeps_scalar_order_across_groups_and_block_edges() {
    // Reassociation changes the first four terms. Prescaling the coefficient
    // of MAX underflows, and delaying division changes infinity times zero.
    let values = vec![
        1e16,
        1.,
        -1e16,
        1.,
        1e16 + 2.,
        f64::MAX,
        7.,
        8.,
        9.,
        10.,
        11.,
    ];
    let centers = vec![0., 0., 0., 0., 1e16, 0., 1., 2., 3., 4., 5.];
    let scales = vec![1., 1., 1., 1., 2., f64::MAX, 3., -7., 11., 13., 17.];
    let weights = vec![1., 1., 1., 1., 1., 1e-20, 2., 3., 5., 7., 11.];
    let source = Reader::new([1, values.len()], values);
    for width in 1..=12 {
        let matrix = BufferedMatrix::new(&source, [1, width]);
        let product = |s: &[f64], x: &Vec<f64>| {
            matrix
                .matvec_normalized(x, Some(&centers), Some(s))
                .unwrap()[0]
        };
        let expected = (0..weights.len()).fold(0., |sum, j| {
            sum + ((source.values[j] - centers[j]) / scales[j]) * weights[j]
        });
        assert_eq!(product(&scales, &weights).to_bits(), expected.to_bits());
        let mut x = vec![0.; weights.len()];
        x[5] = 1e-20;
        assert_eq!(product(&scales, &x).to_bits(), x[5].to_bits());
        let mut tiny = scales.clone();
        tiny[5] = 0.5;
        x[5] = 0.;
        assert!(product(&tiny, &x).is_nan());
    }
}

#[test]
fn selected_rows_preserve_order_repetitions_and_clipped_bounds() {
    use lazymatrix::SelectedRows;
    let source = reader();
    let selection = SelectedRows::new(&source, &[2, 0, 0, 1]);
    assert_eq!(selection.indices(), &[2, 0, 0, 1]);
    let mut buffer = [-1.; 10];
    let b = selection.read_block(1..4, 1..3, &mut buffer).unwrap();
    assert_eq!(b.values(), &[2., 3., 2., 3., 5., 6.]);
    assert_eq!(buffer[6..], [-1.; 4]);
    assert_eq!(source.reads.get(), 2);
    assert_eq!(source.cells.get(), 6);
    let matrix = BufferedMatrix::new(selection, [3, 2]);
    assert_eq!(
        matrix.matvec(&vec![1., 1., 1.]).unwrap(),
        &[24., 6., 6., 15.]
    );
    assert_eq!(
        matrix.mat_transpose_vec(&vec![1., 2., 3., 4.]).unwrap(),
        &[28., 38., 48.]
    );
}

#[test]
fn selected_rows_split_sorted_spans_without_splitting_consecutive_runs() {
    let source = Reader::new([16, 1], (0..16).map(f64::from).collect());
    let selection = lazymatrix::SelectedRows::new(&source, &[1, 3, 4, 5, 6, 7, 8, 9, 11, 14])
        .with_read_ahead(4);
    let mut buffer = [0.; 10];
    let block = selection.read_block(0..10, 0..1, &mut buffer).unwrap();
    assert_eq!(block.values(), &[1., 3., 4., 5., 6., 7., 8., 9., 11., 14.]);
    // Read 1..5, 5..10 and 11..15.
    assert_eq!(source.reads.get(), 3);
    assert_eq!(source.cells.get(), 13);
}

#[test]
fn selected_rows_bridge_only_permitted_gaps_and_recover_after_failure() {
    use lazymatrix::SelectedRows;
    for (limit, reads, cells) in [(0, 2, 4), (5, 2, 4), (6, 1, 6)] {
        let source = reader();
        let selection = SelectedRows::new(&source, &[0, 2]).with_read_ahead(limit);
        let mut buf = [99.; 6];
        let b = selection.read_block(0..2, 1..3, &mut buf).unwrap();
        assert_eq!(b.values(), &[2., 3., 8., 9.]);
        assert_eq!(buf[4..], [99.; 2]);
        assert_eq!(source.reads.get(), reads);
        assert_eq!(source.cells.get(), cells);
    }
    let mut source = reader();
    source.fail_at = Some(2);
    let selection = SelectedRows::new(&source, &[2, 0]);
    let mut buf = [99.; 6];
    assert!(selection.read_block(0..2, 0..2, &mut buf).is_err());
    assert_eq!(buf[4..], [99.; 2]);
    assert_eq!(
        selection.read_block(0..2, 0..2, &mut buf).unwrap().values(),
        &[7., 8., 1., 2.]
    );
}

#[test]
fn selected_rows_validate_before_io_and_skip_empty_reads() {
    use lazymatrix::SelectedRows;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let source = reader();
    let selection = SelectedRows::new(&source, &[1]);
    assert!(catch_unwind(AssertUnwindSafe(|| SelectedRows::new(&source, &[3]))).is_err());
    for (rows, columns) in [(0..2, 0..1), (0..1, 0..4), (0..1, 0..2)] {
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                let _ = selection.read_block(rows, columns, &mut [0.]);
            }))
            .is_err()
        );
    }
    selection.read_block(0..1, 1..1, &mut []).unwrap();
    SelectedRows::new(&source, &[])
        .read_block(0..0, 0..3, &mut [])
        .unwrap();
    assert_eq!(source.reads.get(), 0);
}

#[test]
fn selected_products_reuse_the_callers_buffer_and_retry_failed_runs() {
    use lazymatrix::SelectedRows;
    let mut source = reader();
    source.fail_at = Some(2);
    let selected = SelectedRows::new(&source, &[0, 2, 0]).with_read_ahead(99);
    let mut buf = [99.; 10];
    let mut out = [0.; 3];
    let matrix = BufferedMatrix::with_buffer(&selected, [3, 3], &mut buf);
    assert!(matrix.matvec_into(&[1.; 3], &mut out).is_err());
    matrix.matvec_into(&[1.; 3], &mut out).unwrap();
    assert_eq!(out, [6., 24., 6.]);
    assert_eq!(source.cells.get(), 24);
    assert_eq!(buf, [1., 2., 3., 4., 5., 6., 7., 8., 9., 99.]);
}

#[test]
fn sorted_products_bridge_gaps_only_within_both_budgets() {
    use lazymatrix::SelectedRows;
    for (height, limit, reads, cells) in [(2, 9, 2, 6), (3, 8, 2, 6), (3, 9, 1, 9)] {
        let source = reader();
        let selection = SelectedRows::new(&source, &[0, 2]).with_read_ahead(limit);
        let matrix = BufferedMatrix::new(&selection, [height, 3]);
        assert_eq!(matrix.matvec(&vec![1.; 3]).unwrap(), &[6., 24.]);
        assert_eq!(source.reads.get(), reads);
        assert_eq!(source.cells.get(), cells);
    }
}

#[test]
fn paired_transpose_reads_once_and_matches_individual_products() {
    use lazymatrix::ColumnNormalizationParams;
    let x = vec![1e16, -1e16, 0.125];
    let y = vec![1., -2., 3.];
    for centers in [None, Some(vec![1., 2., 3.])] {
        for scales in [None, Some(vec![3., -7., 13.])] {
            let params = ColumnNormalizationParams::from_parts(3, centers.clone(), scales);
            let source = reader();
            let matrix = BufferedMatrix::new(&source, [2, 2]);
            let (mut u, mut v) = ([f64::NAN; 3], [f64::NAN; 3]);
            matrix
                .mat_transpose_vec_pair_into(&params.view(), [&x, &y], [&mut u, &mut v])
                .unwrap();
            assert_eq!(source.reads.get(), 4);
            assert_eq!(source.cells.get(), 9);
            let design = params.apply(matrix);
            assert_eq!(design.mat_transpose_vec(&x).unwrap(), u);
            assert_eq!(design.mat_transpose_vec(&y).unwrap(), v);
        }
    }
}

#[test]
fn supplied_columns_skip_only_their_own_reads_and_preserve_both_sums() {
    use lazymatrix::{BlockColumn, ColumnNormalizationParams};
    let source = Reader::new([3, 5], (1..=15).map(f64::from).collect());
    let matrix = BufferedMatrix::new(&source, [2, 4]);
    let x = [1e16, -1e16, 0.125];
    let y = [2., -1., 3.];
    let columns = [
        (1, BlockColumn::new(&[2., 7., 12.])),
        (3, BlockColumn::new(&[4., 9., 14.])),
    ];
    for centers in [None, Some(vec![1., 2., 3., 4., 5.])] {
        let params =
            ColumnNormalizationParams::from_parts(5, centers, Some(vec![-3., 1., 2., 4., 5.]));
        let (mut u, mut v) = ([0.; 5], [0.; 5]);
        source.cells.set(0);
        matrix
            .mat_transpose_vec_pair_with_columns(&params, [&x, &y], [&mut u, &mut v], columns)
            .unwrap();
        assert_eq!(source.cells.get(), 9);
        let (mut a, mut b) = ([0.; 5], [0.; 5]);
        matrix
            .mat_transpose_vec_pair_into(&params, [&x, &y], [&mut a, &mut b])
            .unwrap();
        assert_eq!((u, v), (a, b));
        u[1..4].fill(f64::NAN);
        v[1..4].fill(f64::NAN);
        source.cells.set(0);
        matrix
            .mat_transpose_vec_pair_range(
                &params,
                1..4,
                [&x, &y],
                [&mut u[1..4], &mut v[1..4]],
                columns,
            )
            .unwrap();
        assert_eq!(source.cells.get(), 3);
        assert_eq!((u, v), (a, b));
    }
}

#[test]
#[should_panic(expected = "invalid supplied column index")]
fn paired_transpose_rejects_repeated_supplied_columns() {
    let matrix = BufferedMatrix::new(reader(), [2, 2]);
    let params = lazymatrix::ColumnNormalizationParams::from_parts(3, None, None);
    let column = lazymatrix::BlockColumn::new(&[2., 5., 8.]);
    matrix
        .mat_transpose_vec_pair_with_columns(
            &params,
            [&[1.; 3]; 2],
            [&mut [0.; 3], &mut [0.; 3]],
            [(1, column); 2],
        )
        .unwrap();
}

#[test]
fn paired_transpose_defers_scale_only_corrections_and_recovers_after_failure() {
    let params = lazymatrix::ColumnNormalizationParams::from_parts(3, None, Some(vec![2.; 3]));
    let mut source = reader();
    source.fail_at = Some(2);
    let matrix = BufferedMatrix::new(source, [2, 2]);
    let (mut u, mut v) = ([0.; 3], [0.; 3]);
    let inputs = [&[1., 0., 0.][..], &[0., 1., 0.][..]];
    assert!(
        matrix
            .mat_transpose_vec_pair_into(&params, inputs, [&mut u, &mut v])
            .is_err()
    );
    assert_eq!(u, [1., 2., 0.]);
    assert_eq!(v, [4., 5., 0.]);
    matrix
        .mat_transpose_vec_pair_into(&params, inputs, [&mut u, &mut v])
        .unwrap();
    assert_eq!(u, [0.5, 1., 1.5]);
    assert_eq!(v, [2., 2.5, 3.]);
}

#[test]
fn paired_transpose_borrows_a_prefix_and_retries_only_the_block_suffix() {
    let mut source = reader();
    source.columns.push(vec![1., 4., 7.]);
    source.fail_at = Some(2);
    let matrix = BufferedMatrix::new(&source, [2, 2]);
    let params =
        lazymatrix::ColumnNormalizationParams::from_parts(3, None, Some(vec![2., -2., 4.]));
    let inputs = [&[1., 0., 1.][..], &[0., 1., 1.][..]];
    let (mut u, mut v) = ([f64::NAN; 3], [f64::NAN; 3]);
    assert!(
        matrix
            .mat_transpose_vec_pair_into(&params, inputs, [&mut u, &mut v])
            .is_err()
    );
    // Even the complete borrowed column must remain unscaled on failure.
    assert_eq!(u, [8., 2., 3.]);
    assert_eq!(v, [11., 5., 6.]);
    assert_eq!(source.cells.get(), 6);
    matrix
        .mat_transpose_vec_pair_into(&params, inputs, [&mut u, &mut v])
        .unwrap();
    assert_eq!(source.cells.get(), 12);
    assert_eq!(u, [4., -5., 3.]);
    assert_eq!(v, [5.5, -6.5, 3.75]);
}

#[test]
fn paired_transpose_borrows_indexed_columns_in_logical_order() {
    use lazymatrix::{ColumnNormalizationParams, SelectedRows};
    let mut source = reader();
    source.columns = vec![vec![1., 4., 7.], vec![2., 5., 8.], vec![3., 6., 9.]];
    let rows = [2, 0, 2, 1, 0, 1, 2, 0, 2, 1, 2];
    let x = vec![1e16, 1., -1e16, 0.125, -1., 1e15, -1e15, 0.5, 1., 2., 3.];
    let y = vec![1., -2., 3., 4., 5., -4., 3., -2., 1., 0.25, 0.5];
    let matrix = BufferedMatrix::new(SelectedRows::new(&source, &rows), [2, 2]);
    for centers in [None, Some(vec![1., 2., 3.])] {
        for scales in [None, Some(vec![3., -7., 13.])] {
            let params = ColumnNormalizationParams::from_parts(3, centers.clone(), scales);
            let (mut u, mut v) = ([f64::NAN; 3], [f64::NAN; 3]);
            matrix
                .mat_transpose_vec_pair_into(&params, [&x, &y], [&mut u, &mut v])
                .unwrap();
            let reference = reader();
            let design = params.apply(BufferedMatrix::new(
                SelectedRows::new(&reference, &rows),
                [2, 2],
            ));
            assert_eq!(design.mat_transpose_vec(&x).unwrap(), u);
            assert_eq!(design.mat_transpose_vec(&y).unwrap(), v);
        }
    }
    assert_eq!(source.reads.get(), 0);
}

#[test]
fn update_prefetch_preserves_checked_updates_and_tails() {
    use lazymatrix::{BlockColumn, RawColumn};
    for len in [0, 1, 255, 256, 257, 519] {
        let mut values = (0..len).map(|i| i as f64 / 3.).collect::<Vec<_>>();
        let next = vec![f64::NAN; len];
        for overflow in [false, true] {
            if overflow && len > 0 {
                values[0] = f64::MAX;
            }
            let raw = BlockColumn::new(&values);
            for (hint, offset) in [(&next[..], 0.), (&next[..], 1.), (&next[..len / 2], 0.)] {
                let mut expected = vec![0.25; len];
                let mut actual = expected.clone();
                let valid = raw.affine_add_to_checked(2., offset, &mut expected);
                assert_eq!(
                    raw.with_update_prefetch(hint)
                        .affine_add_to_checked(2., offset, &mut actual),
                    valid
                );
                assert_eq!(actual, expected);
            }
        }
    }
}

#[test]
fn update_prefetch_respects_selected_rows() {
    use lazymatrix::{RawColumn, SelectedRows};
    let mut source = reader();
    source.columns = vec![vec![1., 4., 7.]];
    let rows = SelectedRows::new(&source, &[2, 0, 2]);
    let raw = rows
        .borrow_column(0)
        .unwrap()
        .with_update_prefetch(&[0.; 3]);
    let mut output = vec![1.; 3];
    assert!(raw.affine_add_to_checked(2., 0., &mut output));
    assert_eq!(output, [15., 3., 15.]);
}

#[test]
fn forward_batch_reads_each_selected_block_once_and_matches_vector_order() {
    use lazymatrix::{MatMatInto, MatVec, SelectedRows};
    let mut source = reader();
    for x in &mut source.values {
        *x += 1e15;
    }
    let indices = [0, 2, 1, 1, 2];
    let matrix = BufferedMatrix::new(
        SelectedRows::new(&source, &indices).with_read_ahead(6),
        [3, 2],
    );
    let rhs = DenseBlock::new(&[1., -2., 3., 1., -1., 0.5], 3, 2);
    let mut output = common::MaterializeOutput {
        rows: indices.len(),
        columns: 2,
        values: vec![f64::NAN; indices.len() * 2],
    };
    for centers in [None, Some(vec![1e15; 3])] {
        for scales in [None, Some(vec![3., -2., 7.])] {
            let mut expected = Vec::new();
            source.reads.set(0);
            for k in 0..2 {
                let x = (0..3).map(|i| rhs.get(i, k)).collect::<Vec<_>>();
                expected.push(
                    matrix
                        .matvec_normalized(&x, centers.as_deref(), scales.as_deref())
                        .unwrap(),
                );
            }
            let reads = source.reads.replace(0);
            output.values.fill(f64::NAN);
            matrix
                .matmat_normalized_into(&rhs, centers.as_deref(), scales.as_deref(), &mut output)
                .unwrap();
            assert!(reads > 0);
            assert_eq!(source.reads.get() * 2, reads);
            for (i, row) in output.values.chunks_exact(2).enumerate() {
                assert_eq!(row, [expected[0][i], expected[1][i]]);
            }
        }
    }
}

#[test]
fn forward_batch_validates_before_io_and_overwrites_after_failure() {
    use lazymatrix::MatMatInto;
    let mut source = reader();
    source.fail_at = Some(2);
    let matrix = BufferedMatrix::new(&source, [2, 2]);
    let mut out = common::MaterializeOutput {
        rows: 3,
        columns: 0,
        values: vec![],
    };
    matrix
        .matmat_into(&DenseBlock::new(&[], 3, 0), &mut out)
        .unwrap();
    let invalid = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        matrix
            .matmat_into(&DenseBlock::new(&[], 2, 0), &mut out)
            .unwrap();
    }));
    assert!(invalid.is_err());
    assert_eq!(source.reads.get(), 0);
    out.columns = 2;
    out.values.resize(6, f64::NAN);
    let rhs = DenseBlock::new(&[1., 0., 0., 1., 0., 0.], 3, 2);
    assert!(matrix.matmat_into(&rhs, &mut out).is_err());
    assert_eq!(source.reads.get(), 2);
    matrix.matmat_into(&rhs, &mut out).unwrap();
    assert_eq!(out.values, [1., 2., 4., 5., 7., 8.]);
}

#[test]
fn selected_rows_keep_execution_restrictions() {
    use lazymatrix::{Execution, SelectedRows, Simd};
    let source = reader().with_execution(Execution::serial().with_simd(Simd::Portable));
    let selected = SelectedRows::new(&source, &[2, 0]);
    assert!(selected.execution_policy().is_serial());
    assert_eq!(selected.execution_policy().simd(), Simd::Portable);
}

#[test]
fn additive_batch_accumulates_from_each_output_entry() {
    let large = 2_f64.powi(53);
    let source = Reader::new([2, 2], vec![large, 1., large, -1.]);
    let matrix = BufferedMatrix::new(&source, [2, 1]);
    let rhs = DenseBlock::new(&[1., -1., 1., 2.], 2, 2);
    let mut out = common::MaterializeOutput {
        rows: 2,
        columns: 2,
        values: vec![-large, large, -large, large],
    };
    matrix.matmat_add_into(&rhs, &mut out).unwrap();
    assert_eq!(out.values, [1., 2., -1., -2.]);
    assert_eq!(source.reads.get(), 2);
}

#[test]
fn product_visitors_can_emit_empty_column_major_blocks() {
    use lazymatrix::{BlockLayout, MatMatInto, ProductBlockVisitor};
    struct EmptyFirst;
    impl MatrixShape for EmptyFirst {
        fn nrows(&self) -> usize {
            2
        }
        fn ncols(&self) -> usize {
            1
        }
    }
    impl MatrixErrorType for EmptyFirst {
        type Error = io::Error;
    }
    impl ReadBlock<f64> for EmptyFirst {
        fn read_block<'a>(
            &self,
            rows: Range<usize>,
            _: Range<usize>,
            buffer: &'a mut [f64],
        ) -> io::Result<DenseBlock<'a, f64>> {
            buffer[..rows.len()].fill(3.);
            Ok(DenseBlock::new(&buffer[..rows.len()], rows.len(), 1))
        }
        fn visit_product_block(
            &self,
            rows: Range<usize>,
            cols: Range<usize>,
            buffer: &mut [f64],
            visit: &mut ProductBlockVisitor<'_, f64>,
        ) -> io::Result<()> {
            visit(
                DenseBlock::with_layout(&[], 0, 1, BlockLayout::ColumnMajor),
                None,
            );
            visit(self.read_block(rows, cols, buffer)?, None);
            Ok(())
        }
    }
    let matrix = BufferedMatrix::new(EmptyFirst, [2, 1]);
    assert_eq!(matrix.matvec(&vec![2.]).unwrap(), [6., 6.]);
    assert_eq!(matrix.mat_transpose_vec(&vec![1., 2.]).unwrap(), [9.]);
    let mut out = common::MaterializeOutput {
        rows: 2,
        columns: 2,
        values: vec![0.; 4],
    };
    matrix
        .matmat_into(&DenseBlock::new(&[1., 2.], 1, 2), &mut out)
        .unwrap();
    assert_eq!(out.values, [3., 6., 3., 6.]);
}
