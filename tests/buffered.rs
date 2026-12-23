use std::{
    cell::Cell,
    io,
    ops::{ControlFlow, Range},
};

use approx::assert_abs_diff_eq;
use lazymatrix::{
    BufferedMatrix, DenseBlock, LazyMatrix, MatTransposeVec, MatTransposeVecInto, MatVec,
    MatVecInto, MatrixErrorType, MatrixShape, ReadBlock, Scalar,
};

struct Reader<F> {
    shape: [usize; 2],
    values: Vec<F>,
    reads: Cell<usize>,
    fail_at: Option<usize>,
}

impl<F> Reader<F> {
    fn new(shape: [usize; 2], values: Vec<F>) -> Self {
        Self {
            shape,
            values,
            reads: Cell::new(0),
            fail_at: None,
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
    fn read_block<'a>(
        &self,
        rows: Range<usize>,
        cols: Range<usize>,
        buffer: &'a mut [F],
    ) -> io::Result<DenseBlock<'a, F>> {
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
