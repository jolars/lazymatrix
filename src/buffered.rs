use std::{cell::RefCell, marker::PhantomData, ops::ControlFlow};

use crate::{
    DenseBlock, MatTransposeVec, MatTransposeVecInto, MatVec, MatVecInto, MatrixErrorType,
    MatrixShape, ReadBlock, Scalar, VectorOwned, VectorView, VectorViewMut,
};

/// A synchronous matrix operator that reuses one buffer for raw block reads.
///
/// Wrap an owned reader or a reference to one. Each product scans blocks in
/// row-major block order, clipping the last block on each axis. Align the block
/// shape with storage chunks to avoid repeated decoding. The reader may need
/// additional storage for I/O and decoding. Keep the data stable across scans.
///
/// Products require only [`ReadBlock`]. Fitting delegates to the reader when it
/// implements [`crate::ColumnStats`]. Otherwise, use [`crate::LazyMatrix::from_parts`]
/// with previously fitted parameters. The shared buffer makes this adapter
/// single-threaded (`!Sync`) and scans cannot be nested.
///
/// ```
/// use lazymatrix::{BufferedMatrix, MatVec, ReadBlock};
///
/// fn row_sums<M: ReadBlock<f64>>(reader: &M) -> Result<Vec<f64>, M::Error> {
///     let matrix = BufferedMatrix::new(reader, [256, 32]);
///     matrix.matvec(&vec![1.0; reader.ncols()])
/// }
/// ```
pub struct BufferedMatrix<M, F = f64, B = Vec<F>> {
    reader: M,
    block_shape: [usize; 2],
    buffer: RefCell<B>,
    scalar: PhantomData<F>,
}

fn capacity([rows, cols]: [usize; 2]) -> usize {
    assert!(rows > 0 && cols > 0, "block dimensions must be positive");
    rows.checked_mul(cols).expect("block dimensions overflow")
}

impl<M: ReadBlock<F>, F: Scalar> BufferedMatrix<M, F> {
    /// Allocate a reusable buffer for `[rows, columns]` entries.
    ///
    /// # Panics
    /// Panics for zero dimensions or if the buffer size overflows.
    pub fn new(reader: M, block_shape: [usize; 2]) -> Self {
        Self {
            reader,
            block_shape,
            buffer: RefCell::new(vec![F::zero(); capacity(block_shape)]),
            scalar: PhantomData,
        }
    }
}

impl<'a, M: ReadBlock<F>, F: Scalar> BufferedMatrix<M, F, &'a mut [F]> {
    /// Borrow initialized storage for one block. The unused tail is untouched.
    ///
    /// # Panics
    /// Panics for zero dimensions, dimension overflow, or insufficient storage.
    pub fn with_buffer(reader: M, block_shape: [usize; 2], buffer: &'a mut [F]) -> Self {
        let len = capacity(block_shape);
        assert!(buffer.len() >= len, "block buffer too short");
        Self {
            reader,
            block_shape,
            buffer: RefCell::new(&mut buffer[..len]),
            scalar: PhantomData,
        }
    }
}

impl<M, F, B> BufferedMatrix<M, F, B> {
    /// Borrow the underlying block reader.
    pub fn reader(&self) -> &M {
        &self.reader
    }

    /// Recover the reader and release the buffer.
    pub fn into_inner(self) -> M {
        self.reader
    }

    /// Maximum logical block dimensions in row, column order.
    pub fn block_shape(&self) -> [usize; 2] {
        self.block_shape
    }
}

impl<M: MatrixShape, F, B> MatrixShape for BufferedMatrix<M, F, B> {
    fn nrows(&self) -> usize {
        self.reader.nrows()
    }
    fn ncols(&self) -> usize {
        self.reader.ncols()
    }
    fn execution_policy(&self) -> crate::Execution {
        self.reader.execution_policy()
    }
}

impl<M: MatrixErrorType, F, B> MatrixErrorType for BufferedMatrix<M, F, B> {
    type Error = M::Error;
}

impl<M: ReadBlock<F>, F: Scalar, B: AsMut<[F]>> BufferedMatrix<M, F, B> {
    /// Visit each raw block with its starting row and column in the matrix.
    /// Return [`ControlFlow::Break`] to stop before the next read. Empty matrices
    /// perform no reads. The block is valid only during the callback.
    ///
    /// # Errors
    /// Returns the first reader error without visiting the failed block.
    ///
    /// # Panics
    /// Panics if a scan is already active or the reader returns the wrong shape.
    pub fn scan<T>(
        &self,
        mut visit: impl FnMut(usize, usize, DenseBlock<'_, F>) -> ControlFlow<T>,
    ) -> Result<ControlFlow<T>, M::Error> {
        let (n, p) = (self.nrows(), self.ncols());
        let [height, width] = self.block_shape;
        let mut buffer = self.buffer.borrow_mut();
        if p == 0 {
            return Ok(ControlFlow::Continue(()));
        }
        for row in (0..n).step_by(height) {
            let rows = row..row.saturating_add(height).min(n);
            for col in (0..p).step_by(width) {
                let cols = col..col.saturating_add(width).min(p);
                let shape = (rows.len(), cols.len());
                let block = self
                    .reader
                    .read_block(rows.clone(), cols, buffer.as_mut())?;
                assert_eq!((block.nrows(), block.ncols()), shape, "invalid block shape");
                if let ControlFlow::Break(value) = visit(row, col, block) {
                    return Ok(ControlFlow::Break(value));
                }
            }
        }
        Ok(ControlFlow::Continue(()))
    }
}

impl<M: ReadBlock<F>, F: Scalar, B: AsMut<[F]>, X: VectorView<F>, Y: VectorViewMut<F>>
    MatVecInto<X, Y> for BufferedMatrix<M, F, B>
{
    fn matvec_into(&self, x: &X, out: &mut Y) -> Result<(), M::Error> {
        assert_eq!(x.len(), self.ncols(), "matvec input dimension mismatch");
        assert_eq!(out.len(), self.nrows(), "matvec output dimension mismatch");
        for i in 0..out.len() {
            out.set(i, F::zero());
        }
        let _ = self.scan::<()>(|row, col, block| {
            for (i, values) in block.values().chunks_exact(block.ncols()).enumerate() {
                let sum = values
                    .iter()
                    .enumerate()
                    .fold(out.get(row + i), |acc, (j, &v)| acc + v * x.get(col + j));
                out.set(row + i, sum);
            }
            ControlFlow::Continue(())
        })?;
        Ok(())
    }
}

impl<M: ReadBlock<F>, F: Scalar, B: AsMut<[F]>, X: VectorView<F>, Y: VectorViewMut<F>>
    MatTransposeVecInto<X, Y> for BufferedMatrix<M, F, B>
{
    fn mat_transpose_vec_into(&self, x: &X, out: &mut Y) -> Result<(), M::Error> {
        assert_eq!(x.len(), self.nrows(), "transpose input dimension mismatch");
        assert_eq!(
            out.len(),
            self.ncols(),
            "transpose output dimension mismatch"
        );
        for j in 0..out.len() {
            out.set(j, F::zero());
        }
        let _ = self.scan::<()>(|row, col, block| {
            for (i, values) in block.values().chunks_exact(block.ncols()).enumerate() {
                let weight = x.get(row + i);
                for (j, &v) in values.iter().enumerate() {
                    out.set(col + j, out.get(col + j) + v * weight);
                }
            }
            ControlFlow::Continue(())
        })?;
        Ok(())
    }
}

impl<M: ReadBlock<F>, F: Scalar, B: AsMut<[F]>, V: VectorOwned<F, Owned = V> + VectorViewMut<F>>
    MatVec<V> for BufferedMatrix<M, F, B>
{
    fn matvec(&self, x: &V) -> Result<V, M::Error> {
        let mut out = V::owned_from_fn(self.nrows(), |_| F::zero());
        self.matvec_into(x, &mut out)?;
        Ok(out)
    }
}

impl<M: ReadBlock<F>, F: Scalar, B: AsMut<[F]>, V: VectorOwned<F, Owned = V> + VectorViewMut<F>>
    MatTransposeVec<V> for BufferedMatrix<M, F, B>
{
    fn mat_transpose_vec(&self, x: &V) -> Result<V, M::Error> {
        let mut out = V::owned_from_fn(self.ncols(), |_| F::zero());
        self.mat_transpose_vec_into(x, &mut out)?;
        Ok(out)
    }
}
