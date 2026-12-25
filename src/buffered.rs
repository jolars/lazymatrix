use std::{
    cell::RefCell,
    marker::PhantomData,
    ops::{ControlFlow, Range},
};

use crate::{
    BlockLayout, DenseBlock, MatMatInto, MatTransposeVec, MatTransposeVecInto, MatVec, MatVecInto,
    MatrixErrorType, MatrixRead, MatrixShape, MatrixTraversal, MatrixWrite, RawColumn, ReadBlock,
    Scalar, VectorOwned, VectorView, VectorViewMut,
};

// A product block can span a subset of the source rows, while a borrowed
// column starts at source row zero. Indices use the corresponding origin.
fn paired_column<F: Scalar>(
    values: &[F],
    rows: Option<(&[usize], usize)>,
    [x, y]: [&[F]; 2],
    [mut a, mut b]: [F; 2],
    center: Option<F>,
    scale: Option<F>,
) -> [F; 2] {
    assert_eq!(x.len(), y.len());
    let raw = |i| values[rows.map_or(i, |(ids, start)| ids[i] - start)];
    let mut i = 0;
    if let (Some(c), Some(s)) = (center, scale) {
        // Batch independent divisions, then add in logical row order. Multiple
        // partial sums or multiplying by a reciprocal would change rounding.
        while i + 8 <= x.len() {
            let batch: [F; 8] = std::array::from_fn(|k| raw(i + k));
            let z = batch.map(|value| (value - c) / s);
            for k in 0..8 {
                a = a + z[k] * x[i + k];
                b = b + z[k] * y[i + k];
            }
            i += 8;
        }
    }
    for i in i..x.len() {
        let value = raw(i);
        let z = center.map_or(value, |c| {
            let centered = value - c;
            scale.map_or(centered, |s| centered / s)
        });
        a = a + z * x[i];
        b = b + z * y[i];
    }
    [a, b]
}

/// A synchronous matrix operator that reuses one buffer for raw block reads.
///
/// Wrap an owned reader or a reference to one. Block-based products scan in
/// row-major block order, clipping the last block on each axis. Within each
/// block, products and traversal follow the reader's storage order. Align the block
/// shape with storage chunks to avoid repeated decoding. The reader may need
/// additional storage for I/O and decoding. Keep the data stable across scans.
///
/// Products and column fitting require only [`ReadBlock`]. Centered products
/// subtract centers and apply scales before summing each block's contributions
/// to preserve small differences between large values. [Batched forward
/// products](MatMatInto) stream the blocks once for all right-hand sides,
/// using only the caller's output and the existing block buffer.
///
/// Unless the reader supplies [`ReadBlock::native_column_stats`], fitting uses
/// O(ncols) additional workspace. Means, extrema and uncentered norms take one scan.
/// Standard deviations and mean- or minimum-centered norms take two. Exact medians
/// and quantile ranges share repeated scans whose count depends on the data.
/// The shared buffer makes this adapter single-threaded (`!Sync`). Scans
/// cannot be nested. Rectangular traversal reads only the selected cells
/// and reports their original matrix coordinates.
///
/// ```
/// use lazymatrix::{BufferedMatrix, ColumnNormalization, LazyMatrix, MatVec, ReadBlock};
///
/// fn predict<M: ReadBlock<f64>>(reader: &M, coefficients: &Vec<f64>) -> Result<Vec<f64>, M::Error> {
///     let matrix = BufferedMatrix::new(reader, [256, 32]);
///     let design = LazyMatrix::new(matrix, ColumnNormalization::standardize())?;
///     design.matvec(coefficients)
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
    /// Check [`DenseBlock::layout`] before interpreting its flat values.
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
        visit: impl FnMut(usize, usize, DenseBlock<'_, F>) -> ControlFlow<T>,
    ) -> Result<ControlFlow<T>, M::Error> {
        self.scan_in(0..self.nrows(), 0..self.ncols(), visit)
    }

    fn scan_in<T>(
        &self,
        row_range: Range<usize>,
        col_range: Range<usize>,
        mut visit: impl FnMut(usize, usize, DenseBlock<'_, F>) -> ControlFlow<T>,
    ) -> Result<ControlFlow<T>, M::Error> {
        let (n, p) = (row_range.end, col_range.end);
        let [height, width] = self.block_shape;
        let mut buffer = self.buffer.borrow_mut();
        if col_range.is_empty() {
            return Ok(ControlFlow::Continue(()));
        }
        for row in row_range.step_by(height) {
            let rows = row..row.saturating_add(height).min(n);
            for col in col_range.clone().step_by(width) {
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

    fn product_into<N: Scalar, X: VectorView<F>, Y: VectorViewMut<F>>(
        &self,
        transpose: bool,
        x: &X,
        out: &mut Y,
        centers: Option<&[N]>,
        scales: Option<&[N]>,
    ) -> Result<(), M::Error> {
        let len = self.output_len(transpose, x.len());
        assert_eq!(out.len(), len, "product output dimension mismatch");
        if centers.is_some() {
            crate::gram::validate_normalization(self.ncols(), centers, scales);
        }
        for i in 0..len {
            out.set(i, F::zero());
        }
        self.visit_products(0..self.ncols(), |row, col, block, n, indices| {
            let product = Product {
                transpose,
                x,
                out: &mut *out,
                centers,
                scales,
                row,
                col,
            };
            product.accumulate_selected(block, n, indices);
        })
    }

    /// Compute two column-normalized transpose products in a single scan.
    ///
    /// Each input has one entry per row and each output has one per column.
    /// Both products use the same normalized entries and accumulate independently
    /// in logical row order. The scan uses [`ReadBlock::borrow_column`] until
    /// the first unavailable column, then reads the remaining columns in blocks.
    /// Indexed columns retain their logical row order without gathering.
    /// No additional block or vector storage is allocated.
    ///
    /// # Errors
    /// Returns the first read error. Both outputs may be partially written.
    ///
    /// # Panics
    /// Panics if the parameters or vectors have the wrong dimensions.
    pub fn mat_transpose_vec_pair_into<S: AsRef<[F]>>(
        &self,
        params: &crate::ColumnNormalizationParams<F, S>,
        [x, y]: [&[F]; 2],
        [u, v]: [&mut [F]; 2],
    ) -> Result<(), M::Error> {
        let columns = (0..self.ncols())
            .take_while(|_| !x.is_empty())
            .map_while(|j| self.reader.borrow_column(j).map(|column| (j, column)));
        self.mat_transpose_vec_pair_with_columns(params, [x, y], [u, v], columns)
    }

    /// Compute paired transpose products using supplied raw columns where available.
    ///
    /// Supply `(index, column)` pairs in strictly increasing index order. Each
    /// column must contain the same raw values in the same logical row order
    /// as the reader. The caller can reuse previously read columns without
    /// copying them. Gaps are read as rectangular blocks, so sparse coverage
    /// can fragment reads on row-major or chunked storage.
    ///
    /// Accumulation and normalization follow [`Self::mat_transpose_vec_pair_into`].
    ///
    /// # Errors
    /// Returns the first block read error. Both outputs may be partially written.
    ///
    /// # Panics
    /// Panics on dimension mismatches or unordered, repeated or out-of-range indices.
    pub fn mat_transpose_vec_pair_with_columns<'a, S: AsRef<[F]>>(
        &self,
        params: &crate::ColumnNormalizationParams<F, S>,
        [x, y]: [&[F]; 2],
        [u, v]: [&mut [F]; 2],
        columns: impl IntoIterator<Item = (usize, crate::BlockColumn<'a, F>)>,
    ) -> Result<(), M::Error>
    where
        F: 'a,
    {
        self.mat_transpose_vec_pair_range(params, 0..self.ncols(), [x, y], [u, v], columns)
    }

    /// Compute paired transpose products for a contiguous range of columns.
    ///
    /// Normalization parameters and supplied column indices refer to the full
    /// matrix. Each output has length `range.len()` and starts at `range.start`.
    /// As in [`Self::mat_transpose_vec_pair_with_columns`], supply raw columns
    /// in strictly increasing order. Pass an empty iterator to read every
    /// column in the range from storage.
    ///
    /// # Errors
    /// Returns the first block read error. Both outputs may be partially written.
    ///
    /// # Panics
    /// Panics on dimension mismatches, an invalid range, or supplied indices
    /// outside the range or out of order.
    pub fn mat_transpose_vec_pair_range<'a, S: AsRef<[F]>>(
        &self,
        params: &crate::ColumnNormalizationParams<F, S>,
        range: Range<usize>,
        [x, y]: [&[F]; 2],
        [u, v]: [&mut [F]; 2],
        columns: impl IntoIterator<Item = (usize, crate::BlockColumn<'a, F>)>,
    ) -> Result<(), M::Error>
    where
        F: 'a,
    {
        assert!(
            range.start <= range.end && range.end <= self.ncols(),
            "invalid column range"
        );
        assert_eq!(
            params.ncols(),
            self.ncols(),
            "normalization dimension mismatch"
        );
        assert_eq!(
            [x.len(), y.len()],
            [self.nrows(); 2],
            "product input dimension mismatch"
        );
        assert_eq!(
            [u.len(), v.len()],
            [range.len(); 2],
            "product output dimension mismatch"
        );
        u.fill(F::zero());
        v.fill(F::zero());
        let centers = params.centers().map(|c| &c[range.clone()]);
        let scales = params.scales().map(|s| &s[range.clone()]);
        let entry = |raw: F, j: usize| match centers {
            Some(c) => {
                let centered = raw - c[j];
                scales.map_or(centered, |s| centered / s[j])
            }
            None => raw,
        };
        let offset = range.start;
        let scan = |range: Range<usize>, u: &mut [F], v: &mut [F]| {
            self.visit_products(range, |row, col, block, n, indices| {
                if n == 0 {
                    return;
                }
                let x = &x[row..row + n];
                let y = &y[row..row + n];
                let source = |i: usize| indices.map_or(i, |ids| ids[i] - ids[0]);
                match block.layout() {
                    BlockLayout::ColumnMajor => {
                        for (j, values) in block.values().chunks_exact(block.nrows()).enumerate() {
                            let j = col + j - offset;
                            [u[j], v[j]] = paired_column(
                                values,
                                indices.map(|ids| (ids, ids[0])),
                                [x, y],
                                [u[j], v[j]],
                                centers.map(|c| c[j]),
                                scales.map(|s| s[j]),
                            );
                        }
                    }
                    BlockLayout::RowMajor => {
                        for i in 0..n {
                            let start = source(i) * block.ncols();
                            for (j, &raw) in block.values()[start..start + block.ncols()]
                                .iter()
                                .enumerate()
                            {
                                let j = col + j - offset;
                                let z = entry(raw, j);
                                u[j] = u[j] + z * x[i];
                                v[j] = v[j] + z * y[i];
                            }
                        }
                    }
                }
            })
        };
        let mut first = offset;
        for (j, column) in columns {
            assert!(j >= first && j < range.end, "invalid supplied column index");
            scan(first..j, u, v)?;
            first = j + 1;
            let j = j - offset;
            assert_eq!(column.len(), x.len(), "invalid column length");
            let (values, rows) = match column.indexed_values() {
                Some((values, ids)) => (values, Some((ids, 0))),
                None => (column.dense_values().unwrap(), None),
            };
            [u[j], v[j]] = paired_column(
                values,
                rows,
                [x, y],
                [F::zero(); 2],
                centers.map(|c| c[j]),
                scales.map(|s| s[j]),
            );
        }
        scan(first..range.end, u, v)?;
        // Match single products: without centering, divide only after
        // accumulating the full raw dot and only after all reads succeed.
        if centers.is_none() {
            if let Some(scales) = scales {
                for (j, &scale) in scales.iter().enumerate() {
                    u[j] = u[j] / scale;
                    v[j] = v[j] / scale;
                }
            }
        }
        Ok(())
    }

    /// Add the raw product `self * rhs` to an initialized output matrix.
    ///
    /// Each entry starts from its existing value and accumulates terms in
    /// column order. All right-hand sides share one scan. This lets callers
    /// include an offset before summing terms that may cancel it.
    ///
    /// # Errors
    /// Returns the first read error. The output may be partially updated.
    ///
    /// # Panics
    /// Panics if the matrix dimensions are incompatible.
    pub fn matmat_add_into<R, O>(&self, rhs: &R, out: &mut O) -> Result<(), M::Error>
    where
        R: MatrixRead<F> + ?Sized,
        O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
    {
        self.batch_into(rhs, None, None, out, true)
    }

    fn batch_into<R, O>(
        &self,
        rhs: &R,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
        add: bool,
    ) -> Result<(), M::Error>
    where
        R: MatrixRead<F> + ?Sized,
        O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
    {
        crate::matmat::validate(self, rhs, out, false);
        crate::gram::validate_normalization(self.ncols(), centers, scales);
        if rhs.ncols() == 0 {
            return Ok(());
        }
        if !add {
            crate::matmat::zero(out);
        }
        self.visit_products(0..self.ncols(), |row, col, block, n, indices| {
            for k in 0..rhs.ncols() {
                let product = Product {
                    transpose: false,
                    x: &Response(rhs, k),
                    out: &mut Response(&mut *out, k),
                    centers,
                    scales,
                    row,
                    col,
                };
                product.accumulate_selected(block, n, indices);
            }
        })
    }

    fn visit_products(
        &self,
        range: Range<usize>,
        mut visit: impl FnMut(usize, usize, DenseBlock<'_, F>, usize, Option<&[usize]>),
    ) -> Result<(), M::Error> {
        if range.is_empty() {
            return Ok(());
        }
        let [height, width] = self.block_shape;
        let mut buffer = self.buffer.borrow_mut();
        for row in (0..self.nrows()).step_by(height) {
            let end = row.saturating_add(height).min(self.nrows());
            for col in range.clone().step_by(width) {
                let columns = col..col.saturating_add(width).min(range.end);
                let count = columns.len();
                let mut next = row;
                self.reader.visit_product_block(
                    row..end,
                    columns,
                    buffer.as_mut(),
                    &mut |block, indices| {
                        let n = indices.map_or(block.nrows(), <[usize]>::len);
                        assert!(
                            n <= end - next && block.ncols() == count,
                            "invalid block shape"
                        );
                        visit(next, col, block, n, indices);
                        next += n;
                    },
                )?;
                assert_eq!(next, end, "incomplete product block");
            }
        }
        Ok(())
    }

    fn output_len(&self, transpose: bool, input: usize) -> usize {
        let (expected, output) = if transpose {
            (self.nrows(), self.ncols())
        } else {
            (self.ncols(), self.nrows())
        };
        assert_eq!(input, expected, "product input dimension mismatch");
        output
    }
}

// Adapt a single response without copying strided inputs or outputs.
// Each response uses the same block arithmetic as a vector product.
struct Response<M>(M, usize);

impl<F: Scalar, M: MatrixRead<F>> VectorView<F> for Response<M> {
    fn len(&self) -> usize {
        self.0.nrows()
    }
    fn get(&self, i: usize) -> F {
        self.0.get(i, self.1)
    }
}

impl<F: Scalar, M: MatrixRead<F> + MatrixWrite<F>> VectorViewMut<F> for Response<M> {
    fn set(&mut self, i: usize, value: F) {
        self.0.set(i, self.1, value);
    }
}

impl<M: ReadBlock<F>, F: Scalar, B: AsMut<[F]>> MatMatInto<F> for BufferedMatrix<M, F, B> {
    fn matmat_into<R, O>(&self, rhs: &R, out: &mut O) -> Result<(), M::Error>
    where
        R: MatrixRead<F> + ?Sized,
        O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
    {
        self.batch_into(rhs, None, None, out, false)
    }

    fn matmat_normalized_into<R, O>(
        &self,
        rhs: &R,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
    ) -> Result<(), M::Error>
    where
        R: MatrixRead<F> + ?Sized,
        O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
    {
        self.matmat_normalized_with_execution(
            rhs,
            centers,
            scales,
            out,
            &crate::Execution::default(),
        )
    }

    fn matmat_normalized_with_execution<R, O>(
        &self,
        rhs: &R,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
        execution: &crate::Execution,
    ) -> Result<(), M::Error>
    where
        R: MatrixRead<F> + ?Sized,
        O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
    {
        // Scale-only vector products divide the coefficients before the scan.
        if centers.is_none() && scales.is_some() {
            return crate::matmat::normalized(self, rhs, centers, scales, out, execution);
        }
        crate::execution::with_serial_scope(execution, || {
            self.batch_into(rhs, centers, scales, out, false)
        })
    }
}

impl<M: ReadBlock<F>, F: Scalar, B: AsMut<[F]>, X: VectorView<F>, Y: VectorViewMut<F>>
    MatVecInto<X, Y> for BufferedMatrix<M, F, B>
{
    fn matvec_into(&self, x: &X, out: &mut Y) -> Result<(), M::Error> {
        self.product_into(false, x, out, None::<&[F]>, None)
    }

    fn matvec_normalized_into<N: Scalar>(
        &self,
        x: &X,
        centers: Option<&[N]>,
        scales: Option<&[N]>,
        out: &mut Y,
    ) -> Result<(), M::Error>
    where
        X: Clone + crate::ElemDivAssign<N> + crate::DotSlice<N>,
        Y: crate::SubScalarAssign<N>,
    {
        if let Some(centers) = centers {
            self.product_into(false, x, out, Some(centers), scales)
        } else {
            crate::traits::matvec_normalized_into(self, x, None, scales, out)
        }
    }
}

impl<M: ReadBlock<F>, F: Scalar, B: AsMut<[F]>, X: VectorView<F>, Y: VectorViewMut<F>>
    MatTransposeVecInto<X, Y> for BufferedMatrix<M, F, B>
{
    fn mat_transpose_vec_into(&self, x: &X, out: &mut Y) -> Result<(), M::Error> {
        self.product_into(true, x, out, None::<&[F]>, None)
    }

    fn mat_transpose_vec_normalized_into<N: Scalar>(
        &self,
        x: &X,
        centers: Option<&[N]>,
        scales: Option<&[N]>,
        out: &mut Y,
    ) -> Result<(), M::Error>
    where
        X: crate::SumEntries<N>,
        Y: crate::ScaledSubSlice<N> + crate::ElemDivAssign<N>,
    {
        if let Some(centers) = centers {
            self.product_into(true, x, out, Some(centers), scales)
        } else {
            crate::traits::mat_transpose_vec_normalized_into(self, x, None, scales, out)
        }
    }
}

impl<M: ReadBlock<F>, F: Scalar, B: AsMut<[F]>, V: VectorOwned<F, Owned = V> + VectorViewMut<F>>
    MatVec<V> for BufferedMatrix<M, F, B>
{
    fn matvec(&self, x: &V) -> Result<V, M::Error> {
        let mut out = V::owned_from_fn(self.output_len(false, x.len()), |_| F::zero());
        self.matvec_into(x, &mut out)?;
        Ok(out)
    }

    fn matvec_normalized<N: Scalar>(
        &self,
        x: &V,
        centers: Option<&[N]>,
        scales: Option<&[N]>,
    ) -> Result<V, M::Error>
    where
        V: Clone + crate::ElemDivAssign<N> + crate::DotSlice<N> + crate::SubScalarAssign<N>,
    {
        let mut out = V::owned_from_fn(self.output_len(false, x.len()), |_| F::zero());
        self.matvec_normalized_into(x, centers, scales, &mut out)?;
        Ok(out)
    }
}

impl<M: ReadBlock<F>, F: Scalar, B: AsMut<[F]>, V: VectorOwned<F, Owned = V> + VectorViewMut<F>>
    MatTransposeVec<V> for BufferedMatrix<M, F, B>
{
    fn mat_transpose_vec(&self, x: &V) -> Result<V, M::Error> {
        let mut out = V::owned_from_fn(self.output_len(true, x.len()), |_| F::zero());
        self.mat_transpose_vec_into(x, &mut out)?;
        Ok(out)
    }

    fn mat_transpose_vec_normalized<N: Scalar>(
        &self,
        x: &V,
        centers: Option<&[N]>,
        scales: Option<&[N]>,
    ) -> Result<V, M::Error>
    where
        V: crate::SumEntries<N> + crate::ScaledSubSlice<N> + crate::ElemDivAssign<N>,
    {
        let mut out = V::owned_from_fn(self.output_len(true, x.len()), |_| F::zero());
        self.mat_transpose_vec_normalized_into(x, centers, scales, &mut out)?;
        Ok(out)
    }
}

impl<M: ReadBlock<F>, F: Scalar, B: AsMut<[F]>> MatrixTraversal<F> for BufferedMatrix<M, F, B> {
    fn traversal_layout(&self) -> crate::TraversalLayout {
        crate::TraversalLayout::Full
    }

    fn for_each_entry(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
        mut visit: impl FnMut(usize, usize, F),
    ) -> Result<(), Self::Error> {
        crate::traits::validate_traversal(self, &rows, &columns);
        let _ = self.scan_in::<()>(rows, columns, |row, col, block| {
            match block.layout() {
                BlockLayout::RowMajor => {
                    for (i, values) in block.values().chunks_exact(block.ncols()).enumerate() {
                        for (j, &value) in values.iter().enumerate() {
                            visit(row + i, col + j, value);
                        }
                    }
                }
                BlockLayout::ColumnMajor => {
                    for (j, values) in block.values().chunks_exact(block.nrows()).enumerate() {
                        for (i, &value) in values.iter().enumerate() {
                            visit(row + i, col + j, value);
                        }
                    }
                }
            }
            ControlFlow::Continue(())
        })?;
        Ok(())
    }
}

struct Product<'a, N, X, Y> {
    transpose: bool,
    x: &'a X,
    out: &'a mut Y,
    centers: Option<&'a [N]>,
    scales: Option<&'a [N]>,
    row: usize,
    col: usize,
}

impl<N: Scalar, X, Y> Product<'_, N, X, Y> {
    fn accumulate_selected<F: Scalar>(
        self,
        block: DenseBlock<'_, F>,
        n: usize,
        indices: Option<&[usize]>,
    ) where
        X: VectorView<F>,
        Y: VectorViewMut<F>,
    {
        if let Some(ids) = indices {
            self.accumulate(block, n, |i| ids[i] - ids[0]);
        } else {
            self.accumulate(block, n, |i| i);
        }
    }

    // Keep the row mapping static in the inner loops. Center before multiplying
    // and add in logical order, including across source block boundaries.
    fn accumulate<F: Scalar>(
        self,
        block: DenseBlock<'_, F>,
        height: usize,
        source: impl Fn(usize) -> usize,
    ) where
        X: VectorView<F>,
        Y: VectorViewMut<F>,
    {
        let Self {
            transpose,
            x,
            out,
            centers,
            scales,
            row,
            col,
            ..
        } = self;
        let entry = |j: usize, value: F| {
            let centered = centers.map_or(value, |c| {
                value - F::from(c[j]).expect("center must convert to the matrix scalar")
            });
            scales.map_or(centered, |s| {
                centered / F::from(s[j]).expect("scale must convert to the matrix scalar")
            })
        };
        match block.layout() {
            BlockLayout::ColumnMajor => {
                for (j, values) in block.values().chunks_exact(block.nrows()).enumerate() {
                    let j = col + j;
                    if transpose {
                        let sum = if let (Some(weights), Some(c), Some(s)) =
                            (x.contiguous_values(), centers, scales)
                        {
                            let weights = &weights[row..row + height];
                            let c =
                                F::from(c[j]).expect("center must convert to the matrix scalar");
                            let s = F::from(s[j]).expect("scale must convert to the matrix scalar");
                            ordered_sum(height, out.get(j), |i| {
                                ((values[source(i)] - c) / s) * weights[i]
                            })
                        } else {
                            (0..height).fold(out.get(j), |acc, i| {
                                acc + entry(j, values[source(i)]) * x.get(row + i)
                            })
                        };
                        out.set(j, sum);
                    } else {
                        let weight = x.get(j);
                        for i in 0..height {
                            out.set(
                                row + i,
                                out.get(row + i) + entry(j, values[source(i)]) * weight,
                            );
                        }
                    }
                }
            }
            BlockLayout::RowMajor => {
                let width = block.ncols();
                for i in 0..height {
                    let start = source(i) * width;
                    let values = &block.values()[start..start + width];
                    if transpose {
                        let weight = x.get(row + i);
                        for (j, &v) in values.iter().enumerate() {
                            let j = col + j;
                            out.set(j, out.get(j) + entry(j, v) * weight);
                        }
                    } else {
                        let sum = if let (Some(weights), Some(c), Some(s)) =
                            (x.contiguous_values(), centers, scales)
                        {
                            let range = col..col + width;
                            let weights = &weights[range.clone()];
                            let c = &c[range.clone()];
                            let s = &s[range];
                            ordered_sum(width, out.get(row + i), |j| {
                                let center = F::from(c[j])
                                    .expect("center must convert to the matrix scalar");
                                let scale =
                                    F::from(s[j]).expect("scale must convert to the matrix scalar");
                                ((values[j] - center) / scale) * weights[j]
                            })
                        } else {
                            values
                                .iter()
                                .enumerate()
                                .fold(out.get(row + i), |acc, (j, &v)| {
                                    acc + entry(col + j, v) * x.get(col + j)
                                })
                        };
                        out.set(row + i, sum);
                    }
                }
            }
        }
    }
}

// Vectorize independent terms while adding in logical order across blocks.
#[inline(always)]
fn ordered_sum<F: Scalar>(n: usize, mut sum: F, term: impl Fn(usize) -> F) -> F {
    let mut j = 0;
    while n - j >= 4 {
        let terms: [F; 4] = std::array::from_fn(|k| term(j + k));
        for v in terms {
            sum = sum + v;
        }
        j += 4;
    }
    for k in j..n {
        sum = sum + term(k);
    }
    sum
}
