use std::ops::Range;

use super::{MatrixErrorType, MatrixShape, Scalar};

/// Storage order of a packed matrix or block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockLayout {
    /// Each row occupies consecutive values.
    RowMajor,
    /// Each column occupies consecutive values, as in an R matrix.
    ColumnMajor,
}

/// Physical access patterns for planning rectangular reads.
///
/// These hints describe the source. Always use [`DenseBlock::layout`] to
/// interpret a returned block, even when the reader advertises packed storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BlockAccess {
    /// Consecutive complete rows (row-major) or columns (column-major) can
    /// be read as a single run. Selecting a narrow slice across many rows
    /// or columns can require a separate read for each one.
    Packed(BlockLayout),
    /// A regular grid of storage chunks with shape `[rows, columns]`.
    /// Both dimensions are positive. Align reads to chunk boundaries
    /// starting at the origin to avoid decoding a chunk more than once.
    /// Even a single value can require decoding a full chunk. For sharded
    /// arrays this shape describes the outer shard, including edge padding.
    Chunked([usize; 2]),
}

/// A packed block borrowing caller-owned read storage.
///
/// Dimensions describe the logical rectangle, without storage-chunk padding.
/// Entries are raw matrix values, including fill values and nonfinite values.
#[derive(Clone, Copy, Debug)]
pub struct DenseBlock<'a, F> {
    values: &'a [F],
    nrows: usize,
    ncols: usize,
    layout: BlockLayout,
}

impl<'a, F> DenseBlock<'a, F> {
    /// Borrow packed row-major values with the given logical dimensions.
    ///
    /// # Panics
    /// Panics if the dimensions overflow or their product differs from the
    /// length of `values`.
    pub fn new(values: &'a [F], nrows: usize, ncols: usize) -> Self {
        Self::with_layout(values, nrows, ncols, BlockLayout::RowMajor)
    }

    /// Borrow packed values in the specified storage order.
    ///
    /// # Panics
    /// Panics if the dimensions overflow or do not match the slice length.
    pub fn with_layout(values: &'a [F], nrows: usize, ncols: usize, layout: BlockLayout) -> Self {
        let len = nrows.checked_mul(ncols).expect("block dimensions overflow");
        assert_eq!(values.len(), len, "block dimensions must match values");
        Self {
            values,
            nrows,
            ncols,
            layout,
        }
    }

    /// Storage order of the packed values.
    pub fn layout(&self) -> BlockLayout {
        self.layout
    }

    /// Map an offset in [`Self::values`] to local (row, column) coordinates.
    ///
    /// # Panics
    /// Panics if the offset is outside the block.
    pub fn coordinates(&self, offset: usize) -> (usize, usize) {
        assert!(offset < self.values.len(), "block offset out of bounds");
        match self.layout {
            BlockLayout::RowMajor => (offset / self.ncols, offset % self.ncols),
            BlockLayout::ColumnMajor => (offset % self.nrows, offset / self.nrows),
        }
    }

    /// Borrow packed values in [`Self::layout`] order.
    /// Use [`Self::get`] for layout-independent indexing.
    pub fn values(&self) -> &'a [F] {
        self.values
    }

    /// Read an entry using indices relative to the block.
    ///
    /// # Panics
    /// Panics if either index is outside the logical dimensions.
    pub fn get(&self, row: usize, column: usize) -> F
    where
        F: Copy,
    {
        assert!(
            row < self.nrows && column < self.ncols,
            "block index out of bounds"
        );
        self.values[match self.layout {
            BlockLayout::RowMajor => row * self.ncols + column,
            BlockLayout::ColumnMajor => column * self.nrows + row,
        }]
    }
}

impl<F> MatrixShape for DenseBlock<'_, F> {
    fn nrows(&self) -> usize {
        self.nrows
    }
    fn ncols(&self) -> usize {
        self.ncols
    }
}

/// Callback for [`ReadBlock::visit_product_block`]. The optional indices
/// identify selected source rows relative to the first index in the slice.
pub type ProductBlockVisitor<'a, F> = dyn FnMut(DenseBlock<'_, F>, Option<&[usize]>) + 'a;

/// Experimental fallible access to raw rectangular matrix blocks.
///
/// Unlike borrowed column and row capabilities, this capability may perform
/// decoding and I/O. Callers choose rectangles and provide initialized buffer
/// storage. Implementations overwrite exactly the first `rows.len() *
/// columns.len()` elements and return a packed view of that prefix.
/// Each block reports its storage order through [`DenseBlock::layout`].
/// The unused tail remains unchanged, including after an error. Empty
/// rectangles return empty views without storage reads.
///
/// A returned view borrows only the buffer, preventing its reuse while the view
/// remains live. Backends may require additional chunk and codec workspace;
/// the buffer length is not a bound on total working memory. Reading multiple
/// rectangles in the same storage chunk may decode that chunk repeatedly.
///
/// ```compile_fail
/// use lazymatrix::{ReadBlock, MatrixShape};
/// fn overlapping_reads<M: ReadBlock<f64>>(matrix: &M, buffer: &mut [f64]) {
///     let first = matrix.read_block(0..1, 0..1, buffer).unwrap();
///     let second = matrix.read_block(0..1, 0..1, buffer).unwrap();
///     assert_eq!(first.values(), second.values());
/// }
/// ```
pub trait ReadBlock<F: Scalar>: MatrixShape + MatrixErrorType {
    /// Borrow a dense column, optionally with a logical row selection.
    ///
    /// Return `None` if this would require a read, decoding, gathering, or
    /// allocation. A successful borrow takes constant time and has exactly
    /// `self.nrows()` logical values. The caller must pass `j < self.ncols()`.
    /// Readers without this capability use the default and callers can fall
    /// back to [`Self::read_block`].
    fn borrow_column(&self, _j: usize) -> Option<crate::BlockColumn<'_, F>> {
        None
    }

    /// Describe efficient reads without fetching matrix values.
    ///
    /// The default is `None` for unknown or irregular storage. A hint never
    /// restricts valid rectangles or bounds the reader's decoding workspace.
    fn block_access(&self) -> Option<BlockAccess> {
        None
    }

    /// Provide specialized column statistics for [`crate::BufferedMatrix`].
    ///
    /// Readers implementing [`crate::ColumnStats`] can return `Some(self)` to
    /// retain native scan scheduling. The default streams the configured blocks.
    fn native_column_stats(&self) -> Option<&dyn crate::ColumnStats<F, Error = Self::Error>> {
        None
    }

    /// Stream a rectangle for a vector product, optionally retaining skipped rows.
    ///
    /// The default visits one packed block. A row selection may visit several
    /// blocks in logical order, each spanning all requested columns. With
    /// `Some(indices)`, use only the listed source rows, in order, subtracting
    /// `indices[0]` to index the block. With `None`, use every row. Together
    /// the visits must cover the requested logical rows exactly once.
    ///
    /// # Errors
    /// Propagates read failures. Earlier visits may already have completed.
    ///
    /// # Panics
    /// The bounds and capacity requirements are the same as [`Self::read_block`].
    fn visit_product_block(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
        buffer: &mut [F],
        visit: &mut crate::ProductBlockVisitor<'_, F>,
    ) -> Result<(), Self::Error> {
        let block = self.read_block(rows, columns, buffer)?;
        visit(block, None);
        Ok(())
    }

    /// Read an in-bounds rectangle into caller-owned storage.
    ///
    /// # Errors
    /// Returns the backend's error on a read or decoding failure. No view is
    /// returned; the entire requested prefix is unspecified and must be
    /// discarded. A successful retry overwrites that prefix completely.
    ///
    /// # Panics
    /// Panics for reversed or out-of-bounds ranges, dimension overflow, or a
    /// buffer shorter than the requested number of elements. Implementations
    /// must validate these conditions before accessing storage.
    fn read_block<'buf>(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
        buffer: &'buf mut [F],
    ) -> Result<DenseBlock<'buf, F>, Self::Error>;
}

impl<M: ReadBlock<F> + ?Sized, F: Scalar> ReadBlock<F> for &M {
    fn borrow_column(&self, j: usize) -> Option<crate::BlockColumn<'_, F>> {
        (**self).borrow_column(j)
    }

    fn block_access(&self) -> Option<BlockAccess> {
        (**self).block_access()
    }

    fn native_column_stats(&self) -> Option<&dyn crate::ColumnStats<F, Error = Self::Error>> {
        (**self).native_column_stats()
    }

    fn visit_product_block(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
        buffer: &mut [F],
        visit: &mut crate::ProductBlockVisitor<'_, F>,
    ) -> Result<(), Self::Error> {
        (**self).visit_product_block(rows, columns, buffer, visit)
    }

    fn read_block<'buf>(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
        buffer: &'buf mut [F],
    ) -> Result<DenseBlock<'buf, F>, Self::Error> {
        (**self).read_block(rows, columns, buffer)
    }
}

pub(crate) fn validate_rectangle(
    shape: &impl MatrixShape,
    rows: &Range<usize>,
    columns: &Range<usize>,
    capacity: usize,
) -> usize {
    assert!(
        rows.start <= rows.end && rows.end <= shape.nrows(),
        "block row range out of bounds"
    );
    assert!(
        columns.start <= columns.end && columns.end <= shape.ncols(),
        "block column range out of bounds"
    );
    let len = rows
        .len()
        .checked_mul(columns.len())
        .expect("block dimensions overflow");
    assert!(capacity >= len, "block buffer too short");
    len
}

impl<M: ReadBlock<F> + ?Sized, F: Scalar> ReadBlock<F> for &mut M {
    fn borrow_column(&self, j: usize) -> Option<crate::BlockColumn<'_, F>> {
        (**self).borrow_column(j)
    }

    fn block_access(&self) -> Option<BlockAccess> {
        (**self).block_access()
    }

    fn native_column_stats(&self) -> Option<&dyn crate::ColumnStats<F, Error = Self::Error>> {
        (**self).native_column_stats()
    }

    fn visit_product_block(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
        buffer: &mut [F],
        visit: &mut crate::ProductBlockVisitor<'_, F>,
    ) -> Result<(), Self::Error> {
        (**self).visit_product_block(rows, columns, buffer, visit)
    }

    fn read_block<'buf>(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
        buffer: &'buf mut [F],
    ) -> Result<DenseBlock<'buf, F>, Self::Error> {
        (**self).read_block(rows, columns, buffer)
    }
}
