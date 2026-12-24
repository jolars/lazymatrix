//! Logical row selections over fallible rectangular readers.

use crate::{
    BlockAccess, BlockLayout, DenseBlock, MatrixErrorType, MatrixShape, ReadBlock, Scalar,
};
use std::{ops::Range, sync::Mutex};

/// A block reader whose logical row `i` is source row `indices[i]`.
///
/// Selections can be empty, reordered, or repeated. Reads combine consecutive
/// rows and preserve column-major output for packed column-major sources.
/// Statistics over a [`crate::BufferedMatrix`] use only selected observations.
/// A reusable scratch block holds at most the requested number of elements
/// unless [`Self::with_read_ahead`] enables larger reads. Vector products
/// consume the source blocks directly in the caller's buffer and cap
/// read-ahead at its capacity.
///
/// ```no_run
/// use lazymatrix::{BinaryLayout, BinaryMatrix, BufferedMatrix, SelectedRows};
/// # fn main() -> std::io::Result<()> {
/// let x = BinaryMatrix::<f64>::open("x.bin", [100, 4], BinaryLayout::ColumnMajor)?;
/// let rows = SelectedRows::new(&x, &[4, 2, 2, 3]);
/// let matrix = BufferedMatrix::new(rows, [4, 2]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct SelectedRows<'a, M, F = f64> {
    reader: M,
    indices: &'a [usize],
    increasing: bool,
    read_ahead: usize,
    scratch: Mutex<Vec<F>>,
}

impl<'a, M: ReadBlock<F>, F: Scalar> SelectedRows<'a, M, F> {
    /// Borrow the source row indices in logical order.
    ///
    /// # Panics
    /// Panics if any index is outside the source.
    pub fn new(reader: M, indices: &'a [usize]) -> Self {
        assert!(
            indices.iter().all(|&i| i < reader.nrows()),
            "source row out of bounds"
        );
        Self {
            reader,
            indices,
            increasing: indices.windows(2).all(|pair| pair[0] < pair[1]),
            read_ahead: 0,
            scratch: Mutex::new(Vec::new()),
        }
    }

    /// Allow a single read of up to `elements` values to bridge gaps between
    /// increasing indices. This reduces seeks for interleaved selections.
    /// Decoding errors in skipped rows can then fail the read. The default
    /// reads only selected rows. Consecutive runs still use the caller's
    /// requested block size when larger than this limit.
    #[must_use]
    pub fn with_read_ahead(mut self, elements: usize) -> Self {
        self.read_ahead = elements;
        self
    }

    /// Source row for each logical row.
    pub fn indices(&self) -> &'a [usize] {
        self.indices
    }
}

impl<M: MatrixShape, F> MatrixShape for SelectedRows<'_, M, F> {
    fn nrows(&self) -> usize {
        self.indices.len()
    }
    fn ncols(&self) -> usize {
        self.reader.ncols()
    }
}

impl<M: MatrixErrorType, F> MatrixErrorType for SelectedRows<'_, M, F> {
    type Error = M::Error;
}

impl<M: ReadBlock<F>, F: Scalar> ReadBlock<F> for SelectedRows<'_, M, F> {
    fn visit_product_block(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
        buffer: &mut [F],
        visit: &mut crate::ProductBlockVisitor<'_, F>,
    ) -> Result<(), Self::Error> {
        let len = crate::traits::validate_rectangle(self, &rows, &columns, buffer.len());
        if len == 0 {
            return Ok(());
        }
        let limit = self.read_ahead.min(buffer.len()) / columns.len();
        for (_, selected, source) in runs(&self.indices[rows], limit, self.increasing) {
            let shape = (source.len(), columns.len());
            let block = self.reader.read_block(source, columns.clone(), buffer)?;
            assert_eq!((block.nrows(), block.ncols()), shape, "invalid block shape");
            visit(block, (selected.len() != shape.0).then_some(selected));
        }
        Ok(())
    }

    fn read_block<'b>(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
        buffer: &'b mut [F],
    ) -> Result<DenseBlock<'b, F>, Self::Error> {
        let len = crate::traits::validate_rectangle(self, &rows, &columns, buffer.len());
        let indices = &self.indices[rows];
        let (height, width) = (indices.len(), columns.len());
        let out = &mut buffer[..len];
        let layout = match self.reader.block_access() {
            Some(BlockAccess::Packed(order)) => order,
            _ => BlockLayout::RowMajor,
        };
        if len == 0 {
            return Ok(DenseBlock::with_layout(out, height, width, layout));
        }
        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        for (start, selected, source) in runs(indices, self.read_ahead / width, self.increasing) {
            let end = start + selected.len();
            let first = source.start;
            if start == 0 && end == height && source.len() == height {
                return self.reader.read_block(source, columns, out);
            }
            let needed = source.len() * width;
            if needed > scratch.len() {
                let extra = needed - scratch.len();
                scratch.reserve_exact(extra);
                scratch.resize(needed, F::zero());
            }
            let block = self
                .reader
                .read_block(source, columns.clone(), &mut scratch[..needed])?;
            match layout {
                BlockLayout::ColumnMajor => {
                    for (j, col) in out.chunks_exact_mut(height).enumerate() {
                        for i in start..end {
                            col[i] = block.get(indices[i] - first, j);
                        }
                    }
                }
                BlockLayout::RowMajor => {
                    for i in start..end {
                        for j in 0..width {
                            out[i * width + j] = block.get(indices[i] - first, j);
                        }
                    }
                }
            }
        }
        Ok(DenseBlock::with_layout(out, height, width, layout))
    }
}

// Consecutive rows always fit. Only bridge gaps within the read-ahead budget.
fn runs(
    indices: &[usize],
    limit: usize,
    increasing: bool,
) -> impl Iterator<Item = (usize, &[usize], Range<usize>)> {
    let mut end = 0;
    std::iter::from_fn(move || {
        let start = end;
        let first = *indices.get(start)?;
        // Fold indices are sorted. When their whole span fits, avoid
        // rescanning them for every column block and every solver iteration.
        if increasing && indices[indices.len() - 1] - first < limit {
            end = indices.len();
        } else {
            end += 1;
        }
        while end < indices.len() && indices[end] > indices[end - 1] {
            let span = indices[end] - first;
            if span != end - start && span >= limit {
                break;
            }
            end += 1;
        }
        Some((start, &indices[start..end], first..indices[end - 1] + 1))
    })
}
