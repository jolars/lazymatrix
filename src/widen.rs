//! Widen packed single-precision blocks in the caller's double-precision buffer.

use crate::{BlockAccess, DenseBlock, MatrixErrorType, MatrixShape, ReadBlock};
use std::ops::Range;

/// Read an [`f32`] source as [`f64`] blocks without allocating a second block.
///
/// The reader writes into the first half of the requested output storage.
/// Conversion runs backwards in place, preserving the returned block layout.
/// Every finite `f32` value is exactly representable in `f64`. Statistics and
/// products on a [`crate::BufferedMatrix`] over this adapter use `f64` arithmetic,
/// including when the source provides specialized single-precision statistics.
/// Source decoding workspace, such as a Zarr chunk, remains additional.
///
/// ```no_run
/// use lazymatrix::{BinaryLayout, BinaryMatrix, BufferedMatrix, WidenF32};
/// # fn main() -> std::io::Result<()> {
/// let file = BinaryMatrix::<f32>::open("x.bin", [1024, 99], BinaryLayout::ColumnMajor)?;
/// let matrix = BufferedMatrix::new(WidenF32::new(file), [1024, 8]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct WidenF32<M> {
    reader: M,
    missing: Option<f32>,
}

impl<M: ReadBlock<f32>> WidenF32<M> {
    /// Wrap an owned or borrowed reader. By default all values are widened.
    pub fn new(reader: M) -> Self {
        Self {
            reader,
            missing: None,
        }
    }

    /// Convert a storage-specific sentinel to NaN before computing statistics
    /// or products. Comparison uses floating-point equality, so either sign of
    /// zero matches a zero sentinel. NaN inputs always remain NaN.
    pub fn with_missing_value(mut self, value: f32) -> Self {
        self.missing = Some(value);
        self
    }

    /// Recover the original reader.
    pub fn into_inner(self) -> M {
        self.reader
    }
}

impl<M: MatrixShape> MatrixShape for WidenF32<M> {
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

impl<M: MatrixErrorType> MatrixErrorType for WidenF32<M> {
    type Error = M::Error;
}

impl<M: ReadBlock<f32>> ReadBlock<f64> for WidenF32<M> {
    fn block_access(&self) -> Option<BlockAccess> {
        self.reader.block_access()
    }

    fn read_block<'a>(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
        buffer: &'a mut [f64],
    ) -> Result<DenseBlock<'a, f64>, Self::Error> {
        let len = crate::traits::validate_rectangle(self, &rows, &columns, buffer.len());
        let (height, width) = (rows.len(), columns.len());
        let output = &mut buffer[..len];
        const { assert!(align_of::<f64>() >= align_of::<f32>()) }
        // SAFETY: the initialized prefix has space for twice this many f32s.
        // Both types accept all bit patterns, including after a failed read.
        // This exclusive reborrow ends before we access output again.
        let scratch =
            unsafe { std::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<f32>(), len) };
        let block = self.reader.read_block(rows, columns, scratch)?;
        assert_eq!(
            (block.nrows(), block.ncols()),
            (height, width),
            "invalid block shape"
        );
        let layout = block.layout();

        for i in (0..len).rev() {
            // SAFETY: slot i is initialized, aligned and in the prefix above.
            // Writing f64 slot i can overwrite only f32 slots 2*i and 2*i+1,
            // whose values are no longer needed after this read.
            let value = unsafe { output.as_ptr().cast::<f32>().add(i).read() };
            output[i] = if self.missing == Some(value) {
                f64::NAN
            } else {
                f64::from(value)
            };
        }
        Ok(DenseBlock::with_layout(output, height, width, layout))
    }
}
