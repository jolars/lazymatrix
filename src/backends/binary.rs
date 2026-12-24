//! Packed floating-point and byte-encoded files with explicit dimensions and storage order.

use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    marker::PhantomData,
    ops::Range,
    path::Path,
    sync::Mutex,
};

use crate::{BinaryLayout, DenseBlock, MatrixErrorType, MatrixShape, ReadBlock, Scalar};

/// Byte order of each floating-point value in a [`BinaryMatrix`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ByteOrder {
    /// Least significant byte first.
    LittleEndian,
    /// Most significant byte first.
    BigEndian,
    /// The byte order of the machine reading the file.
    Native,
}

/// A read-only file of packed IEEE 754 `f32` or `f64` values.
///
/// Supply the shape as `[rows, columns]` regardless of storage order. The
/// payload has no padding between rows or columns. Bytes following it are
/// ignored. Keep the file unchanged while the matrix is in use.
///
/// [`ReadBlock`] reads only the selected cells directly into the caller's
/// buffer in file order. A block spanning the contiguous axis needs one seek.
/// Other blocks need one seek per selected row for row-major files or per
/// selected column for column-major files. Reads on one handle are serialized.
/// Wrap the reader in [`crate::BufferedMatrix`] for fitting and products.
///
/// For example, write a numeric matrix with 10,000 rows and 128 columns in
/// R's column-major order. Missing values retain their IEEE NaN representation.
///
/// ```r
/// writeBin(as.double(x), "design.bin", size = 8, endian = "little")
/// ```
///
/// Read eight complete columns per block in Rust.
///
/// ```no_run
/// use lazymatrix::{BinaryLayout, BinaryMatrix, BufferedMatrix, ColumnNormalization, LazyMatrix};
///
/// # fn main() -> std::io::Result<()> {
/// let reader = BinaryMatrix::<f64>::open("design.bin", [10_000, 128], BinaryLayout::ColumnMajor)?;
/// let matrix = BufferedMatrix::new(reader, [10_000, 8]);
/// let design = LazyMatrix::new(matrix, ColumnNormalization::standardize())?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct BinaryMatrix<F = f64> {
    file: Mutex<File>,
    shape: [usize; 2],
    layout: BinaryLayout,
    byte_order: ByteOrder,
    offset: u64,
    scalar: PhantomData<F>,
}

impl<F> MatrixShape for BinaryMatrix<F> {
    fn nrows(&self) -> usize {
        self.shape[0]
    }
    fn ncols(&self) -> usize {
        self.shape[1]
    }
}

impl<F> MatrixErrorType for BinaryMatrix<F> {
    type Error = io::Error;
}

impl<F: Scalar> BinaryMatrix<F>
where
    Self: ReadBlock<F>,
{
    /// Open a little-endian matrix starting at the first byte of the file.
    ///
    /// # Errors
    /// Returns the same errors as [`Self::open_with_options`].
    pub fn open(
        path: impl AsRef<Path>,
        shape: [usize; 2],
        layout: BinaryLayout,
    ) -> io::Result<Self> {
        Self::open_with_options(path, shape, layout, ByteOrder::LittleEndian, 0)
    }

    /// Open a matrix whose first value begins at `offset` bytes from the start.
    /// The offset need not be aligned. Opening checks the file length without
    /// reading any values.
    ///
    /// # Errors
    /// Returns [`io::ErrorKind::InvalidInput`] if the end offset overflows
    /// `u64`, [`io::ErrorKind::UnexpectedEof`] if the file is too short, or
    /// the underlying error if opening the file or querying its length fails.
    pub fn open_with_options(
        path: impl AsRef<Path>,
        shape: [usize; 2],
        layout: BinaryLayout,
        byte_order: ByteOrder,
        offset: u64,
    ) -> io::Result<Self> {
        Self::open_storage(path, shape, layout, byte_order, offset)
    }

    /// Storage order of the file payload.
    pub fn layout(&self) -> BinaryLayout {
        self.layout
    }

    /// Byte order selected when opening the file.
    pub fn byte_order(&self) -> ByteOrder {
        self.byte_order
    }

    /// Byte position of the start of the payload.
    pub fn offset(&self) -> u64 {
        self.offset
    }
}

impl<F> BinaryMatrix<F> {
    fn open_storage(
        path: impl AsRef<Path>,
        shape: [usize; 2],
        layout: BinaryLayout,
        byte_order: ByteOrder,
        offset: u64,
    ) -> io::Result<Self> {
        // File positions can exceed usize on 32-bit hosts even for small reads.
        let end = (shape[0] as u64)
            .checked_mul(shape[1] as u64)
            .and_then(|n| n.checked_mul(size_of::<F>() as u64))
            .and_then(|bytes| offset.checked_add(bytes))
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "matrix end offset overflow")
            })?;
        let file = File::open(path)?;
        if file.metadata()?.len() < end {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "file shorter than declared matrix",
            ));
        }
        Ok(Self {
            file: Mutex::new(file),
            shape,
            layout,
            byte_order,
            offset,
            scalar: PhantomData,
        })
    }

    fn read_rect<'a>(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
        buffer: &'a mut [F],
        as_bytes: impl Fn(&mut [F]) -> &mut [u8],
    ) -> io::Result<DenseBlock<'a, F>> {
        let len = crate::traits::validate_rectangle(self, &rows, &columns, buffer.len());
        let output = &mut buffer[..len];
        let (height, width) = (rows.len(), columns.len());
        if len == 0 {
            return Ok(DenseBlock::with_layout(output, height, width, self.layout));
        }

        let (outer, inner, stride) = match self.layout {
            BinaryLayout::RowMajor => (rows, columns, self.ncols()),
            BinaryLayout::ColumnMajor => (columns, rows, self.nrows()),
        };
        // Adjacent complete rows or columns need only one seek. The checked
        // end offset bounds all positions within the requested rectangle.
        let contiguous = inner.len() == stride;
        let runs = if contiguous { 1 } else { outer.len() };
        let run_len = if contiguous { len } else { inner.len() };
        let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        let size = size_of::<F>();
        let native = match self.byte_order {
            ByteOrder::Native => true,
            ByteOrder::LittleEndian => cfg!(target_endian = "little"),
            ByteOrder::BigEndian => cfg!(target_endian = "big"),
        };
        for (lane, dst) in outer.take(runs).zip(output.chunks_exact_mut(run_len)) {
            let start = lane as u64 * stride as u64 + inner.start as u64;
            file.seek(SeekFrom::Start(self.offset + start * size as u64))?;
            let bytes = as_bytes(dst);
            file.read_exact(bytes)?;
            if !native {
                for value in bytes.chunks_exact_mut(size) {
                    value.reverse();
                }
            }
        }
        Ok(DenseBlock::with_layout(output, height, width, self.layout))
    }
}

macro_rules! binary_reader {
    ($float:ty) => {
        impl BinaryMatrix<$float> {
            fn as_bytes(values: &mut [$float]) -> &mut [u8] {
                // SAFETY: f32 and f64 have no padding and accept every bit
                // pattern, including after a partial read. The byte slice
                // reborrows the same storage for the same lifetime.
                let bytes = std::mem::size_of_val(values);
                unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), bytes) }
            }
        }

        impl ReadBlock<$float> for BinaryMatrix<$float> {
            fn block_access(&self) -> Option<crate::BlockAccess> {
                Some(crate::BlockAccess::Packed(self.layout))
            }

            fn read_block<'a>(
                &self,
                rows: Range<usize>,
                columns: Range<usize>,
                buffer: &'a mut [$float],
            ) -> io::Result<DenseBlock<'a, $float>> {
                self.read_rect(rows, columns, buffer, Self::as_bytes)
            }
        }
    };
}

binary_reader!(f32);
binary_reader!(f64);

/// A packed file of unsigned bytes decoded through a table of 256 doubles.
///
/// Each byte `b` represents `table[b]`. All codes are valid, including 0 and
/// 255. Map missing codes to NaN if appropriate for the file format. Unused
/// entries have no effect. Reads preserve the file layout and expand codes
/// in place in the caller's buffer. Keep the file unchanged while in use.
///
/// ```no_run
/// use lazymatrix::{BinaryLayout, ByteLookupMatrix, ReadBlock};
/// # fn main() -> std::io::Result<()> {
/// let mut table = [f64::NAN; 256];
/// table[..3].copy_from_slice(&[0., 0.5, 1.]);
/// let reader = ByteLookupMatrix::open("codes.bin", [100, 8], BinaryLayout::ColumnMajor, table)?;
/// let mut column = [0.; 100];
/// reader.read_block(0..100, 2..3, &mut column)?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct ByteLookupMatrix {
    codes: BinaryMatrix<u8>,
    table: [f64; 256],
}

impl ByteLookupMatrix {
    /// Open a file with one byte per cell starting at the first byte.
    ///
    /// # Errors
    /// Returns the same errors as [`Self::open_with_offset`].
    pub fn open(
        path: impl AsRef<Path>,
        shape: [usize; 2],
        layout: BinaryLayout,
        table: [f64; 256],
    ) -> io::Result<Self> {
        Self::open_with_offset(path, shape, layout, 0, table)
    }

    /// Open a file with `offset` header bytes before the first code.
    ///
    /// # Errors
    /// Returns an I/O error if the file cannot be opened, the payload is
    /// truncated, or its end offset overflows `u64`.
    pub fn open_with_offset(
        path: impl AsRef<Path>,
        shape: [usize; 2],
        layout: BinaryLayout,
        offset: u64,
        table: [f64; 256],
    ) -> io::Result<Self> {
        let codes = BinaryMatrix::open_storage(path, shape, layout, ByteOrder::Native, offset)?;
        Ok(Self { codes, table })
    }
}

impl MatrixShape for ByteLookupMatrix {
    fn nrows(&self) -> usize {
        self.codes.nrows()
    }
    fn ncols(&self) -> usize {
        self.codes.ncols()
    }
}

impl MatrixErrorType for ByteLookupMatrix {
    type Error = io::Error;
}

impl ReadBlock<f64> for ByteLookupMatrix {
    fn block_access(&self) -> Option<crate::BlockAccess> {
        Some(crate::BlockAccess::Packed(self.codes.layout))
    }

    fn read_block<'a>(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
        buffer: &'a mut [f64],
    ) -> io::Result<DenseBlock<'a, f64>> {
        let len = crate::traits::validate_rectangle(self, &rows, &columns, buffer.len());
        let (height, width) = (rows.len(), columns.len());
        let output = &mut buffer[..len];
        let bytes = BinaryMatrix::<f64>::as_bytes(output);
        self.codes
            .read_rect(rows, columns, &mut bytes[..len], |b| b)?;
        // Expanding backwards leaves all codes before i intact.
        for i in (0..len).rev() {
            let value = self.table[usize::from(bytes[i])];
            bytes[i * 8..][..8].copy_from_slice(&value.to_ne_bytes());
        }
        Ok(DenseBlock::with_layout(
            output,
            height,
            width,
            self.codes.layout,
        ))
    }
}
