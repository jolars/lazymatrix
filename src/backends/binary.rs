//! Packed floating-point and byte-encoded files with explicit dimensions and storage order.

#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::{fs::File, io, marker::PhantomData, ops::Range, path::Path};
#[cfg(not(unix))]
use std::{
    io::{Read, Seek, SeekFrom},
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

impl ByteOrder {
    fn is_native(self) -> bool {
        match self {
            Self::Native => true,
            Self::LittleEndian => cfg!(target_endian = "little"),
            Self::BigEndian => cfg!(target_endian = "big"),
        }
    }
}

/// A read-only file of packed IEEE 754 `f32` or `f64` values.
///
/// Supply the shape as `[rows, columns]` regardless of storage order. The
/// payload has no padding between rows or columns. Bytes following it are
/// ignored. Keep the file unchanged while the matrix is in use.
///
/// [`ReadBlock`] reads only the selected cells directly into the caller's
/// buffer in file order. A block spanning the contiguous axis uses one
/// contiguous read. Other blocks use one read per selected row for row-major
/// files or per selected column for column-major files. On Unix, positioned
/// reads allow concurrent calls on the same handle. Other platforms serialize
/// access to the file cursor.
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
    storage: Storage,
    shape: [usize; 2],
    layout: BinaryLayout,
    byte_order: ByteOrder,
    offset: u64,
    scalar: PhantomData<F>,
}

#[derive(Debug)]
enum Storage {
    #[cfg(unix)]
    File(File),
    #[cfg(not(unix))]
    File(Mutex<File>),
    #[cfg(feature = "mmap")]
    Mapped(memmap2::Mmap),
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

    /// Map the payload read-only instead of reading the file on each request.
    ///
    /// Available with the `mmap` feature. Blocks still copy into the caller's
    /// buffer and honor the original byte order and layout. An empty payload
    /// needs no mapping. Mapping an already mapped matrix is a no-op.
    ///
    /// For aligned, native-endian, column-major data, [`ReadBlock::borrow_column`]
    /// can borrow each column directly. Other layouts, unaligned payloads and
    /// byte-swapped values require [`ReadBlock::read_block`].
    ///
    /// # Safety
    /// The caller must ensure that no process or thread modifies the backing
    /// file or truncates it from the start of this call until the matrix is
    /// dropped. A read-only file handle alone does not ensure this.
    ///
    /// # Errors
    /// Returns an error if the payload no longer fits in the file, cannot
    /// fit in the address space, or the operating system rejects the mapping.
    #[cfg(feature = "mmap")]
    pub unsafe fn into_mapped(mut self) -> io::Result<Self> {
        let Storage::File(file) = &mut self.storage else {
            return Ok(self);
        };
        // Opening already checked the payload end against u64 overflow.
        let bytes = self.shape[0] as u64 * self.shape[1] as u64 * size_of::<F>() as u64;
        if bytes == 0 {
            return Ok(self);
        }
        #[cfg(not(unix))]
        let file = file.get_mut().unwrap_or_else(|e| e.into_inner());
        if file.metadata()?.len() < self.offset + bytes {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "file shorter than declared matrix",
            ));
        }
        let len = usize::try_from(bytes)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "matrix too large to map"))?;
        // SAFETY: the caller guarantees the file remains immutable, and
        // the checked range covers only the declared payload.
        let map = unsafe {
            memmap2::MmapOptions::new()
                .offset(self.offset)
                .len(len)
                .map(&*file)?
        };
        self.storage = Storage::Mapped(map);
        Ok(self)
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
        #[cfg(not(unix))]
        let file = Mutex::new(file);
        Ok(Self {
            storage: Storage::File(file),
            shape,
            layout,
            byte_order,
            offset,
            scalar: PhantomData,
        })
    }

    fn read_bytes(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
        output: &mut [u8],
    ) -> io::Result<()> {
        if output.is_empty() {
            return Ok(());
        }
        match &self.storage {
            #[cfg(unix)]
            Storage::File(file) => self.read_runs(rows, columns, output, |position, dst| {
                file.read_exact_at(dst, self.offset + position)
            }),
            #[cfg(not(unix))]
            Storage::File(file) => {
                let mut file = file.lock().unwrap_or_else(|e| e.into_inner());
                self.read_runs(rows, columns, output, |position, dst| {
                    file.seek(SeekFrom::Start(self.offset + position))?;
                    file.read_exact(dst)
                })
            }
            #[cfg(feature = "mmap")]
            Storage::Mapped(map) => self.read_runs(rows, columns, output, |position, dst| {
                let start = position as usize;
                dst.copy_from_slice(&map[start..start + dst.len()]);
                Ok(())
            }),
        }
    }

    fn read_runs(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
        output: &mut [u8],
        mut read: impl FnMut(u64, &mut [u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        let (outer, inner, stride) = match self.layout {
            BinaryLayout::RowMajor => (rows, columns, self.ncols()),
            BinaryLayout::ColumnMajor => (columns, rows, self.nrows()),
        };
        // Adjacent complete rows or columns form a single run. The checked
        // end offset bounds all positions within the requested rectangle.
        let contiguous = inner.len() == stride;
        let runs = if contiguous { 1 } else { outer.len() };
        let run_len = if contiguous {
            output.len()
        } else {
            inner.len() * size_of::<F>()
        };
        let size = size_of::<F>();
        let native = self.byte_order.is_native();
        for (lane, dst) in outer.take(runs).zip(output.chunks_exact_mut(run_len)) {
            let start = lane as u64 * stride as u64 + inner.start as u64;
            read(start * size as u64, dst)?;
            if !native {
                for value in dst.chunks_exact_mut(size) {
                    value.reverse();
                }
            }
        }
        Ok(())
    }

    fn decode_rect<'a>(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
        buffer: &'a mut [f64],
        decode: impl Fn(&[u8]) -> io::Result<f64>,
    ) -> io::Result<DenseBlock<'a, f64>> {
        let len = crate::traits::validate_rectangle(self, &rows, &columns, buffer.len());
        let (height, width) = (rows.len(), columns.len());
        let output = &mut buffer[..len];
        let bytes = BinaryMatrix::<f64>::as_bytes(output);
        let size = size_of::<F>();
        self.read_bytes(rows, columns, &mut bytes[..len * size])?;
        // Expand backwards so unread integers remain intact.
        for i in (0..len).rev() {
            let value = decode(&bytes[i * size..][..size])?;
            bytes[i * 8..][..8].copy_from_slice(&value.to_ne_bytes());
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
            #[cfg(feature = "mmap")]
            fn borrow_column(&self, j: usize) -> Option<crate::BlockColumn<'_, $float>> {
                let Storage::Mapped(map) = &self.storage else {
                    return None;
                };
                if self.layout != BinaryLayout::ColumnMajor || !self.byte_order.is_native() {
                    return None;
                }
                // SAFETY: all bit patterns are valid floats. The immutable
                // mapping outlives the slice. Reject unaligned payloads.
                let (prefix, values, suffix) = unsafe { map.align_to::<$float>() };
                if !prefix.is_empty() || !suffix.is_empty() {
                    return None;
                }
                assert!(j < self.ncols(), "column index out of bounds");
                let start = j * self.nrows();
                Some(crate::BlockColumn::new(
                    &values[start..start + self.nrows()],
                ))
            }

            fn block_access(&self) -> Option<crate::BlockAccess> {
                Some(crate::BlockAccess::Packed(self.layout))
            }

            fn read_block<'a>(
                &self,
                rows: Range<usize>,
                columns: Range<usize>,
                buffer: &'a mut [$float],
            ) -> io::Result<DenseBlock<'a, $float>> {
                let len = crate::traits::validate_rectangle(self, &rows, &columns, buffer.len());
                let (height, width) = (rows.len(), columns.len());
                let output = &mut buffer[..len];
                self.read_bytes(rows, columns, Self::as_bytes(output))?;
                Ok(DenseBlock::with_layout(output, height, width, self.layout))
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
        self.codes
            .decode_rect(rows, columns, buffer, |b| Ok(self.table[usize::from(b[0])]))
    }
}

/// Read packed signed or unsigned 8-, 16-, 32- or 64-bit integers as doubles.
///
/// Each block expands in place in the caller's buffer, preserving storage order.
/// All integers are data unless a missing value is specified. A read returns
/// [`io::ErrorKind::InvalidData`] if a value cannot be represented exactly as
/// an `f64`. Keep the file unchanged while reading.
///
/// ```no_run
/// use lazymatrix::{BinaryLayout, IntegerMatrix};
/// # fn main() -> std::io::Result<()> {
/// let matrix = IntegerMatrix::<i16>::open("counts.bin", [100, 4], BinaryLayout::ColumnMajor)?
///     .with_missing_value(i16::MIN);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct IntegerMatrix<I> {
    storage: BinaryMatrix<I>,
    missing: Option<I>,
}

impl<I> IntegerMatrix<I>
where
    Self: ReadBlock<f64>,
{
    /// Open a little-endian matrix at byte zero.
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

    /// Open packed integers starting at the given byte offset.
    ///
    /// # Errors
    /// Returns an error for an overflowing extent, short file or I/O failure.
    pub fn open_with_options(
        path: impl AsRef<Path>,
        shape: [usize; 2],
        layout: BinaryLayout,
        byte_order: ByteOrder,
        offset: u64,
    ) -> io::Result<Self> {
        Ok(Self {
            storage: BinaryMatrix::open_storage(path, shape, layout, byte_order, offset)?,
            missing: None,
        })
    }

    /// Decode this stored value as NaN before converting other integers.
    pub fn with_missing_value(mut self, value: I) -> Self {
        self.missing = Some(value);
        self
    }
}

impl<I> MatrixShape for IntegerMatrix<I> {
    fn nrows(&self) -> usize {
        self.storage.nrows()
    }
    fn ncols(&self) -> usize {
        self.storage.ncols()
    }
}

impl<I> MatrixErrorType for IntegerMatrix<I> {
    type Error = io::Error;
}

macro_rules! integer_reader {
    ($integer:ty) => {
        impl ReadBlock<f64> for IntegerMatrix<$integer> {
            fn block_access(&self) -> Option<crate::BlockAccess> {
                Some(crate::BlockAccess::Packed(self.storage.layout))
            }

            fn read_block<'a>(
                &self,
                rows: Range<usize>,
                columns: Range<usize>,
                buffer: &'a mut [f64],
            ) -> io::Result<DenseBlock<'a, f64>> {
                self.storage.decode_rect(rows, columns, buffer, |bytes| {
                    let value = <$integer>::from_ne_bytes(bytes.try_into().unwrap());
                    if self.missing == Some(value) {
                        return Ok(f64::NAN);
                    }
                    let result = value as f64;
                    // A cast back to the source type would saturate at its maximum.
                    if size_of::<$integer>() == 8 && result as i128 != i128::from(value) {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "integer cannot be represented exactly as f64",
                        ));
                    }
                    Ok(result)
                })
            }
        }
    };
}

integer_reader!(i8);
integer_reader!(u8);
integer_reader!(i16);
integer_reader!(u16);
integer_reader!(i32);
integer_reader!(u32);
integer_reader!(i64);
integer_reader!(u64);
