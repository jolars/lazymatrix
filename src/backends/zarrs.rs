//! Synchronous matrix operations on chunked Zarr arrays.

// Each release implements array access from the same compatibility source.
#![allow(clippy::duplicate_mod)]

mod scan;
mod submatrix;

#[cfg(feature = "zarrs_v0_22")]
mod v0_22;
#[cfg(feature = "zarrs_v0_23")]
mod v0_23;

use std::fmt;
use std::marker::PhantomData;
use std::ops::Range;

use crate::{
    MatTransposeVec, MatTransposeVecInto, MatTransposeVecScaledInto, MatVec, MatVecInto,
    MatVecScaledInto, MatrixErrorType, MatrixShape, Scalar, VectorView, VectorViewMut,
};

/// Failure to interpret or read a Zarr matrix.
#[derive(Debug)]
#[non_exhaustive]
pub enum ZarrMatrixError {
    /// The array has a rank other than two.
    InvalidRank(usize),
    /// A dimension or decoded chunk cannot be represented in addressable memory.
    SizeOverflow,
    /// The element type is incompatible, or Zarr data could not be read or decoded.
    Array(Box<dyn std::error::Error + Send + Sync>),
}

impl fmt::Display for ZarrMatrixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRank(rank) => {
                write!(f, "expected a two-dimensional Zarr array, got rank {rank}")
            }
            Self::SizeOverflow => {
                f.write_str("Zarr dimension or decoded chunk exceeds addressable memory")
            }
            Self::Array(error) => write!(f, "Zarr matrix: {error}"),
        }
    }
}

impl std::error::Error for ZarrMatrixError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Array(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}

mod private {
    use super::ZarrMatrixError;
    use std::ops::Range;

    pub trait ArrayRead<F> {
        type ReadOptions;
        fn serial_options() -> Self::ReadOptions;
        fn shape(&self) -> &[u64];
        fn validate_scalar(&self) -> Result<(), ZarrMatrixError>;
        fn chunk_grid_shape(&self) -> &[u64];
        fn chunk_shape(&self, indices: &[u64]) -> Result<[u64; 2], ZarrMatrixError>;
        fn chunk_origin(&self, indices: &[u64]) -> Result<[u64; 2], ZarrMatrixError>;
        fn chunk_ranges(
            &self,
            rows: &Range<usize>,
            columns: &Range<usize>,
        ) -> Result<[Range<u64>; 2], ZarrMatrixError>;
        fn read_chunk(
            &self,
            indices: &[u64],
            options: &Self::ReadOptions,
        ) -> Result<Vec<F>, ZarrMatrixError>;
        #[cfg(all(feature = "parallel", not(target_family = "wasm")))]
        fn start_reader<'scope, 'env>(
            &'env self,
            scope: &'scope std::thread::Scope<'scope, 'env>,
            selection: &'env super::scan::Selection,
        ) -> Option<super::scan::ChunkReceiver<F>>
        where
            F: 'env;
    }
}

/// A synchronous readable Zarr array supported by [`ZarrMatrix`].
///
/// Implemented for each enabled zarrs release's `Array<S>` with `f32` and `f64`
/// elements. This trait is sealed; downstream crates cannot implement it.
pub trait ZarrArray<F: Scalar>: private::ArrayRead<F> {}

/// A read-only, two-dimensional Zarr array presented as a matrix.
///
/// The array parameter `A` is the complete zarrs `Array<S>` type, rather than
/// its storage type. Both supported releases can coexist in the same build.
///
/// Supports `f32` and `f64` elements from synchronous readable stores. Products
/// and statistics read chunks in grid order, including fill values for missing
/// chunks. Allocating products use `Vec<F>`; reusable-output products
/// accept [`VectorView`] and [`VectorViewMut`]. No ndarray feature is required.
///
/// Supports column and row normalization. Row fitting uses O(nrows) state;
/// row products normalize entries before accumulation and read each storage
/// chunk once. Row standardization takes two scans, and other row recipes
/// without quantiles take up to three. Working vectors and fitted statistics
/// occupy O(nrows + ncols) memory. Chunk buffers and codec workspaces depend on the
/// largest decoded storage chunk (the outer shard for a sharded array). Choose
/// chunks that fit in RAM. With `parallel`, eligible native scans use a scoped
/// reader to decode the next chunk while the caller processes the current one.
/// Reads and decoding remain serial, with at most two decoded chunks held at
/// once. The overlapped path accepts decoded chunks up to 8 MiB each, including
/// outer shards. Larger chunks use the single-buffer scan.
/// [`crate::Execution::serial`] keeps reads on the calling thread.
/// Median and quantile-range fitting use exact repeated scans with O(ncols)
/// selection state for columns or O(nrows) state for rows. Their scan counts
/// depend on the values; fitting a median and a quantile range together shares
/// those scans.
///
/// The backing array must remain unchanged between normalization and products,
/// and throughout each operation. The adapter provides no snapshot isolation.
/// It deliberately provides no borrowed column or row capabilities, since data
/// must be loaded and decoded before it can be borrowed.
/// [`crate::ReadBlock`] instead loads caller-chosen rectangles into an explicit
/// reusable buffer. Reads decode intersecting chunks serially; chunk and codec
/// workspace is additional to the caller's buffer, including outer shards.
/// [`crate::LazyMatrix::submatrix`] provides normalized rectangular products,
/// weighted operations, and eager conversion through the same bounded reads.
/// Weighted Gram products use fixed panels and may decode chunks repeatedly.
#[derive(Debug)]
pub struct ZarrMatrix<A, F = f64> {
    array: A,
    shape: [usize; 2],
    scalar: PhantomData<F>,
}

impl<A: ZarrArray<F>, F: Scalar> crate::RowStats<F> for ZarrMatrix<A, F> {
    fn row_normalization_stats(
        &self,
        spec: crate::RowNormalization,
    ) -> Result<crate::RowNormalizationStats<F>, Self::Error> {
        crate::normalization::row::traversal_stats(self, spec)
    }
}

impl<A: ZarrArray<F>, F: Scalar> crate::RowNormalizationKernel<F> for ZarrMatrix<A, F> {
    fn row_normalized_matvec_into<X: VectorView<F> + ?Sized, Y: VectorViewMut<F> + ?Sized>(
        &self,
        x: &X,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut Y,
    ) -> Result<(), Self::Error> {
        crate::normalization::row::traversal_product(self, false, x, centers, scales, out)
    }

    fn row_normalized_transpose_into<X: VectorView<F> + ?Sized, Y: VectorViewMut<F> + ?Sized>(
        &self,
        x: &X,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut Y,
    ) -> Result<(), Self::Error> {
        crate::normalization::row::traversal_product(self, true, x, centers, scales, out)
    }
}

impl<A: ZarrArray<F>, F: Scalar> crate::normalization::pipeline::Source<F> for ZarrMatrix<A, F> {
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
        if rows == (0..self.nrows()) && columns == (0..self.ncols()) {
            return self.for_each_value(visit);
        }
        self.for_each_row_in(rows, columns, |i, first, values| {
            for (offset, &value) in values.iter().enumerate() {
                visit(i, first + offset, value);
            }
        })
    }
}

impl<A: ZarrArray<F>, F: Scalar> ZarrMatrix<A, F> {
    /// Wrap an opened array after checking its rank, shape, and scalar type.
    ///
    /// This reads no chunks. Missing chunks retain the array's configured fill
    /// value, which need not be zero.
    ///
    /// # Errors
    /// Returns an error for a rank other than two, dimensions that do not fit
    /// `usize`, or an element type different from `F`. Data is not converted.
    pub fn try_new(array: A) -> Result<Self, ZarrMatrixError> {
        if array.shape().len() != 2 {
            return Err(ZarrMatrixError::InvalidRank(array.shape().len()));
        }
        array.validate_scalar()?;
        let shape = [
            usize::try_from(array.shape()[0]).map_err(|_| ZarrMatrixError::SizeOverflow)?,
            usize::try_from(array.shape()[1]).map_err(|_| ZarrMatrixError::SizeOverflow)?,
        ];
        Ok(Self {
            array,
            shape,
            scalar: PhantomData,
        })
    }

    fn for_each_value(
        &self,
        mut visit: impl FnMut(usize, usize, F),
    ) -> Result<(), ZarrMatrixError> {
        if self.nrows() == 0 || self.ncols() == 0 {
            return Ok(());
        }
        let grid = self.array.chunk_grid_shape();
        #[cfg(all(feature = "parallel", not(target_family = "wasm")))]
        {
            let selection = scan::Selection {
                rows: 0..self.nrows(),
                columns: 0..self.ncols(),
                chunks: [0..grid[0], 0..grid[1]],
            };
            if let Some(result) = scan::overlap(&self.array, &selection, |chunk| {
                chunk.visit_values(self.nrows(), self.ncols(), &mut visit);
            }) {
                return result;
            }
        }
        let options = A::serial_options();
        for i in 0..grid[0] {
            for j in 0..grid[1] {
                scan::decode(&self.array, [i, j], &options)?.visit_values(
                    self.nrows(),
                    self.ncols(),
                    &mut visit,
                );
            }
        }
        Ok(())
    }

    fn for_each_row_in(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
        visit: impl FnMut(usize, usize, &[F]),
    ) -> Result<(), ZarrMatrixError> {
        if rows.is_empty() || columns.is_empty() {
            return Ok(());
        }
        let chunks = self.array.chunk_ranges(&rows, &columns)?;
        self.scan_rows(
            scan::Selection {
                rows,
                columns,
                chunks,
            },
            visit,
        )
    }

    fn for_each_row(&self, visit: impl FnMut(usize, usize, &[F])) -> Result<(), ZarrMatrixError> {
        if self.nrows() == 0 || self.ncols() == 0 {
            return Ok(());
        }
        let grid = self.array.chunk_grid_shape();
        self.scan_rows(
            scan::Selection {
                rows: 0..self.nrows(),
                columns: 0..self.ncols(),
                chunks: [0..grid[0], 0..grid[1]],
            },
            visit,
        )
    }

    fn scan_rows(
        &self,
        selection: scan::Selection,
        mut visit: impl FnMut(usize, usize, &[F]),
    ) -> Result<(), ZarrMatrixError> {
        let mut consume = |chunk: scan::Decoded<F>| chunk.visit_rows(&selection, &mut visit);
        #[cfg(all(feature = "parallel", not(target_family = "wasm")))]
        if let Some(result) = scan::overlap(&self.array, &selection, &mut consume) {
            return result;
        }
        scan::read_chunks(&self.array, &selection, |chunk| {
            consume(chunk);
            true
        })
    }
}

impl<A, F> ZarrMatrix<A, F> {
    /// Borrow the original array without changing its metadata.
    pub fn as_inner(&self) -> &A {
        &self.array
    }

    /// Recover the original array without copying its data.
    pub fn into_inner(self) -> A {
        self.array
    }
}

impl<A, F> MatrixShape for ZarrMatrix<A, F> {
    fn nrows(&self) -> usize {
        self.shape[0]
    }
    fn ncols(&self) -> usize {
        self.shape[1]
    }
}

impl<A, F> MatrixErrorType for ZarrMatrix<A, F> {
    type Error = ZarrMatrixError;
}

macro_rules! batched_products {
    ($trait:ident, $product:ident, $transpose:expr) => {
        impl<A: ZarrArray<F>, F: Scalar> crate::$trait<F> for ZarrMatrix<A, F> {
            fn $product<R, O>(&self, rhs: &R, out: &mut O) -> Result<(), Self::Error>
            where
                R: crate::MatrixRead<F> + ?Sized,
                O: crate::MatrixRead<F> + crate::MatrixWrite<F> + ?Sized,
            {
                crate::matmat::validate(self, rhs, out, $transpose);
                crate::matmat::zero(out);
                if rhs.ncols() == 0 || out.nrows() == 0 {
                    return Ok(());
                }
                self.for_each_row(|row, first, values| {
                    batch_row(row, first, values, $transpose, rhs, out);
                })
            }
        }
    };
}
batched_products!(MatMatInto, matmat_into, false);
batched_products!(MatTransposeMatInto, mat_transpose_mat_into, true);

fn batch_row<F: Scalar>(
    row: usize,
    first: usize,
    values: &[F],
    transpose: bool,
    rhs: &(impl crate::MatrixRead<F> + ?Sized),
    out: &mut (impl crate::MatrixRead<F> + crate::MatrixWrite<F> + ?Sized),
) {
    // Keep a response panel in a fixed-size buffer. Each output entry still
    // accumulates its terms in storage order, including across chunk boundaries.
    const RESPONSES: usize = 16;
    let responses = rhs.ncols();
    for start in (0..responses).step_by(RESPONSES) {
        let width = (responses - start).min(RESPONSES);
        let mut panel = [F::zero(); RESPONSES];
        let panel = &mut panel[..width];
        if transpose {
            for (k, value) in panel.iter_mut().enumerate() {
                *value = rhs.get(row, start + k);
            }
            for (offset, &value) in values.iter().enumerate() {
                let column = first + offset;
                for (k, &coefficient) in panel.iter().enumerate() {
                    out.set(
                        column,
                        start + k,
                        out.get(column, start + k) + value * coefficient,
                    );
                }
            }
        } else {
            for (k, sum) in panel.iter_mut().enumerate() {
                *sum = out.get(row, start + k);
            }
            for (offset, &value) in values.iter().enumerate() {
                for (k, sum) in panel.iter_mut().enumerate() {
                    *sum = *sum + value * rhs.get(first + offset, start + k);
                }
            }
            for (k, &sum) in panel.iter().enumerate() {
                out.set(row, start + k, sum);
            }
        }
    }
}

impl<A, F> crate::ReadBlock<F> for ZarrMatrix<A, F>
where
    A: ZarrArray<F>,
    F: Scalar,
{
    fn native_column_stats(&self) -> Option<&dyn crate::ColumnStats<F, Error = Self::Error>> {
        Some(self)
    }

    fn read_block<'buf>(
        &self,
        rows: std::ops::Range<usize>,
        columns: std::ops::Range<usize>,
        buffer: &'buf mut [F],
    ) -> Result<crate::DenseBlock<'buf, F>, Self::Error> {
        let len = crate::traits::validate_rectangle(self, &rows, &columns, buffer.len());
        let output = &mut buffer[..len];
        if len == 0 {
            return Ok(crate::DenseBlock::new(output, rows.len(), columns.len()));
        }
        self.for_each_row_in(rows.clone(), columns.clone(), |row, col, values| {
            let destination = (row - rows.start) * columns.len() + col - columns.start;
            output[destination..destination + values.len()].copy_from_slice(values);
        })?;
        Ok(crate::DenseBlock::new(output, rows.len(), columns.len()))
    }
}

impl<A, F, X, Y> MatVecInto<X, Y> for ZarrMatrix<A, F>
where
    A: ZarrArray<F>,
    F: Scalar,
    X: VectorView<F>,
    Y: VectorViewMut<F>,
{
    fn matvec_into(&self, x: &X, out: &mut Y) -> Result<(), Self::Error> {
        self.matvec_scaled_into(F::one(), x, F::zero(), out)
    }
}

impl<A, F, X, Y> MatVecScaledInto<X, Y, F> for ZarrMatrix<A, F>
where
    A: ZarrArray<F>,
    F: Scalar,
    X: VectorView<F>,
    Y: VectorViewMut<F>,
{
    fn matvec_scaled_into(&self, alpha: F, x: &X, beta: F, out: &mut Y) -> Result<(), Self::Error> {
        assert_eq!(
            x.len(),
            self.ncols(),
            "matvec_scaled_into: dimension mismatch"
        );
        assert_eq!(
            out.len(),
            self.nrows(),
            "matvec_scaled_into: output dimension mismatch"
        );
        crate::traits::scale_output(beta, out);
        if alpha == F::zero() {
            return Ok(());
        }
        self.for_each_value(|row, col, value| {
            out.set(row, out.get(row) + alpha * (value * x.get(col)));
        })
    }
}

impl<A, F, X, Y> MatTransposeVecInto<X, Y> for ZarrMatrix<A, F>
where
    A: ZarrArray<F>,
    F: Scalar,
    X: VectorView<F>,
    Y: VectorViewMut<F>,
{
    fn mat_transpose_vec_into(&self, x: &X, out: &mut Y) -> Result<(), Self::Error> {
        self.mat_transpose_vec_scaled_into(F::one(), x, F::zero(), out)
    }
}

impl<A, F, X, Y> MatTransposeVecScaledInto<X, Y, F> for ZarrMatrix<A, F>
where
    A: ZarrArray<F>,
    F: Scalar,
    X: VectorView<F>,
    Y: VectorViewMut<F>,
{
    fn mat_transpose_vec_scaled_into(
        &self,
        alpha: F,
        x: &X,
        beta: F,
        out: &mut Y,
    ) -> Result<(), Self::Error> {
        assert_eq!(
            x.len(),
            self.nrows(),
            "mat_transpose_vec_scaled_into: dimension mismatch"
        );
        assert_eq!(
            out.len(),
            self.ncols(),
            "mat_transpose_vec_scaled_into: output dimension mismatch"
        );
        crate::traits::scale_output(beta, out);
        if alpha == F::zero() {
            return Ok(());
        }
        self.for_each_value(|row, col, value| {
            out.set(col, out.get(col) + alpha * (value * x.get(row)));
        })
    }
}

impl<A: ZarrArray<F>, F: Scalar> MatVec<Vec<F>> for ZarrMatrix<A, F> {
    fn matvec(&self, x: &Vec<F>) -> Result<Vec<F>, Self::Error> {
        assert_eq!(x.len(), self.ncols(), "matvec: dimension mismatch");
        let mut out = vec![F::zero(); self.nrows()];
        self.matvec_into(x, &mut out)?;
        Ok(out)
    }
}

impl<A: ZarrArray<F>, F: Scalar> MatTransposeVec<Vec<F>> for ZarrMatrix<A, F> {
    fn mat_transpose_vec(&self, x: &Vec<F>) -> Result<Vec<F>, Self::Error> {
        assert_eq!(
            x.len(),
            self.nrows(),
            "mat_transpose_vec: dimension mismatch"
        );
        let mut out = vec![F::zero(); self.ncols()];
        self.mat_transpose_vec_into(x, &mut out)?;
        Ok(out)
    }
}

impl<A, F> crate::MaterializeDense<F> for ZarrMatrix<A, F>
where
    A: ZarrArray<F>,
    F: Scalar,
{
    fn materialize_normalized_into<O: crate::MatrixWrite<F> + ?Sized>(
        &self,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
    ) -> Result<(), Self::Error> {
        crate::materialize::validate_output(self, out, centers, scales);
        self.for_each_value(|row, col, value| {
            out.set(
                row,
                col,
                crate::materialize::normalized(value, col, centers, scales),
            );
        })
    }
}
