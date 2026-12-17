use super::{MatrixErrorType, MatrixShape, Scalar};

/// Native traversal of a raw matrix restricted to indexed rows.
///
/// This is an operational capability, not borrowed access. Implementations may
/// allocate bounded workspace or return a storage error. In-memory adapters
/// visit dense entries directly, filter CSC columns, or visit selected CSR rows.
pub trait IndexedRowSource<F: Scalar>: MatrixShape + MatrixErrorType {
    /// Whether traversal visits every selected cell, including zeros.
    ///
    /// Dense adapters set this to preserve directly centered products. Sparse
    /// sources should retain the default even when every cell happens to be stored.
    const IS_DENSE: bool = false;

    /// Visit selected logical entries as `(local row, column, value)`.
    ///
    /// `rows` must contain strictly increasing, unique indices below `nrows`.
    /// Row `i` in the result corresponds to source row `rows[i]`. Omitted cells
    /// are zero. Visit each stored cell once, summing duplicate raw entries in
    /// storage order before calling `visit`. Empty selections perform no reads.
    /// Traversal order across cells is unspecified.
    ///
    /// # Errors
    /// Returns the source error; the visitor may already have received entries.
    fn for_each_indexed_entry(
        &self,
        rows: &[usize],
        visit: impl FnMut(usize, usize, F),
    ) -> Result<(), Self::Error>;

    /// Borrow an in-memory row source for independent worker ranges.
    ///
    /// The view must retain source row coordinates and support reading selected
    /// rows without scanning unrelated rows. Fallible or column-oriented
    /// sources can use the default.
    #[doc(hidden)]
    #[cfg(feature = "parallel")]
    fn shared_indexed_source<'a>(
        &'a self,
    ) -> Option<impl IndexedRowSource<F, Error = std::convert::Infallible> + Sync + 'a>
    where
        F: Send + Sync + 'a,
    {
        None::<UnavailableIndexedSource<F>>
    }

    /// Borrow an in-memory column-oriented source for independent column scans.
    #[doc(hidden)]
    #[cfg(feature = "parallel")]
    fn shared_indexed_columns<'a>(&'a self) -> Option<impl super::RawColumns<F> + Sync + 'a>
    where
        F: Send + Sync + 'a,
    {
        None::<super::columns::UnavailableColumns<F>>
    }

    /// Estimate the number of entries visited when scanning a single row.
    #[doc(hidden)]
    #[cfg(feature = "parallel")]
    fn indexed_row_work(&self, _row: usize) -> usize {
        self.ncols()
    }

    /// Try an in-memory parallel product over the selected rows.
    /// Return false without writing when the serial traversal should run.
    #[doc(hidden)]
    #[cfg(feature = "parallel")]
    fn try_parallel_indexed_product<N: Scalar>(
        &self,
        _rows: &[usize],
        _transpose: bool,
        _x: &[F],
        _out: &mut [F],
        _centers: Option<&[N]>,
        _scales: Option<&[N]>,
    ) -> bool
    where
        F: Send + Sync,
    {
        false
    }
}

#[cfg(feature = "parallel")]
struct UnavailableIndexedSource<F>(std::marker::PhantomData<F>);

#[cfg(feature = "parallel")]
impl<F> MatrixShape for UnavailableIndexedSource<F> {
    fn nrows(&self) -> usize {
        0
    }

    fn ncols(&self) -> usize {
        0
    }
}

#[cfg(feature = "parallel")]
impl<F> MatrixErrorType for UnavailableIndexedSource<F> {
    type Error = std::convert::Infallible;
}

#[cfg(feature = "parallel")]
impl<F: Scalar> IndexedRowSource<F> for UnavailableIndexedSource<F> {
    fn for_each_indexed_entry(
        &self,
        _: &[usize],
        _: impl FnMut(usize, usize, F),
    ) -> Result<(), Self::Error> {
        unreachable!("no shared indexed source is available")
    }
}

impl<F: Scalar, M: IndexedRowSource<F> + ?Sized> IndexedRowSource<F> for &M {
    const IS_DENSE: bool = M::IS_DENSE;

    fn for_each_indexed_entry(
        &self,
        rows: &[usize],
        visit: impl FnMut(usize, usize, F),
    ) -> Result<(), Self::Error> {
        (**self).for_each_indexed_entry(rows, visit)
    }

    #[cfg(feature = "parallel")]
    fn shared_indexed_source<'a>(
        &'a self,
    ) -> Option<impl IndexedRowSource<F, Error = std::convert::Infallible> + Sync + 'a>
    where
        F: Send + Sync + 'a,
    {
        (**self).shared_indexed_source()
    }

    #[cfg(feature = "parallel")]
    fn shared_indexed_columns<'a>(&'a self) -> Option<impl crate::RawColumns<F> + Sync + 'a>
    where
        F: Send + Sync + 'a,
    {
        (**self).shared_indexed_columns()
    }

    #[cfg(feature = "parallel")]
    fn indexed_row_work(&self, row: usize) -> usize {
        (**self).indexed_row_work(row)
    }

    #[cfg(feature = "parallel")]
    fn try_parallel_indexed_product<N: Scalar>(
        &self,
        rows: &[usize],
        transpose: bool,
        x: &[F],
        out: &mut [F],
        centers: Option<&[N]>,
        scales: Option<&[N]>,
    ) -> bool
    where
        F: Send + Sync,
    {
        (**self).try_parallel_indexed_product(rows, transpose, x, out, centers, scales)
    }
}

impl<F: Scalar, M: IndexedRowSource<F> + ?Sized> IndexedRowSource<F> for &mut M {
    const IS_DENSE: bool = M::IS_DENSE;

    fn for_each_indexed_entry(
        &self,
        rows: &[usize],
        visit: impl FnMut(usize, usize, F),
    ) -> Result<(), Self::Error> {
        (**self).for_each_indexed_entry(rows, visit)
    }

    #[cfg(feature = "parallel")]
    fn shared_indexed_source<'a>(
        &'a self,
    ) -> Option<impl IndexedRowSource<F, Error = std::convert::Infallible> + Sync + 'a>
    where
        F: Send + Sync + 'a,
    {
        (**self).shared_indexed_source()
    }

    #[cfg(feature = "parallel")]
    fn shared_indexed_columns<'a>(&'a self) -> Option<impl crate::RawColumns<F> + Sync + 'a>
    where
        F: Send + Sync + 'a,
    {
        (**self).shared_indexed_columns()
    }

    #[cfg(feature = "parallel")]
    fn indexed_row_work(&self, row: usize) -> usize {
        (**self).indexed_row_work(row)
    }

    #[cfg(feature = "parallel")]
    fn try_parallel_indexed_product<N: Scalar>(
        &self,
        rows: &[usize],
        transpose: bool,
        x: &[F],
        out: &mut [F],
        centers: Option<&[N]>,
        scales: Option<&[N]>,
    ) -> bool
    where
        F: Send + Sync,
    {
        (**self).try_parallel_indexed_product(rows, transpose, x, out, centers, scales)
    }
}
