use super::{MatrixShape, Scalar, VectorView, VectorViewMut};

/// A borrowed raw column supplied by a matrix backend.
///
/// `for_each_stored` visits every stored entry, including explicitly stored
/// zeros. Dense implementations visit every row. Sparse implementations omit
/// structural zeros.
pub trait RawColumn<F: Scalar> {
    fn len(&self) -> usize;
    fn stored_len(&self) -> usize;
    fn for_each_stored(&self, f: impl FnMut(usize, F));

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow the complete raw column when its logical rows form a dense slice.
    ///
    /// A returned slice has length [`Self::len`] and contains each row exactly
    /// once, in logical row order. It must be borrowed in O(1) time without
    /// allocating, gathering, or decoding. A slice of sparse stored entries
    /// with missing rows or duplicate cells does not satisfy this contract.
    /// The default returns `None`.
    fn dense_values(&self) -> Option<&[F]> {
        None
    }

    /// Borrow a dense source and its logical-to-source row indices in O(1).
    ///
    /// When present, `values[indices[i]]` is the complete raw value at local
    /// row `i`. Indices can repeat or be unordered and must have length
    /// [`Self::len`]. This does not imply a contiguous logical column.
    fn indexed_values(&self) -> Option<(&[F], &[usize])> {
        None
    }

    /// Report that traversal visits every logical row exactly once.
    ///
    /// The default recognizes dense slices and indexed dense values. Strided
    /// views can override it. This must take constant time and must not read any entries.
    fn is_dense(&self) -> bool {
        self.dense_values().is_some() || self.indexed_values().is_some()
    }

    /// Sum raw entries in O(nnz) time, without materializing the column.
    ///
    /// Reduction order can depend on storage, as in native backend reductions.
    fn raw_sum(&self) -> F {
        if let Some(values) = self.dense_values() {
            return crate::reductions::sum(values);
        }
        let mut sum = F::zero();
        self.for_each_stored(|_, value| sum = sum + value);
        sum
    }

    /// Optionally sum `value - center` over the complete raw column.
    /// A specialization must subtract the center before accumulation, include
    /// implicit zeros, and take O(nnz) time with constant workspace.
    /// Reduction order may follow storage order. The default borrows a dense
    /// logical slice when available and otherwise returns `None`.
    fn centered_sum(&self, center: F) -> Option<F> {
        self.dense_values()
            .map(|values| crate::dense_kernels::centered_sum(values, center))
    }

    /// Optionally reduce `(value - center)^2` over the complete raw column.
    ///
    /// Subtract `center` before squaring each logical value. Include implicit
    /// zeros and combine duplicate cells before applying this nonlinear map.
    /// A specialization must take O(nnz) time and constant workspace without
    /// materializing the column. Reduction order may follow storage order.
    ///
    /// The default reduces [`Self::dense_values`] and otherwise returns `None`,
    /// leaving duplicate handling and implicit zeros to the caller's fallback.
    /// This hook does not change the logical-order contract of borrowed slices.
    fn centered_sum_squares(&self, center: F) -> Option<F> {
        self.dense_values()
            .map(|values| crate::dense_kernels::centered_sum_squares(values, center))
    }

    /// Add `raw_multiplier * raw_column + offset` to a dense destination.
    ///
    /// Sparse implementations take O(nnz) when `offset == 0`, and O(n + nnz)
    /// otherwise. Dense implementations take O(n).
    fn affine_add_to<V>(&self, raw_multiplier: F, offset: F, destination: &mut V)
    where
        V: VectorViewMut<F> + ?Sized,
    {
        assert_eq!(
            destination.len(),
            self.len(),
            "destination length must equal column length"
        );
        if offset != F::zero() {
            for row in 0..destination.len() {
                destination.set(row, destination.get(row) + offset);
            }
        }
        self.for_each_stored(|row, value| {
            destination.set(row, destination.get(row) + raw_multiplier * value);
        });
    }

    /// Apply an affine column update and report whether every output is finite.
    ///
    /// The update, as in [`Self::affine_add_to`], completes even when the result
    /// is `false`. The check includes rows with no stored entries. With a zero
    /// offset and contiguous operands, each entry is updated as
    /// `destination[i] + raw_multiplier * raw_column[i]` and checked in one pass.
    ///
    /// # Panics
    ///
    /// Panics before updating if the destination length differs from the column
    /// length.
    fn affine_add_to_checked<V>(&self, raw_multiplier: F, offset: F, destination: &mut V) -> bool
    where
        V: VectorViewMut<F> + ?Sized,
    {
        crate::dense_kernels::affine_add_to_checked::<_, _, _, false>(
            self,
            raw_multiplier,
            offset,
            destination,
        )
    }
}

/// Borrowed raw-column access for a backend matrix.
pub trait RawColumns<F: Scalar>: MatrixShape {
    type Column<'a>: RawColumn<F>
    where
        Self: 'a;

    fn raw_column(&self, j: usize) -> Self::Column<'_>;

    /// Borrow the same raw columns through a view that can be shared with workers.
    ///
    /// The default keeps custom matrices on the serial path. Implementations
    /// should borrow in constant time without gathering or copying.
    #[cfg(feature = "parallel")]
    #[doc(hidden)]
    fn shared_columns<'a>(&'a self) -> Option<impl RawColumns<F> + Sync + 'a>
    where
        F: Send + Sync + 'a,
    {
        None::<UnavailableColumns<F>>
    }
}

#[cfg(feature = "parallel")]
pub(super) struct UnavailableColumns<F>(std::marker::PhantomData<F>);

#[cfg(feature = "parallel")]
impl<F> MatrixShape for UnavailableColumns<F> {
    fn nrows(&self) -> usize {
        0
    }
    fn ncols(&self) -> usize {
        0
    }
}

#[cfg(feature = "parallel")]
impl<F: Scalar> RawColumns<F> for UnavailableColumns<F> {
    type Column<'a>
        = crate::SparseColumnRef<'a, F>
    where
        Self: 'a;

    fn raw_column(&self, _: usize) -> Self::Column<'_> {
        unreachable!("no shared column view is available")
    }
}

/// Operations on one logical, possibly normalized column.
///
/// Floating-point reduction order can depend on storage. Rounding and
/// intermediate overflow can differ from sequential accumulation.
/// Fitted metadata belongs to the concrete view or its normalization parameters:
/// row and composed normalization need not have one center or scale per column.
pub trait LogicalColumn<F: Scalar> {
    /// Retain the restriction when the view outlives the borrowing call.
    #[doc(hidden)]
    fn restrict_simd(self, _simd: crate::Simd) -> Self
    where
        Self: Sized,
    {
        self
    }

    fn len(&self) -> usize;
    /// Read a logical entry, combining raw duplicates before normalization.
    ///
    /// Panics if `row >= self.len()`.
    fn get(&self, row: usize) -> F;
    fn sum(&self) -> F;
    fn norm_squared(&self) -> F;
    fn dot<V: VectorView<F> + ?Sized>(&self, vector: &V) -> F;
    /// Accept a cached vector sum, which implementations may ignore to apply
    /// row-dependent or composed normalization directly.
    fn dot_with_sum<V: VectorView<F> + ?Sized>(&self, vector: &V, vector_sum: F) -> F;
    fn weighted_dot<V, W>(&self, vector: &V, weights: &W) -> F
    where
        V: VectorView<F> + ?Sized,
        W: VectorView<F> + ?Sized;
    /// Accept a cached weighted vector sum, which implementations may ignore
    /// to apply row-dependent or composed normalization directly.
    fn weighted_dot_with_sum<V, W>(&self, vector: &V, weights: &W, weighted_vector_sum: F) -> F
    where
        V: VectorView<F> + ?Sized,
        W: VectorView<F> + ?Sized;
    /// Sum weighted squares of logical entries, including implicit zeros.
    fn weighted_norm_squared<W: VectorView<F> + ?Sized>(&self, weights: &W) -> F;
    /// Accept a cached total, which implementations may ignore for stability.
    ///
    /// [`LazyColumn`](crate::LazyColumn) uses the same O(n + nnz) calculation
    /// as its uncached method to preserve small implicit-zero contributions.
    fn weighted_norm_squared_with_sum<W: VectorView<F> + ?Sized>(
        &self,
        weights: &W,
        weight_sum: F,
    ) -> F;
    fn scaled_add_to<V: VectorViewMut<F> + ?Sized>(&self, alpha: F, destination: &mut V);

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Borrowed logical-column access for a matrix or matrix-like operator.
pub trait Columns<F: Scalar>: MatrixShape {
    type Column<'a>: LogicalColumn<F>
    where
        Self: 'a;

    fn column(&self, j: usize) -> Self::Column<'_>;
}

/// Borrowed access to columns stored contiguously in sparse form.
///
/// Implement this capability only when a backend can return the stored row
/// indices and values for one column as slices without gathering or copying.
/// Structurally absent entries are implicit zeros.
pub trait SparseColumns<F: Scalar>: MatrixShape {
    /// Return the stored `(row index, raw value)` slices for column `j`.
    ///
    /// The two slices have equal length and corresponding entries. Explicitly
    /// stored zeros remain present.
    ///
    /// # Panics
    ///
    /// Panics if `j >= self.ncols()`.
    fn sparse_column(&self, j: usize) -> (&[usize], &[F]);
}

macro_rules! forward {
    ($wrapper:ty, $this:ident, $inner:expr, $serial:expr) => {
        impl<M, F> RawColumns<F> for $wrapper
        where
            M: RawColumns<F> + ?Sized,
            F: Scalar,
        {
            type Column<'a>
                = M::Column<'a>
            where
                Self: 'a;

            fn raw_column(&$this, j: usize) -> Self::Column<'_> {
                $inner.raw_column(j)
            }

            #[cfg(feature = "parallel")]
            fn shared_columns<'a>(&'a $this) -> Option<impl RawColumns<F> + Sync + 'a>
            where
                F: Send + Sync + 'a,
            {
                if $serial { None } else { $inner.shared_columns() }
            }
        }

        impl<M, F> SparseColumns<F> for $wrapper
        where
            M: SparseColumns<F> + ?Sized,
            F: Scalar,
        {
            fn sparse_column(&$this, j: usize) -> (&[usize], &[F]) {
                $inner.sparse_column(j)
            }
        }

        impl<M, F> Columns<F> for $wrapper
        where
            M: Columns<F> + ?Sized,
            F: Scalar,
        {
            type Column<'a>
                = M::Column<'a>
            where
                Self: 'a;

            fn column(&$this, j: usize) -> Self::Column<'_> {
                $inner.column(j).restrict_simd($this.execution_policy().simd())
            }
        }
    };
}
forward!(&M, self, **self, false);
forward!(&mut M, self, **self, false);
forward!(
    crate::WithExecution<M>,
    self,
    self.inner,
    self.execution().is_serial()
);
