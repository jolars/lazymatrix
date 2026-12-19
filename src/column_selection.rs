//! Borrowed indexed selections of logical columns.

mod weighted;

use crate::{
    ColumnNormalizationParams, Columns, LazyColumn, LazyMatrix, MatTransposeVec,
    MatTransposeVecInto, MatTransposeVecScaledInto, MatVec, MatVecInto, MatVecScaledInto,
    MatrixErrorType, MatrixShape, NormalizedColumn, RawColumn, RawColumns, Scalar, VectorOwned,
    VectorView, VectorViewMut, traits::scale_output,
};

/// A borrowed selection of columns from a logical operator.
///
/// The indices are in source coordinates. Their order defines local column
/// order, and repetitions are separate logical columns. Every row is retained.
/// The empty selection is valid. Construction validates indices in O(k) time
/// for k selected columns and borrows both the operator and the index slice.
///
/// Column borrowing delegates to the parent. Products are available for
/// column-normalized [`LazyMatrix`] designs with [`RawColumns`]. They apply
/// the saved parameters in source coordinates. Forward input and transpose
/// output use the k local columns, including repeated positions.
/// The same selections implement [`WeightedGramInto`](crate::WeightedGramInto)
/// and [`WeightedColumnSumsInto`](crate::WeightedColumnSumsInto).
///
/// Dense products visit O(nrows * k) entries. Typical finite CSC products take
/// O(nrows + k + selected stored entries), counting repetitions. Forward
/// products accumulate sparse background terms once for all output rows, and
/// transpose products share a sum of the input. This arithmetic can round
/// differently from dense accumulation.
///
/// With `parallel`, large transpose products can split selected columns across
/// workers when the input and output are contiguous.
/// Serial products into reusable outputs allocate nothing for dense or
/// canonical CSC columns with finite arithmetic. Direct evaluation handles
/// nonfinite terms and noncanonical CSC columns. It visits implicit rows and
/// may use one O(nrows) working column to coalesce raw duplicates. In the
/// worst case it takes O(nrows * k + selected stored entries) time. Fused
/// forward products with nonzero `beta` use O(nrows) product scratch. Exact
/// zero `alpha` skips source reads. Exact zero `beta` overwrites the output.
///
/// ```
/// # #[cfg(feature = "ndarray_v0_17")]
/// # {
/// use lazymatrix::LazyMatrix;
/// use ndarray::array;
///
/// let parent = LazyMatrix::from_column_parts(
///     array![[2., 4., 3.], [1., 2., 8.]],
///     Some(vec![1., 0., 3.]),
///     Some(vec![1., 1., -2.]),
/// );
/// let view = parent.select_columns(&[2, 0]);
/// let mut out = [0.; 2];
/// view.matvec_into(&[2., 3.], &mut out).unwrap();
/// assert_eq!(out, [3., -5.]);
/// # }
/// ```
#[derive(Debug)]
pub struct ColumnSelection<'a, O: ?Sized> {
    inner: &'a O,
    columns: &'a [usize],
}

impl<O: ?Sized> Copy for ColumnSelection<'_, O> {}

impl<O: ?Sized> Clone for ColumnSelection<'_, O> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, O: MatrixShape + ?Sized> ColumnSelection<'a, O> {
    /// Borrow the given columns in the supplied order.
    ///
    /// # Panics
    ///
    /// Panics if any column index is outside the parent's column dimension.
    pub fn new(inner: &'a O, columns: &'a [usize]) -> Self {
        let ncols = inner.ncols();
        assert!(
            columns.iter().all(|&j| j < ncols),
            "selected column index out of bounds"
        );
        Self { inner, columns }
    }
}

impl<'a, O: ?Sized> ColumnSelection<'a, O> {
    /// Borrow the parent operator, including its fitted parameters.
    pub fn as_inner(&self) -> &'a O {
        self.inner
    }

    /// Map local column positions to columns of the parent.
    pub fn column_indices(&self) -> &'a [usize] {
        self.columns
    }

    /// Borrow the parent's logical column at local position `j`.
    ///
    /// # Panics
    ///
    /// Panics if `j` is outside the selection.
    pub fn column<F: Scalar>(&self, j: usize) -> O::Column<'_>
    where
        O: Columns<F>,
    {
        self.inner.column(self.columns[j])
    }
}

impl<O: MatrixShape + ?Sized> MatrixShape for ColumnSelection<'_, O> {
    fn execution_policy(&self) -> crate::Execution {
        self.inner.execution_policy()
    }
    fn nrows(&self) -> usize {
        self.inner.nrows()
    }
    fn ncols(&self) -> usize {
        self.columns.len()
    }
}

impl<O: MatrixErrorType + ?Sized> MatrixErrorType for ColumnSelection<'_, O> {
    type Error = O::Error;
}

impl<O: Columns<F> + ?Sized, F: Scalar> Columns<F> for ColumnSelection<'_, O> {
    type Column<'a>
        = O::Column<'a>
    where
        Self: 'a;

    fn column(&self, j: usize) -> Self::Column<'_> {
        ColumnSelection::column(self, j)
    }
}

impl<M: MatrixShape, F: Scalar, S: AsRef<[F]>> LazyMatrix<M, ColumnNormalizationParams<F, S>> {
    /// Borrow a logical column selection using this matrix's fitted parameters.
    ///
    /// See [`ColumnSelection`] for ordering, product capabilities, and costs.
    ///
    /// # Panics
    ///
    /// Panics if any column index is out of bounds.
    pub fn select_columns<'a>(&'a self, columns: &'a [usize]) -> ColumnSelection<'a, Self> {
        ColumnSelection::new(self, columns)
    }
}

type FittedSelection<'a, M, F, S> =
    ColumnSelection<'a, LazyMatrix<M, ColumnNormalizationParams<F, S>>>;

impl<M: RawColumns<F>, F: Scalar, S: AsRef<[F]>> FittedSelection<'_, M, F, S> {
    fn direct_column(
        &self,
        source: usize,
    ) -> NormalizedColumn<'_, M::Column<'_>, ColumnNormalizationParams<F, S>> {
        NormalizedColumn::new(
            self.inner.data().raw_column(source),
            self.inner.normalization(),
            source,
        )
    }

    fn forward<X: VectorView<F> + ?Sized, Y: VectorViewMut<F> + ?Sized>(&self, x: &X, out: &mut Y) {
        scale_output(F::zero(), out);
        if self.try_forward(x, out) {
            return;
        }
        scale_output(F::zero(), out);
        for (local, &source) in self.columns.iter().enumerate() {
            self.direct_column(source).scaled_add_to(x.get(local), out);
        }
    }

    fn try_forward<X: VectorView<F> + ?Sized, Y: VectorViewMut<F> + ?Sized>(
        &self,
        x: &X,
        out: &mut Y,
    ) -> bool {
        let mut offset = F::zero();
        let mut centered = false;
        for (local, &source) in self.columns.iter().enumerate() {
            let column = self.inner.column(source);
            let coefficient = x.get(local);
            let term = |value| coefficient * ((value - column.center()) / column.scale());
            if column.raw().is_dense() {
                column.raw().for_each_stored(|i, value| {
                    out.set(i, out.get(i) + term(value));
                });
            } else {
                let background = term(F::zero());
                if !background.is_finite()
                    || !visit_ordered(column.raw(), |i, value| {
                        out.set(i, out.get(i) + (term(value) - background));
                    })
                {
                    return false;
                }
                offset = offset + background;
                centered |= background != F::zero();
            }
        }
        if !centered {
            return true;
        }
        let mut finite = true;
        for i in 0..out.len() {
            let value = out.get(i) + offset;
            finite &= value.is_finite();
            out.set(i, value);
        }
        finite
    }

    fn transpose_serial<X: VectorView<F> + ?Sized, Y: VectorViewMut<F> + ?Sized>(
        &self,
        alpha: F,
        x: &X,
        beta: F,
        out: &mut Y,
    ) {
        let mut input_sum = None;
        for (local, &source) in self.columns.iter().enumerate() {
            let dot = transpose_dot(
                self.inner.column(source),
                x,
                || *input_sum.get_or_insert_with(|| self.sparse_input_sum(x)),
                || self.direct_column(source).dot(x),
            );
            write_product(out, local, dot, alpha, beta);
        }
    }

    fn sparse_input_sum<X: VectorView<F> + ?Sized>(&self, x: &X) -> Option<F> {
        let mut smallest = F::infinity();
        let mut largest = F::one();
        let centers = self.inner.normalization().centers();
        let scales = self.inner.normalization().scales();
        for &j in self.columns {
            let center = centers.map_or_else(F::zero, |c| c[j]);
            let scale = scales.map_or_else(F::one, |s| s[j]);
            let background = (center / scale).abs();
            if background.is_finite() && background != F::zero() {
                smallest = smallest.min(background);
                largest = largest.max(background);
            }
        }
        // Bound each implicit-row product away from underflow and bound the
        // entire background sum away from overflow, including cancellations.
        let lower = F::min_positive_value() / smallest;
        let upper = F::max_value()
            / F::from_u8(4).unwrap()
            / largest
            / F::from_usize(x.len()).unwrap_or_else(F::infinity);
        let safe = |value: F| {
            let magnitude = value.abs();
            (magnitude <= upper) & ((magnitude >= lower) | (magnitude == F::zero()))
        };
        let all_safe = if let Some(values) = x.contiguous_values() {
            values.iter().fold(true, |valid, &v| valid & safe(v))
        } else {
            (0..x.len()).all(|i| safe(x.get(i)))
        };
        all_safe.then(|| x.sum())
    }
}

fn transpose_dot<F, C, X>(
    column: LazyColumn<C, F>,
    x: &X,
    input_sum: impl FnOnce() -> Option<F>,
    direct_dot: impl FnOnce() -> F,
) -> F
where
    F: Scalar,
    C: RawColumn<F>,
    X: VectorView<F> + ?Sized,
{
    let normalize = |value| (value - column.center()) / column.scale();
    if let (Some(values), Some(input)) = (column.raw().dense_values(), x.contiguous_values()) {
        crate::reductions::sum_map2(values, input, |value, input| normalize(value) * input)
    } else if column.raw().is_dense() {
        let mut dot = F::zero();
        column.raw().for_each_stored(|i, value| {
            dot = dot + normalize(value) * x.get(i);
        });
        dot
    } else {
        let background = normalize(F::zero());
        input_sum()
            .filter(|_| background.is_finite())
            .and_then(|sum| {
                let mut dot = F::zero();
                let ordered = visit_ordered(column.raw(), |i, value| {
                    let input = x.get(i);
                    dot = dot + (normalize(value) * input - background * input);
                });
                let result = dot + background * sum;
                (ordered && result.is_finite()).then_some(result)
            })
            .unwrap_or_else(direct_dot)
    }
}

fn visit_ordered<F: Scalar>(column: &impl RawColumn<F>, mut visit: impl FnMut(usize, F)) -> bool {
    let mut next = 0;
    let mut ordered = true;
    column.for_each_stored(|i, value| {
        ordered &= i >= next;
        if ordered {
            visit(i, value);
            next = i + 1;
        }
    });
    ordered
}

fn write_product<F: Scalar, Y: VectorViewMut<F> + ?Sized>(
    out: &mut Y,
    i: usize,
    product: F,
    alpha: F,
    beta: F,
) {
    let value = alpha * product;
    out.set(
        i,
        if beta == F::zero() {
            value
        } else {
            value + beta * out.get(i)
        },
    );
}

impl<M: RawColumns<F> + MatrixErrorType, F: Scalar, S: AsRef<[F]>> FittedSelection<'_, M, F, S> {
    /// Multiply by a vector indexed in local columns, overwriting every row.
    ///
    /// # Panics
    ///
    /// Panics unless the input has length `ncols` and the output has length `nrows`.
    pub fn matvec_into<X: VectorView<F> + ?Sized, Y: VectorViewMut<F> + ?Sized>(
        &self,
        x: &X,
        out: &mut Y,
    ) -> Result<(), M::Error> {
        self.forward_scaled(F::one(), x, F::zero(), out);
        Ok(())
    }

    fn forward_scaled<X: VectorView<F> + ?Sized, Y: VectorViewMut<F> + ?Sized>(
        &self,
        alpha: F,
        x: &X,
        beta: F,
        out: &mut Y,
    ) {
        let _simd = self.execution_policy().simd().enter();
        assert_eq!(
            x.len(),
            self.ncols(),
            "selected product input dimension mismatch"
        );
        assert_eq!(
            out.len(),
            self.nrows(),
            "selected product output dimension mismatch"
        );
        if alpha == F::zero() {
            scale_output(beta, out);
        } else if x.is_empty() {
            for i in 0..out.len() {
                write_product(out, i, F::zero(), alpha, beta);
            }
        } else if !out.is_empty() {
            if beta == F::zero() {
                self.forward(x, out);
                scale_output(alpha, out);
            } else {
                let mut product = vec![F::zero(); self.nrows()];
                self.forward(x, &mut product);
                for (i, value) in product.into_iter().enumerate() {
                    write_product(out, i, value, alpha, beta);
                }
            }
        }
    }
}

impl<M, F, S> FittedSelection<'_, M, F, S>
where
    M: RawColumns<F> + MatrixErrorType,
    F: Scalar + crate::execution::ParallelData,
    S: AsRef<[F]>,
{
    /// Multiply the transpose by a vector indexed by rows, overwriting the local columns.
    ///
    /// # Panics
    ///
    /// Panics unless the input has length `nrows` and the output has length `ncols`.
    pub fn mat_transpose_vec_into<X: VectorView<F> + ?Sized, Y: VectorViewMut<F> + ?Sized>(
        &self,
        x: &X,
        out: &mut Y,
    ) -> Result<(), M::Error> {
        self.transpose_scaled(F::one(), x, F::zero(), out);
        Ok(())
    }

    fn transpose_scaled<X: VectorView<F> + ?Sized, Y: VectorViewMut<F> + ?Sized>(
        &self,
        alpha: F,
        x: &X,
        beta: F,
        out: &mut Y,
    ) {
        let _simd = self.execution_policy().simd().enter();
        assert_eq!(
            x.len(),
            self.nrows(),
            "selected transpose input dimension mismatch"
        );
        assert_eq!(
            out.len(),
            self.ncols(),
            "selected transpose output dimension mismatch"
        );
        if alpha == F::zero() {
            scale_output(beta, out);
        } else if x.is_empty() {
            for i in 0..out.len() {
                write_product(out, i, F::zero(), alpha, beta);
            }
        } else {
            #[cfg(feature = "parallel")]
            if self.try_parallel_transpose(alpha, x, beta, out) {
                return;
            }
            self.transpose_serial(alpha, x, beta, out);
        }
    }
    #[cfg(feature = "parallel")]
    fn try_parallel_transpose<X: VectorView<F> + ?Sized, Y: VectorViewMut<F> + ?Sized>(
        &self,
        alpha: F,
        x: &X,
        beta: F,
        out: &mut Y,
    ) -> bool {
        use crate::execution::{for_each_weighted_output, vector_work_is_large, vector_workers};

        let (rows, cols) = (self.nrows(), self.ncols());
        if !vector_work_is_large(rows.saturating_mul(cols), cols) {
            return false;
        }
        let (Some(data), Some(input), Some(output)) = (
            self.inner.data().shared_columns(),
            x.contiguous_values(),
            out.contiguous_values_mut(),
        ) else {
            return false;
        };
        let columns = self.columns;
        let params = self.inner.normalization().view();
        let sparse = columns.iter().any(|&j| !data.raw_column(j).is_dense());
        let column_cost = |j| {
            let column = data.raw_column(j);
            if column.is_dense() {
                rows
            } else {
                // CSC dots perform indexed loads and check stored row order.
                column.stored_len().saturating_mul(8).saturating_add(1)
            }
        };
        let work = if sparse {
            columns
                .iter()
                .map(|&j| column_cost(j))
                .fold(0, usize::saturating_add)
        } else {
            cols.saturating_mul(rows)
        };
        let Some(workers) = vector_workers(work, cols) else {
            return false;
        };
        let mut prefix = Vec::new();
        if sparse {
            prefix.reserve(cols + 1);
            prefix.push(0usize);
            for &j in columns {
                prefix.push(prefix.last().unwrap().saturating_add(column_cost(j)));
            }
        }
        let cost = |j: usize| {
            if sparse {
                prefix[j]
            } else {
                j.saturating_mul(rows)
            }
        };
        let input_sum = sparse.then(|| self.sparse_input_sum(x)).flatten();
        let simd = crate::Simd::current();
        for_each_weighted_output(output, 0, workers, &cost, &|j, out| {
            let source = columns[j];
            let column = LazyColumn::new(
                data.raw_column(source),
                params.centers().map_or_else(F::zero, |c| c[source]),
                params.scales().map_or_else(F::one, |s| s[source]),
                simd,
            );
            let product = transpose_dot(
                column,
                input,
                || input_sum,
                || NormalizedColumn::new(data.raw_column(source), &params, source).dot(input),
            );
            write_product(std::slice::from_mut(out), 0, product, alpha, beta);
        });
        true
    }
}

macro_rules! products {
    ($alloc:ident, $alloc_method:ident, $into:ident, $into_method:ident, $scaled:ident, $scaled_method:ident, $kernel:ident, $input:ident, $output:ident $(, $bound:path)?) => {
        impl<M, F, S, V> $alloc<V> for FittedSelection<'_, M, F, S>
        where
            M: RawColumns<F> + MatrixErrorType,
            F: Scalar $(+ $bound)?,
            S: AsRef<[F]>,
            V: VectorOwned<F, Owned = V> + VectorViewMut<F>,
        {
            fn $alloc_method(&self, x: &V) -> Result<V, Self::Error> {
                assert_eq!(
                    x.len(),
                    self.$input(),
                    "selected product input dimension mismatch"
                );
                let mut out = V::owned_from_fn(self.$output(), |_| F::zero());
                self.$into_method(x, &mut out)?;
                Ok(out)
            }
        }

        impl<M, F, S, X, Y> $into<X, Y> for FittedSelection<'_, M, F, S>
        where
            M: RawColumns<F> + MatrixErrorType,
            F: Scalar $(+ $bound)?,
            S: AsRef<[F]>,
            X: VectorView<F>,
            Y: VectorViewMut<F>,
        {
            fn $into_method(&self, x: &X, out: &mut Y) -> Result<(), Self::Error> {
                FittedSelection::$into_method(self, x, out)
            }
        }

        impl<M, F, S, X, Y> $scaled<X, Y, F> for FittedSelection<'_, M, F, S>
        where
            M: RawColumns<F> + MatrixErrorType,
            F: Scalar $(+ $bound)?,
            S: AsRef<[F]>,
            X: VectorView<F>,
            Y: VectorViewMut<F>,
        {
            fn $scaled_method(
                &self,
                alpha: F,
                x: &X,
                beta: F,
                out: &mut Y,
            ) -> Result<(), Self::Error> {
                self.$kernel(alpha, x, beta, out);
                Ok(())
            }
        }
    };
}

products!(
    MatVec,
    matvec,
    MatVecInto,
    matvec_into,
    MatVecScaledInto,
    matvec_scaled_into,
    forward_scaled,
    ncols,
    nrows
);
products!(
    MatTransposeVec,
    mat_transpose_vec,
    MatTransposeVecInto,
    mat_transpose_vec_into,
    MatTransposeVecScaledInto,
    mat_transpose_vec_scaled_into,
    transpose_scaled,
    nrows,
    ncols,
    crate::execution::ParallelData
);
