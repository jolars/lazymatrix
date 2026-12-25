use crate::traits::{LogicalColumn, RawColumn, Scalar, VectorView, VectorViewMut};

mod normalized;
pub use normalized::NormalizedColumn;

/// A borrowed raw sparse column.
///
/// The view exposes the underlying matrix's stored row indices and raw values
/// without copying. A normalized [`LazyColumn`] wrapping it has logical entries
///
/// ```text
/// stored row:   (value − center) / scale
/// implicit row: (0 − center) / scale
/// ```
///
/// Thus, a centered logical column is generally dense even though the two
/// borrowed slices contain only the underlying matrix's stored entries.
#[derive(Clone, Copy, Debug)]
pub struct SparseColumnRef<'a, F> {
    row_indices: &'a [usize],
    values: &'a [F],
    len: usize,
}

impl<'a, F> SparseColumnRef<'a, F> {
    pub(crate) fn new(row_indices: &'a [usize], values: &'a [F], len: usize) -> Self {
        Self {
            row_indices,
            values,
            len,
        }
    }

    /// Row indices of the raw stored entries.
    pub fn row_indices(&self) -> &'a [usize] {
        self.row_indices
    }

    /// Raw stored values corresponding to [`Self::row_indices`].
    pub fn values(&self) -> &'a [F] {
        self.values
    }
}

impl<F: Scalar> RawColumn<F> for SparseColumnRef<'_, F> {
    fn len(&self) -> usize {
        self.len
    }

    fn stored_len(&self) -> usize {
        self.values.len()
    }

    fn for_each_stored(&self, mut f: impl FnMut(usize, F)) {
        for (&row, &value) in self.row_indices.iter().zip(self.values) {
            f(row, value);
        }
    }
}

/// A borrowed lazily normalized column over an arbitrary raw backend view.
///
/// Floating-point reduction order can depend on storage. Rounding and
/// intermediate overflow can differ from sequential accumulation, as in native
/// backend reductions.
#[derive(Clone, Copy, Debug)]
pub struct LazyColumn<C, F> {
    raw: C,
    simd: crate::Simd,
    center: F,
    scale: F,
}

impl<C, F> LazyColumn<C, F> {
    pub(crate) fn new(raw: C, center: F, scale: F, simd: crate::Simd) -> Self {
        Self {
            raw,
            center,
            scale,
            simd,
        }
    }

    /// Borrow the backend's raw column view.
    pub fn raw(&self) -> &C {
        &self.raw
    }
}

pub type LazySparseColumn<'a, F> = LazyColumn<SparseColumnRef<'a, F>, F>;

impl<'a, F: Scalar> LazySparseColumn<'a, F> {
    /// Row indices of the raw stored entries.
    pub fn row_indices(&self) -> &'a [usize] {
        self.raw.row_indices()
    }

    /// Raw stored values corresponding to [`Self::row_indices`].
    pub fn values(&self) -> &'a [F] {
        self.raw.values()
    }

    /// Logical value at a structurally absent row, `-center / scale`.
    pub fn implicit_value(&self) -> F {
        -self.center / self.scale
    }

    /// Sum of the raw stored values.
    pub fn raw_sum(&self) -> F {
        self.raw.raw_sum()
    }

    /// Stored corrections to the implicit value as `(row, raw_value / scale)`.
    pub fn stored_corrections(&self) -> impl Iterator<Item = (usize, F)> + '_ {
        self.row_indices()
            .iter()
            .copied()
            .zip(self.values().iter().map(|&value| value / self.scale))
    }
}

impl<C: RawColumn<F>, F: Scalar> LazyColumn<C, F> {
    /// Logical length of the column, including structurally absent entries.
    pub fn len(&self) -> usize {
        self.raw.len()
    }

    /// Whether the logical column has no rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Read a logical entry, summing raw duplicates in storage order first.
    ///
    /// This takes O(1) time for a dense slice and O(nnz) otherwise, without
    /// allocating. Stored signed zeros are preserved before normalization.
    ///
    /// # Panics
    /// Panics if `row >= self.len()`.
    pub fn get(&self, row: usize) -> F {
        assert!(row < self.len(), "row index out of bounds");
        let raw = if let Some(values) = self.raw.dense_values() {
            values[row]
        } else {
            let mut raw = None;
            self.raw.for_each_stored(|i, value| {
                if i == row {
                    raw = Some(raw.map_or(value, |sum| sum + value));
                }
            });
            raw.unwrap_or_else(F::zero)
        };
        (raw - self.center) / self.scale
    }

    /// Effective column center.
    ///
    /// This is zero when centering is inactive.
    pub fn center(&self) -> F {
        self.center
    }

    /// Effective column scale.
    ///
    /// This is one when scaling is inactive.
    pub fn scale(&self) -> F {
        self.scale
    }

    fn centers_entries_directly(&self) -> bool {
        self.center != F::zero() && self.raw.is_dense()
    }

    fn normalize_value(&self, value: F) -> F {
        (value - self.center) / self.scale
    }

    /// Sum of the logical normalized entries.
    ///
    /// This takes O(nnz) time and does not materialize the column. Dense
    /// columns subtract the center before summing and scale the result.
    /// Reduction order can depend on the layout and CPU features.
    pub fn sum(&self) -> F {
        let _simd = self.simd.enter();
        if self.centers_entries_directly() {
            if let Some(sum) = self.raw.centered_sum(self.center) {
                return sum / self.scale;
            }
            let mut sum = F::zero();
            self.raw
                .for_each_stored(|_, value| sum = sum + (value - self.center));
            return sum / self.scale;
        }
        let len = F::from_usize(self.len()).unwrap();
        (self.raw.raw_sum() - len * self.center) / self.scale
    }

    /// Squared Euclidean norm of the logical normalized column.
    ///
    /// Structurally absent entries contribute `center² / scale²`. Sorted,
    /// unique entries take O(nnz) time and constant scratch space. Unsorted or
    /// duplicate indices use O(n + nnz) time and one O(n) working column to
    /// combine raw duplicates before squaring.
    pub fn norm_squared(&self) -> F {
        let _simd = self.simd.enter();
        if let Some(squared_deviations) = self.raw.centered_sum_squares(self.center) {
            return squared_deviations / (self.scale * self.scale);
        }
        let mut stored_squared_deviations = F::zero();
        let mut previous = None;
        let mut canonical = true;
        self.raw.for_each_stored(|row, value| {
            if previous.is_some_and(|last| row <= last) {
                canonical = false;
            }
            previous = Some(row);
            let deviation = value - self.center;
            stored_squared_deviations = stored_squared_deviations + deviation * deviation;
        });
        if !canonical {
            return self.weighted_norm_squared(&UnitWeights(self.len()));
        }
        let implicit_count = F::from_usize(self.len() - self.raw.stored_len()).unwrap();
        let centered_norm_squared =
            stored_squared_deviations + implicit_count * self.center * self.center;
        centered_norm_squared / (self.scale * self.scale)
    }

    fn dot_correction(&self, sum: impl FnOnce() -> F, nonfinite: impl Fn(usize) -> bool) -> F {
        if self.center != F::zero() {
            self.center * sum()
        } else if !self.raw.is_dense() && !sum().is_finite() && self.nonfinite_at_gap(nonfinite) {
            F::nan()
        } else {
            F::zero()
        }
    }

    // A nonfinite sum can come from finite inputs overflowing. Only an
    // actual nonfinite operand at an implicit zero contributes 0 * NaN/Inf.
    // Stored rows can be unordered or repeated, so count each one only once.
    #[cold]
    fn nonfinite_at_gap(&self, nonfinite: impl Fn(usize) -> bool) -> bool {
        let mut stored = std::collections::HashSet::new();
        self.raw.for_each_stored(|row, _| {
            if nonfinite(row) {
                stored.insert(row);
            }
        });
        (0..self.len()).any(|row| nonfinite(row) && !stored.contains(&row))
    }

    /// Dot product of the logical normalized column with a dense vector.
    ///
    /// Sparse columns need an O(n) vector sum in addition to the
    /// O(nnz) stored-entry product. Dense columns skip the vector sum
    /// and subtract the center before accumulating. They scale the result
    /// after summation. Use [`Self::dot_with_sum`] when the vector sum is
    /// already available.
    /// Reduction order and rounding can depend on layout and CPU features.
    ///
    /// # Panics
    ///
    /// Panics if `vector.len() != self.len()`.
    pub fn dot<V: VectorView<F> + ?Sized>(&self, vector: &V) -> F {
        self.dot_impl(vector, || self.simd.run(|| vector.sum()))
    }

    /// Dot product using a precomputed sum of the dense vector.
    ///
    /// `vector_sum` must equal `vector.iter().sum()`. Supplying the cached sum
    /// keeps this operation O(nnz) for finite sums. Dense columns ignore it.
    /// For an uncentered sparse column, a nonfinite sum triggers an O(n + nnz)
    /// check for nonfinite operands at implicit zeros.
    ///
    /// # Panics
    ///
    /// Panics if `vector.len() != self.len()`.
    pub fn dot_with_sum<V: VectorView<F> + ?Sized>(&self, vector: &V, vector_sum: F) -> F {
        self.dot_impl(vector, || vector_sum)
    }

    #[inline(always)]
    // Inline both dot helpers so short contiguous reductions can skip the
    // policy check and cached sums need no scoped guard.
    fn dot_impl<V: VectorView<F> + ?Sized>(&self, vector: &V, vector_sum: impl FnOnce() -> F) -> F {
        assert_eq!(
            vector.len(),
            self.len(),
            "vector length must equal column length"
        );
        if let (Some(column), Some(vector)) = (self.raw.dense_values(), vector.contiguous_values())
        {
            if self.center != F::zero() {
                return crate::dense_kernels::centered_dot_with_dispatch(
                    column,
                    vector,
                    self.center,
                    self.simd,
                ) / self.scale;
            }
            return crate::dense_kernels::dot_with_dispatch(column, vector, self.simd) / self.scale;
        }
        if let (Some((values, rows)), Some(vector)) =
            (self.raw.indexed_values(), vector.contiguous_values())
        {
            if self.center != F::zero() {
                return crate::reductions::sum_map2(rows, vector, |i, v| {
                    (values[i] - self.center) * v
                }) / self.scale;
            }
            return crate::dense_kernels::indexed_dot(rows, values, vector, self.simd) / self.scale;
        }
        if self.centers_entries_directly() {
            let mut dot = F::zero();
            self.raw.for_each_stored(|row, value| {
                dot = dot + (value - self.center) * vector.get(row);
            });
            return dot / self.scale;
        }
        let correction = self.dot_correction(vector_sum, |row| !vector.get(row).is_finite());
        let mut raw_dot = F::zero();
        self.raw
            .for_each_stored(|row, value| raw_dot = raw_dot + value * vector.get(row));
        (raw_dot - correction) / self.scale
    }

    /// Weighted dot product of the logical normalized column with a dense
    /// vector, `sum_i weights[i] * self[i] * vector[i]`.
    ///
    /// Sparse columns need an O(n) weighted vector sum in addition
    /// to the O(nnz) stored-entry product. Dense columns skip this sum
    /// and subtract the center before accumulating. They scale the result
    /// after summation. Use [`Self::weighted_dot_with_sum`] when
    /// `sum_i weights[i] * vector[i]` is already available.
    ///
    /// # Panics
    ///
    /// Panics unless `vector.len() == weights.len() == self.len()`.
    pub fn weighted_dot<V, W>(&self, vector: &V, weights: &W) -> F
    where
        V: VectorView<F> + ?Sized,
        W: VectorView<F> + ?Sized,
    {
        self.weighted_dot_impl(vector, weights, || {
            self.simd.run(
                || match (vector.contiguous_values(), weights.contiguous_values()) {
                    (Some(vector), Some(weights)) => {
                        crate::dense_kernels::ordered_dot(vector, weights)
                    }
                    _ => (0..self.len())
                        .map(|i| vector.get(i) * weights.get(i))
                        .sum(),
                },
            )
        })
    }

    /// Weighted dot product using a precomputed weighted vector sum.
    ///
    /// `weighted_vector_sum` must equal
    /// `sum_i weights[i] * vector[i]`. Supplying a finite sum keeps this
    /// operation O(nnz). Dense columns ignore it. For an uncentered sparse
    /// column, a nonfinite sum triggers an O(n + nnz) check for nonfinite
    /// operands at implicit zeros.
    ///
    /// # Panics
    ///
    /// Panics unless `vector.len() == weights.len() == self.len()`.
    pub fn weighted_dot_with_sum<V, W>(&self, vector: &V, weights: &W, weighted_vector_sum: F) -> F
    where
        V: VectorView<F> + ?Sized,
        W: VectorView<F> + ?Sized,
    {
        self.weighted_dot_impl(vector, weights, || weighted_vector_sum)
    }

    #[inline(always)]
    fn weighted_dot_impl<V, W>(
        &self,
        vector: &V,
        weights: &W,
        weighted_vector_sum: impl FnOnce() -> F,
    ) -> F
    where
        V: VectorView<F> + ?Sized,
        W: VectorView<F> + ?Sized,
    {
        assert_eq!(
            vector.len(),
            self.len(),
            "vector length must equal column length"
        );
        assert_eq!(
            weights.len(),
            self.len(),
            "weights length must equal column length"
        );
        if let (Some(column), Some(weights), Some(vector)) = (
            self.raw.dense_values(),
            weights.contiguous_values(),
            vector.contiguous_values(),
        ) {
            if self.center != F::zero() {
                return crate::dense_kernels::weighted_dot_with_dispatch::<F, true>(
                    column,
                    weights,
                    vector,
                    self.center,
                    self.simd,
                ) / self.scale;
            }
            return crate::dense_kernels::weighted_dot_with_dispatch::<F, false>(
                column,
                weights,
                vector,
                F::zero(),
                self.simd,
            ) / self.scale;
        }
        if self.centers_entries_directly() {
            let mut dot = F::zero();
            self.raw.for_each_stored(|row, value| {
                dot = dot + (value - self.center) * weights.get(row) * vector.get(row);
            });
            return dot / self.scale;
        }
        let correction = self.dot_correction(weighted_vector_sum, |row| {
            !vector.get(row).is_finite() || !weights.get(row).is_finite()
        });
        let mut raw_weighted_dot = F::zero();
        self.raw.for_each_stored(|row, value| {
            raw_weighted_dot = raw_weighted_dot + value * weights.get(row) * vector.get(row);
        });
        (raw_weighted_dot - correction) / self.scale
    }

    /// Weighted squared Euclidean norm of the logical normalized column,
    /// `sum_i weights[i] * self[i]^2`.
    ///
    /// Accumulates normalized entries directly, including implicit zeros,
    /// without subtracting stored weights from a rounded total. Signed weights
    /// and IEEE nonfinite arithmetic are preserved within each term. Reduction
    /// order can depend on storage, as with unweighted column reductions.
    ///
    /// Takes O(n + nnz) time. Columns with sorted, unique row indices use
    /// constant scratch space. Unsorted or duplicate indices require one O(n)
    /// working column to combine raw entries before normalization.
    ///
    /// # Panics
    ///
    /// Panics if `weights.len() != self.len()`.
    pub fn weighted_norm_squared<W: VectorView<F> + ?Sized>(&self, weights: &W) -> F {
        let _simd = self.simd.enter();
        assert_eq!(
            weights.len(),
            self.len(),
            "weights length must equal column length"
        );
        if let (Some(column), Some(weights)) =
            (self.raw.dense_values(), weights.contiguous_values())
        {
            return crate::dense_kernels::weighted_norm_squared(
                column,
                weights,
                self.center,
                self.scale,
            );
        }
        let background = (F::zero() - self.center) / self.scale;
        let weighted_square = |row, raw_value| {
            let value = (raw_value - self.center) / self.scale;
            weights.get(row) * value * value
        };
        let mut sum = F::zero();
        let mut next = 0;
        let mut canonical = true;
        self.raw.for_each_stored(|row, value| {
            if !canonical {
                return;
            }
            if row < next {
                canonical = false;
                return;
            }
            // Visit implicit rows directly: a rounded total may have already
            // lost their weights, even when stored deviations are exactly zero.
            for i in next..row {
                sum = sum + weights.get(i) * background * background;
            }
            sum = sum + weighted_square(row, value);
            next = row + 1;
        });
        if !canonical {
            // Duplicate raw entries must be combined before squaring, and
            // arbitrary row order cannot identify gaps in a streaming pass.
            let mut values = vec![F::zero(); self.len()];
            self.raw.for_each_stored(|row, value| {
                values[row] = values[row] + value;
            });
            return values
                .into_iter()
                .enumerate()
                .map(|(row, value)| weighted_square(row, value))
                .sum();
        }
        for i in next..self.len() {
            sum = sum + weights.get(i) * background * background;
        }
        sum
    }

    /// Weighted squared norm accepting a precomputed total for compatibility.
    ///
    /// The total is ignored: subtracting stored weights from it can lose the
    /// entire contribution of implicit zeros. This uses the same O(n + nnz)
    /// calculation and scratch space as [`Self::weighted_norm_squared`].
    ///
    /// # Panics
    ///
    /// Panics if `weights.len() != self.len()`.
    pub fn weighted_norm_squared_with_sum<W: VectorView<F> + ?Sized>(
        &self,
        weights: &W,
        _weight_sum: F,
    ) -> F {
        self.weighted_norm_squared(weights)
    }

    /// Return the raw multiplier and constant offset for an affine column update.
    ///
    /// The pair is `(alpha / scale, -alpha * center / scale)`. A sparse
    /// accumulator can add the offset once to its background and add the
    /// multiplier times each stored entry at that entry's row.
    ///
    /// This takes constant time without visiting stored entries. Applying the
    /// factors can round or overflow differently from multiplying the result
    /// of [`Self::get`] by `alpha`.
    pub fn affine_parts(&self, alpha: F) -> (F, F) {
        (alpha / self.scale, -alpha * self.center / self.scale)
    }

    /// Add `alpha` times this logical column to a dense destination.
    ///
    /// Dense columns subtract the center before applying the multiplier. Sparse
    /// columns use an affine update with a constant background.
    pub fn scaled_add_to<V: VectorViewMut<F> + ?Sized>(&self, alpha: F, destination: &mut V) {
        let _simd = self.simd.enter();
        if self.centers_entries_directly() {
            assert_eq!(
                destination.len(),
                self.len(),
                "vector length must equal column length"
            );
            let multiplier = alpha / self.scale;
            if multiplier.is_normal() {
                if let (Some(column), Some(output)) =
                    (self.raw.dense_values(), destination.contiguous_values_mut())
                {
                    crate::dense_kernels::add_centered(column, self.center, multiplier, output);
                    return;
                }
                self.add_dense(destination, |value| multiplier * (value - self.center));
            } else {
                // A zero, subnormal, or nonfinite multiplier can discard a
                // representable update when it is computed before centering.
                self.add_dense(destination, |value| alpha * self.normalize_value(value));
            }
            return;
        }
        let (raw_multiplier, offset) = self.affine_parts(alpha);
        self.raw.affine_add_to(raw_multiplier, offset, destination);
    }

    fn add_dense<V: VectorViewMut<F> + ?Sized>(
        &self,
        destination: &mut V,
        increment: impl Fn(F) -> F,
    ) {
        let mut add = |row, value| {
            destination.set(row, destination.get(row) + increment(value));
        };
        if let Some(column) = self.raw.dense_values() {
            for (row, &value) in column.iter().enumerate() {
                add(row, value);
            }
        } else {
            self.raw.for_each_stored(add);
        }
    }
}

impl<C: RawColumn<F>, F: Scalar> LogicalColumn<F> for LazyColumn<C, F> {
    fn restrict_simd(mut self, simd: crate::Simd) -> Self {
        if simd == crate::Simd::Portable {
            self.simd = simd;
        }
        self
    }

    fn len(&self) -> usize {
        self.len()
    }
    fn get(&self, row: usize) -> F {
        self.get(row)
    }
    fn sum(&self) -> F {
        self.sum()
    }
    fn norm_squared(&self) -> F {
        self.norm_squared()
    }
    fn dot<V: VectorView<F> + ?Sized>(&self, vector: &V) -> F {
        self.dot(vector)
    }
    fn dot_with_sum<V: VectorView<F> + ?Sized>(&self, vector: &V, vector_sum: F) -> F {
        self.dot_with_sum(vector, vector_sum)
    }
    fn weighted_dot<V, W>(&self, vector: &V, weights: &W) -> F
    where
        V: VectorView<F> + ?Sized,
        W: VectorView<F> + ?Sized,
    {
        self.weighted_dot(vector, weights)
    }
    fn weighted_dot_with_sum<V, W>(&self, vector: &V, weights: &W, sum: F) -> F
    where
        V: VectorView<F> + ?Sized,
        W: VectorView<F> + ?Sized,
    {
        self.weighted_dot_with_sum(vector, weights, sum)
    }
    fn weighted_norm_squared<W: VectorView<F> + ?Sized>(&self, weights: &W) -> F {
        self.weighted_norm_squared(weights)
    }
    fn weighted_norm_squared_with_sum<W: VectorView<F> + ?Sized>(&self, weights: &W, sum: F) -> F {
        self.weighted_norm_squared_with_sum(weights, sum)
    }
    fn scaled_add_to<V: VectorViewMut<F> + ?Sized>(&self, alpha: F, destination: &mut V) {
        self.scaled_add_to(alpha, destination);
    }
}

struct UnitWeights(usize);
impl<F: Scalar> VectorView<F> for UnitWeights {
    fn len(&self) -> usize {
        self.0
    }
    fn get(&self, index: usize) -> F {
        assert!(index < self.0, "weight index out of bounds");
        F::one()
    }
}
