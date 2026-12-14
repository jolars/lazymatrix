use crate::weight_sums::WeightSums;
use crate::{
    ColumnNormalizationParams, LazyMatrix, MatrixErrorType, RawColumn, RawColumns, Scalar,
    VectorView, VectorViewMut,
};

/// Reusable scratch for weighted column sums and squared norms.
///
/// The workspace grows as needed and retains its capacity between calls.
/// Each call uses the current weights and matrix dimensions.
pub struct WeightedColumnWorkspace<F> {
    ranges: WeightSums<F>,
    column: Vec<F>,
}

impl<F> WeightedColumnWorkspace<F> {
    /// Create an empty workspace without allocating.
    pub const fn new() -> Self {
        Self {
            ranges: WeightSums::empty(),
            column: Vec::new(),
        }
    }
}

impl<F> Default for WeightedColumnWorkspace<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M, F, S> LazyMatrix<M, ColumnNormalizationParams<F, S>>
where
    M: RawColumns<F> + MatrixErrorType,
    F: Scalar,
    S: AsRef<[F]>,
{
    /// Compute weighted sums and squared norms of all logical columns together.
    ///
    /// Overwrite `sums[j]` with `sum_i weights[i] * self[i,j]` and
    /// `squared_norms[j]` with `sum_i (weights[i] * self[i,j]) * self[i,j]`.
    /// Apply fitted centering and scaling before these products. Signed weights
    /// are allowed. A matrix with zero rows produces zero for both outputs.
    /// Reduction order can depend on storage.
    ///
    /// Dense traversal uses constant scratch. For canonical CSC (strictly
    /// increasing row indices), finite weights and zero backgrounds take
    /// O(nrows + ncols + nnz) work and no heap scratch. Centered columns can
    /// reuse additive range sums over implicit rows with O(nrows) scratch.
    /// Aligned ranges use constant-time lookups, with O(log(nrows + 1)) work
    /// for larger ranges. Mixed-sign weights and exceptional arithmetic in a
    /// gap use direct accumulation. Noncanonical columns coalesce raw
    /// duplicates in one reusable O(nrows) buffer.
    ///
    /// Use [`Self::weighted_column_sums_and_squared_norms_with_workspace`]
    /// to retain scratch across calls.
    ///
    /// # Panics
    ///
    /// Panics before writing unless weights have length `nrows` and both
    /// outputs have length `ncols`.
    pub fn weighted_column_sums_and_squared_norms_into<W, U, V>(
        &self,
        weights: &W,
        sums: &mut U,
        squared_norms: &mut V,
    ) -> Result<(), M::Error>
    where
        W: VectorView<F> + ?Sized,
        U: VectorViewMut<F> + ?Sized,
        V: VectorViewMut<F> + ?Sized,
    {
        self.weighted_column_sums_and_squared_norms_with_workspace(
            weights,
            sums,
            squared_norms,
            &mut WeightedColumnWorkspace::new(),
        )
    }

    /// Compute [weighted column sums and squared norms](Self::weighted_column_sums_and_squared_norms_into)
    /// with caller-owned scratch.
    ///
    /// A workspace can be reused with different matrices and weights.
    ///
    /// # Panics
    ///
    /// Panics before writing if a weight or output length is incompatible.
    pub fn weighted_column_sums_and_squared_norms_with_workspace<W, U, V>(
        &self,
        weights: &W,
        sums: &mut U,
        squared_norms: &mut V,
        workspace: &mut WeightedColumnWorkspace<F>,
    ) -> Result<(), M::Error>
    where
        W: VectorView<F> + ?Sized,
        U: VectorViewMut<F> + ?Sized,
        V: VectorViewMut<F> + ?Sized,
    {
        let (nrows, ncols) = (self.nrows(), self.ncols());
        assert_eq!(weights.len(), nrows, "weights length must equal row count");
        assert_eq!(sums.len(), ncols, "sums length must equal column count");
        assert_eq!(
            squared_norms.len(),
            ncols,
            "squared norms length must equal column count"
        );
        summarize_columns(self, 0..ncols, weights, workspace, |j, sum, squares| {
            sums.set(j, sum);
            squared_norms.set(j, squares);
        });
        Ok(())
    }
}

pub(crate) fn summarize_columns<M, F, S, W>(
    matrix: &LazyMatrix<M, ColumnNormalizationParams<F, S>>,
    columns: impl IntoIterator<Item = usize>,
    weights: &W,
    workspace: &mut WeightedColumnWorkspace<F>,
    mut write: impl FnMut(usize, F, F),
) where
    M: RawColumns<F>,
    F: Scalar,
    S: AsRef<[F]>,
    W: VectorView<F> + ?Sized,
{
    let centers = matrix.normalization().centers();
    let scales = matrix.normalization().scales();
    let mut sparse = SparseSummaries {
        finite_weights: None,
        gap_bounds: None,
        built_ranges: false,
        workspace,
    };
    for (local, j) in columns.into_iter().enumerate() {
        let totals = if weights.is_empty() {
            Totals::zero()
        } else {
            let column = matrix.data().raw_column(j);
            let center = centers.map_or_else(F::zero, |c| c[j]);
            let scale = scales.map_or_else(F::one, |s| s[j]);
            let normalize = |value| (value - center) / scale;
            if let (Some(values), Some(weights)) =
                (column.dense_values(), weights.contiguous_values())
            {
                let (sum, squares) = crate::reductions::sum_pair_map2(values, weights, |x, w| {
                    weighted_terms(normalize(x), w)
                });
                Totals { sum, squares }
            } else if column.is_dense() {
                let mut totals = Totals::zero();
                column.for_each_stored(|i, value| totals.add(normalize(value), weights.get(i)));
                totals
            } else {
                sparse.summarize(&column, weights, normalize)
            }
        };
        write(local, totals.sum, totals.squares);
    }
}

// Cache small aligned ranges with linear workspace. The tree serves gaps
// that span a larger alignment boundary.
const GAP_SUM_LEVELS: usize = 8;

struct SparseSummaries<'a, F> {
    finite_weights: Option<bool>,
    gap_bounds: Option<GapBounds<F>>,
    built_ranges: bool,
    workspace: &'a mut WeightedColumnWorkspace<F>,
}

impl<F: Scalar> SparseSummaries<'_, F> {
    fn summarize<C, W>(
        &mut self,
        column: &C,
        weights: &W,
        normalize: impl Fn(F) -> F + Copy,
    ) -> Totals<F>
    where
        C: RawColumn<F>,
        W: VectorView<F> + ?Sized,
    {
        let nrows = weights.len();
        let background = normalize(F::zero());
        let finite = *self
            .finite_weights
            .get_or_insert_with(|| (0..nrows).all(|i| weights.get(i).is_finite()));
        let direct = || {
            sparse_totals(column, weights, normalize, |start, end, totals| {
                for i in start..end {
                    totals.add(background, weights.get(i));
                }
            })
        };
        let totals = if finite && background == F::zero() {
            sparse_totals(column, weights, normalize, |_, _, _| {})
        } else if finite
            && background.is_finite()
            && self
                .gap_bounds
                .get_or_insert_with(|| GapBounds::new(weights))
                .allows(background)
        {
            if !self.built_ranges {
                self.workspace.ranges.rebuild(weights, GAP_SUM_LEVELS);
                self.built_ranges = true;
            }
            let totals = sparse_totals(column, weights, normalize, |start, end, totals| {
                if start < end {
                    totals.add(background, self.workspace.ranges.sum(start, end));
                }
            });
            // Same-sign weights give same-sign squared terms. Bounding the
            // squared norm and total absolute weight bounds every partial
            // weighted sum by Cauchy-Schwarz, even with mixed-sign entries.
            if totals.as_ref().is_some_and(|t| {
                !t.sum.is_finite()
                    || !t.squares.is_finite()
                    || t.squares.abs() > GapBounds::<F>::limit()
            }) {
                direct()
            } else {
                totals
            }
        } else {
            direct()
        };
        totals.unwrap_or_else(|| {
            let values = &mut self.workspace.column;
            values.resize(nrows, F::zero());
            values.fill(F::zero());
            column.for_each_stored(|i, value| values[i] = values[i] + value);
            let mut totals = Totals::zero();
            for (i, &value) in values.iter().enumerate() {
                totals.add(normalize(value), weights.get(i));
            }
            totals
        })
    }
}

fn weighted_terms<F: Scalar>(value: F, weight: F) -> (F, F) {
    let weighted = weight * value;
    (weighted, weighted * value)
}

struct Totals<F> {
    sum: F,
    squares: F,
}

impl<F: Scalar> Totals<F> {
    fn zero() -> Self {
        Self {
            sum: F::zero(),
            squares: F::zero(),
        }
    }

    fn add(&mut self, value: F, weight: F) {
        let (sum, squares) = weighted_terms(value, weight);
        self.sum = self.sum + sum;
        self.squares = self.squares + squares;
    }
}

fn sparse_totals<F, C, W>(
    column: &C,
    weights: &W,
    normalize: impl Fn(F) -> F,
    mut add_gap: impl FnMut(usize, usize, &mut Totals<F>),
) -> Option<Totals<F>>
where
    F: Scalar,
    C: RawColumn<F>,
    W: VectorView<F> + ?Sized,
{
    let mut totals = Totals::zero();
    let mut next = 0;
    let mut ordered = true;
    column.for_each_stored(|i, value| {
        ordered &= i >= next;
        if ordered {
            add_gap(next, i, &mut totals);
            totals.add(normalize(value), weights.get(i));
            next = i + 1;
        }
    });
    ordered.then(|| {
        add_gap(next, weights.len(), &mut totals);
        totals
    })
}

struct GapBounds<F> {
    smallest: F,
    total_bound: F,
}

impl<F: Scalar> GapBounds<F> {
    fn new<W: VectorView<F> + ?Sized>(weights: &W) -> Self {
        let mut smallest = F::infinity();
        let mut min = F::zero();
        let mut max = F::zero();
        for i in 0..weights.len() {
            let weight = weights.get(i);
            min = min.min(weight);
            max = max.max(weight);
            if weight != F::zero() {
                smallest = smallest.min(weight.abs());
            }
        }
        let total_bound = if min < F::zero() && max > F::zero() {
            F::infinity()
        } else {
            max.max(-min) * F::from_usize(weights.len()).unwrap_or_else(F::infinity)
        };
        Self {
            smallest,
            total_bound,
        }
    }

    fn limit() -> F {
        F::max_value() / F::from_u8(4).unwrap()
    }

    fn allows(&self, background: F) -> bool {
        let background = background.abs();
        let smallest = self.smallest * background;
        let largest = self.total_bound * background;
        // Factoring out the background would change arithmetic when separate
        // terms underflow or overflow. A mixed-sign set has an infinite bound
        // so its cancellations stay in row order.
        self.total_bound <= Self::limit()
            && largest <= Self::limit()
            && largest * background <= Self::limit()
            && smallest.is_normal()
            && (smallest * background).is_normal()
    }
}
