//! Backend-independent validation and Gram accumulation.

use crate::{MatrixWrite, Scalar, VectorView};

#[cfg(any(
    feature = "ndarray_all",
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "sprs_all"
))]
mod tiles;
#[cfg(any(
    feature = "ndarray_all",
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "sprs_all"
))]
pub(crate) use tiles::*;

#[cfg(any(feature = "faer_all", feature = "ndarray_all"))]
pub(crate) fn dense_is_finite<F, W>(
    shape: (usize, usize),
    at: impl Fn(usize, usize) -> F,
    weights: &W,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
) -> bool
where
    F: Scalar,
    W: VectorView<F> + ?Sized,
{
    let (nrows, ncols) = shape;
    (0..nrows).all(|i| weights.get(i).is_finite())
        && centers.is_none_or(|c| c.iter().all(|v| v.is_finite()))
        && scales.is_none_or(|s| s.iter().all(|v| v.is_finite()))
        && (0..ncols).all(|j| {
            (0..nrows).all(|i| {
                let x = normalize(at(i, j), j, centers, scales);
                x.is_finite() && (x * weights.get(i)).is_finite()
            })
        })
}

#[cfg(any(feature = "faer_all", feature = "ndarray_all"))]
pub(crate) fn dense_gram_direct<F, W, O>(
    shape: (usize, usize),
    at: impl Fn(usize, usize) -> F,
    weights: &W,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &mut O,
) where
    F: Scalar,
    W: VectorView<F> + ?Sized,
    O: MatrixWrite<F> + ?Sized,
{
    let (nrows, ncols) = shape;
    // GEMM can reorder nonfinite terms, so preserve scalar evaluation here.
    for j in 0..ncols {
        for k in j..ncols {
            let sum = (0..nrows)
                .map(|i| {
                    (normalize(at(i, j), j, centers, scales) * weights.get(i))
                        * normalize(at(i, k), k, centers, scales)
                })
                .sum();
            out.set(j, k, sum);
            if j != k {
                out.set(k, j, sum);
            }
        }
    }
}

/// Normalize borrowed CSR rows in bounded panels, including implicit zeros.
#[cfg(feature = "sprs_all")]
pub(crate) fn sparse_row_gram<F, M, W, O>(
    matrix: &M,
    weights: &W,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &mut O,
    _execution: &crate::Execution,
) where
    F: Scalar + GramData,
    M: crate::SparseRows<F> + GramData + ?Sized,
    W: VectorView<F> + ?Sized,
    O: MatrixWrite<F> + ?Sized,
{
    let (n, p) = (matrix.nrows(), matrix.ncols());
    validate(n, p, weights, centers, scales, out);
    #[cfg(feature = "parallel")]
    if should_parallelize_dense(n, p)
        && parallel_tiles(
            _execution,
            p,
            weights,
            || [F::zero(); TILE * TILE],
            |block, weights, j, k| {
                sparse_row_tile(matrix, weights, centers, scales, j, k, block);
            },
            |block, j, k| write_tile(p, j, k, out, |a, b| block[a * TILE + b]),
        )
    {
        return;
    }

    let mut block = [F::zero(); TILE * TILE];
    for (j, k) in upper_tiles(p) {
        sparse_row_tile(matrix, weights, centers, scales, j, k, &mut block);
        write_tile(p, j, k, out, |a, b| block[a * TILE + b]);
    }
}

#[cfg(feature = "sprs_all")]
fn sparse_row_tile<F, M, W>(
    matrix: &M,
    weights: &W,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    j: usize,
    k: usize,
    block: &mut [F; TILE * TILE],
) where
    F: Scalar,
    M: crate::SparseRows<F> + ?Sized,
    W: VectorView<F> + ?Sized,
{
    let (n, p) = (matrix.nrows(), matrix.ncols());
    let nj = (p - j).min(TILE);
    let nk = (p - k).min(TILE);
    block.fill(F::zero());
    for i in 0..n {
        let mut left = [F::zero(); TILE];
        let mut right = [F::zero(); TILE];
        let (columns, values) = matrix.sparse_row(i);
        // Sum duplicates before normalization, and retain implicit zeros.
        for (&column, &value) in columns.iter().zip(values) {
            if (j..j + nj).contains(&column) {
                left[column - j] = left[column - j] + value;
            }
            if (k..k + nk).contains(&column) {
                right[column - k] = right[column - k] + value;
            }
        }
        for (b, value) in right[..nk].iter_mut().enumerate() {
            *value = normalize(*value, k + b, centers, scales);
        }
        let weight = weights.get(i);
        for (a, &value) in left[..nj].iter().enumerate() {
            let lhs = normalize(value, j + a, centers, scales) * weight;
            for (destination, &rhs) in block[a * TILE..][..nk].iter_mut().zip(&right[..nk]) {
                *destination = *destination + lhs * rhs;
            }
        }
    }
}

pub(crate) fn validate<F, W, O>(
    nrows: usize,
    ncols: usize,
    weights: &W,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &O,
) where
    F: Scalar,
    W: VectorView<F> + ?Sized,
    O: MatrixWrite<F> + ?Sized,
{
    assert_eq!(
        weights.len(),
        nrows,
        "weighted_gram_into: weights length mismatch"
    );
    assert_eq!(
        (out.nrows(), out.ncols()),
        (ncols, ncols),
        "weighted_gram_into: output shape mismatch"
    );
    validate_normalization(ncols, centers, scales);
}

pub(crate) fn validate_normalization<F: Scalar>(
    ncols: usize,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
) {
    if let Err(error) = crate::normalization::validate_column_parts(ncols, centers, scales) {
        panic!("{error}");
    }
}

#[cfg(any(
    feature = "ndarray_all",
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "sprs_all"
))]
pub(crate) fn normalize<F: Scalar>(
    mut value: F,
    column: usize,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
) -> F {
    if let Some(c) = centers {
        value = value - c[column];
    }
    if let Some(s) = scales {
        value = value / s[column];
    }
    value
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
mod sparse {
    use super::{GramData, TILE, normalize, upper_tiles, validate, write_tile};
    use crate::weight_sums::WeightSums;
    use crate::{MatrixWrite, Scalar, SparseColumns, VectorView};

    struct CachedColumn<'a, F> {
        rows: &'a [usize],
        raw: &'a [F],
        normalized: Vec<F>,
        background: F,
        safe: bool,
    }

    impl<F: Scalar> CachedColumn<'_, F> {
        fn value(
            &self,
            index: usize,
            column: usize,
            centers: Option<&[F]>,
            scales: Option<&[F]>,
        ) -> F {
            self.normalized
                .as_slice()
                .get(index)
                .copied()
                .unwrap_or_else(|| normalize(self.raw[index], column, centers, scales))
        }
    }

    struct Panel<F> {
        values: Vec<F>,
        cursors: [usize; TILE],
        first: usize,
        count: usize,
    }

    impl<F: Scalar> Panel<F> {
        fn new() -> Self {
            Self {
                values: vec![F::zero(); TILE * TILE],
                cursors: [0; TILE],
                first: 0,
                count: 0,
            }
        }

        fn reset(&mut self, first: usize, count: usize) {
            self.first = first;
            self.count = count;
            self.cursors.fill(0);
        }

        fn fill(
            &mut self,
            columns: &[CachedColumn<'_, F>],
            row: usize,
            rows: usize,
            centers: Option<&[F]>,
            scales: Option<&[F]>,
        ) {
            for a in 0..self.count {
                let column = self.first + a;
                let background = columns[column].background;
                for i in 0..rows {
                    self.values[i * TILE + a] = background;
                }
                let CachedColumn {
                    rows: indices,
                    raw: values,
                    ..
                } = columns[column];
                let cursor = &mut self.cursors[a];
                while *cursor < indices.len() && indices[*cursor] < row + rows {
                    self.values[(indices[*cursor] - row) * TILE + a] =
                        normalize(values[*cursor], column, centers, scales);
                    *cursor += 1;
                }
            }
        }
    }

    struct PanelTile<F> {
        left: Panel<F>,
        right: Panel<F>,
        block: [F; TILE * TILE],
    }

    impl<F: Scalar> PanelTile<F> {
        fn new() -> Self {
            Self {
                left: Panel::new(),
                right: Panel::new(),
                block: [F::zero(); TILE * TILE],
            }
        }

        fn compute<W: VectorView<F> + ?Sized>(
            &mut self,
            columns: &[CachedColumn<'_, F>],
            weights: &W,
            centers: Option<&[F]>,
            scales: Option<&[F]>,
            j: usize,
            k: usize,
        ) {
            let n = weights.len();
            let p = columns.len();
            let Self { left, right, block } = self;
            left.reset(j, (p - j).min(TILE));
            right.reset(k, (p - k).min(TILE));
            block.fill(F::zero());
            for row in (0..n).step_by(TILE) {
                let rows = (n - row).min(TILE);
                left.fill(columns, row, rows, centers, scales);
                right.fill(columns, row, rows, centers, scales);
                for i in 0..rows {
                    let weight = weights.get(row + i);
                    let rhs = &right.values[i * TILE..][..right.count];
                    for a in 0..left.count {
                        let lhs = left.values[i * TILE + a] * weight;
                        let destination = &mut block[a * TILE..][..right.count];
                        // Independent accumulators preserve the summation order within each cell.
                        for (value, &y) in destination.iter_mut().zip(rhs) {
                            *value = *value + lhs * y;
                        }
                    }
                }
            }
        }
    }

    fn tiled_gram<F, W, O>(
        columns: &[CachedColumn<'_, F>],
        weights: &W,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
        _execution: &crate::Execution,
    ) where
        F: Scalar + GramData,
        W: VectorView<F> + ?Sized,
        O: MatrixWrite<F> + ?Sized,
    {
        let p = columns.len();
        #[cfg(feature = "parallel")]
        if super::should_parallelize_dense(weights.len(), p)
            && super::parallel_tiles(
                _execution,
                p,
                weights,
                PanelTile::new,
                |tile, weights, j, k| tile.compute(columns, weights, centers, scales, j, k),
                |tile, j, k| write_tile(p, j, k, out, |a, b| tile.block[a * TILE + b]),
            )
        {
            return;
        }

        let mut tile = PanelTile::new();
        for (j, k) in upper_tiles(p) {
            tile.compute(columns, weights, centers, scales, j, k);
            write_tile(p, j, k, out, |a, b| tile.block[a * TILE + b]);
        }
    }

    pub(crate) fn sparse_gram<F, M, W, O>(
        matrix: &M,
        weights: &W,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
        execution: &crate::Execution,
    ) where
        F: Scalar + GramData,
        M: SparseColumns<F> + ?Sized,
        W: VectorView<F> + ?Sized,
        O: MatrixWrite<F> + ?Sized,
    {
        let (n, p) = (matrix.nrows(), matrix.ncols());
        validate(n, p, weights, centers, scales, out);
        if p == 0 {
            return;
        }
        let finite_weights = (0..n).all(|i| weights.get(i).is_finite());
        let max_weight = (0..n).fold(F::zero(), |m, i| m.max(weights.get(i).abs()));
        let nnz: usize = (0..p).map(|j| matrix.sparse_column(j).0.len()).sum();
        // Limit the normalized-value cache to sparse input. Dense or nearly
        // dense fallback cases must not duplicate the entire design matrix.
        let cache_normalized = nnz <= n.saturating_mul(p) / 4;
        let mut columns: Vec<_> = (0..p)
            .map(|j| {
                let (rows, values) = matrix.sparse_column(j);
                let background = normalize(F::zero(), j, centers, scales);
                let normalized: Vec<_> = if cache_normalized {
                    values
                        .iter()
                        .map(|&x| normalize(x, j, centers, scales))
                        .collect()
                } else {
                    Vec::new()
                };
                let safe = finite_weights
                    && (background * max_weight).is_finite()
                    && rows.windows(2).all(|pair| pair[0] < pair[1])
                    && rows.iter().enumerate().all(|(a, &i)| {
                        (normalized
                            .as_slice()
                            .get(a)
                            .copied()
                            .unwrap_or_else(|| normalize(values[a], j, centers, scales))
                            * weights.get(i))
                        .is_finite()
                    });
                CachedColumn {
                    rows,
                    raw: values,
                    normalized,
                    background,
                    safe,
                }
            })
            .collect();
        let centered = columns.iter().any(|column| column.background != F::zero());
        // At moderate densities, bounded panels avoid a range-sum query for
        // nearly every stored entry. Very sparse matrices retain sparse work.
        if centered
            && n > 0
            && p >= 16
            && columns.iter().all(|column| column.safe)
            && nnz as f64 / (n as f64 * p as f64) >= 0.02
        {
            tiled_gram(&columns, weights, centers, scales, out, execution);
            return;
        }
        let weight_sums = centered.then(|| {
            if finite_weights && p >= 16 && n >= 256 && nnz as f64 / (n as f64 * p as f64) < 0.02 {
                WeightSums::new_fast(weights)
            } else {
                WeightSums::new(weights)
            }
        });
        if weight_sums.as_ref().is_some_and(|tree| !tree.is_finite()) {
            for column in &mut columns {
                column.safe = false;
            }
        }
        let products = PairProducts {
            columns: &columns,
            weight_sums: weight_sums.as_ref(),
            centers,
            scales,
            max_weight,
        };
        let mut scratch = None;
        // Sparse merges do more work per entry than dense multiply-adds.
        // Compare estimated pair work with the cost of copying row weights too.
        #[cfg(feature = "parallel")]
        let pair_work = p.saturating_mul(nnz.saturating_add(p));
        #[cfg(feature = "parallel")]
        if pair_work >= 250_000.max(n.saturating_mul(8))
            && columns.iter().all(|column| column.safe)
            && super::parallel_tiles(
                execution,
                p,
                weights,
                || [None; TILE * TILE],
                |block, weights, j, k| {
                    for a in 0..(p - j).min(TILE) {
                        let start = if j == k { a } else { 0 };
                        for b in start..(p - k).min(TILE) {
                            block[a * TILE + b] = products.fast(weights, j + a, k + b);
                        }
                    }
                },
                |block, j, k| {
                    // Handle exceptional pairs with one shared pair of working columns.
                    write_tile(p, j, k, out, |a, b| {
                        block[a * TILE + b].unwrap_or_else(|| {
                            products.fallback(weights, j + a, k + b, &mut scratch)
                        })
                    });
                },
            )
        {
            return;
        }

        for j in 0..p {
            for k in j..p {
                let sum = products
                    .fast(weights, j, k)
                    .unwrap_or_else(|| products.fallback(weights, j, k, &mut scratch));
                out.set(j, k, sum);
                if j != k {
                    out.set(k, j, sum);
                }
            }
        }
    }

    struct PairProducts<'a, F> {
        columns: &'a [CachedColumn<'a, F>],
        weight_sums: Option<&'a WeightSums<F>>,
        centers: Option<&'a [F]>,
        scales: Option<&'a [F]>,
        max_weight: F,
    }

    impl<F: Scalar> PairProducts<'_, F> {
        fn fast<W: VectorView<F> + ?Sized>(&self, weights: &W, j: usize, k: usize) -> Option<F> {
            let n = weights.len();
            let left = &self.columns[j];
            let right = &self.columns[k];
            let (jr, kr) = (left.rows, right.rows);
            let (bj, bk) = (left.background, right.background);
            let mut sum = F::zero();
            if !(left.safe && right.safe && ((bj * self.max_weight) * bk).is_finite()) {
                return None;
            }
            let Self {
                centers,
                scales,
                weight_sums,
                ..
            } = *self;
            if bj == F::zero() && bk == F::zero() {
                let (mut a, mut b) = (0, 0);
                while a < jr.len() && b < kr.len() {
                    match jr[a].cmp(&kr[b]) {
                        std::cmp::Ordering::Less => a += 1,
                        std::cmp::Ordering::Greater => b += 1,
                        std::cmp::Ordering::Equal => {
                            let x = left.value(a, j, centers, scales);
                            let y = right.value(b, k, centers, scales);
                            sum = sum + (x * weights.get(jr[a])) * y;
                            a += 1;
                            b += 1;
                        }
                    }
                }
            } else {
                let (mut a, mut b, mut next) = (0, 0, 0);
                while a < jr.len() || b < kr.len() {
                    let row = jr
                        .get(a)
                        .copied()
                        .unwrap_or(n)
                        .min(kr.get(b).copied().unwrap_or(n));
                    if next < row && bj != F::zero() && bk != F::zero() {
                        sum = sum + (bj * weight_sums.unwrap().sum(next, row)) * bk;
                    }
                    let x = if jr.get(a) == Some(&row) {
                        let x = left.value(a, j, centers, scales);
                        a += 1;
                        x
                    } else {
                        bj
                    };
                    let y = if kr.get(b) == Some(&row) {
                        let y = right.value(b, k, centers, scales);
                        b += 1;
                        y
                    } else {
                        bk
                    };
                    sum = sum + (x * weights.get(row)) * y;
                    next = row + 1;
                }
                if next < n && bj != F::zero() && bk != F::zero() {
                    sum = sum + (bj * weight_sums.unwrap().sum(next, n)) * bk;
                }
            }
            sum.is_finite().then_some(sum)
        }

        fn fallback<W: VectorView<F> + ?Sized>(
            &self,
            weights: &W,
            j: usize,
            k: usize,
            scratch: &mut Option<(Vec<F>, Vec<F>)>,
        ) -> F {
            let n = weights.len();
            let left = &self.columns[j];
            let right = &self.columns[k];
            let (jr, kr) = (left.rows, right.rows);
            let Self {
                centers, scales, ..
            } = *self;
            // Two working columns retain IEEE operations on implicit
            // zeros and combine duplicate raw entries before centering.
            let (x, y) = scratch.get_or_insert_with(|| (vec![F::zero(); n], vec![F::zero(); n]));
            x.fill(F::zero());
            y.fill(F::zero());
            for (&i, &v) in jr.iter().zip(left.raw) {
                x[i] = x[i] + v;
            }
            for (&i, &v) in kr.iter().zip(right.raw) {
                y[i] = y[i] + v;
            }
            (0..n)
                .map(|i| {
                    (normalize(x[i], j, centers, scales) * weights.get(i))
                        * normalize(y[i], k, centers, scales)
                })
                .sum()
        }
    }

    #[cfg(test)]
    mod tests {
        use super::WeightSums;

        #[test]
        fn fast_weight_ranges_match_direct_sums() {
            for n in [1, 2, 3, 7, 16, 35, 100] {
                let weights: Vec<_> = (0..n).map(|i| (i % 7) as f64 - 2.0).collect();
                let sums = WeightSums::new_fast(&weights);
                for start in 0..=n {
                    for end in start..=n {
                        let expected: f64 = weights[start..end].iter().sum();
                        assert_eq!(sums.sum(start, end), expected);
                    }
                }
            }
            let mut weights = vec![1.0_f64; 1_000];
            weights[0] = 1e16;
            let sums = WeightSums::new_fast(&weights);
            assert_eq!(sums.sum(1, 1_000), 999.0);

            let mut weights = vec![1.0_f32; 1_000];
            weights[0] = 1e8;
            let sums = WeightSums::new_fast(&weights);
            assert_eq!(sums.sum(1, 1_000), 999.0);
        }
    }
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
pub(crate) use sparse::sparse_gram;

#[cfg(all(test, feature = "sprs_all"))]
mod row_tests {
    use super::*;
    use crate::{MatrixShape, SparseRows};

    struct Rows;
    impl MatrixShape for Rows {
        fn nrows(&self) -> usize {
            2
        }
        fn ncols(&self) -> usize {
            3
        }
    }
    impl SparseRows<f64> for Rows {
        fn sparse_row(&self, row: usize) -> (&[usize], &[f64]) {
            if row == 0 {
                (&[2, 0, 2], &[3.0, 1.0, -1.0])
            } else {
                (&[], &[])
            }
        }
    }
    struct Output([[f64; 3]; 3]);
    impl MatrixShape for Output {
        fn nrows(&self) -> usize {
            3
        }
        fn ncols(&self) -> usize {
            3
        }
    }
    impl MatrixWrite<f64> for Output {
        fn set(&mut self, row: usize, col: usize, value: f64) {
            self.0[row][col] = value;
        }
    }

    #[test]
    fn row_gram_sums_unsorted_duplicates_before_normalizing() {
        let mut out = Output([[99.0; 3]; 3]);
        sparse_row_gram(
            &Rows,
            &vec![2.0, -1.0],
            Some(&[1.0; 3]),
            Some(&[2.0, 1.0, 0.5]),
            &mut out,
            &crate::Execution::serial(),
        );
        assert_eq!(
            out.0,
            [[-0.25, -0.5, -1.0], [-0.5, 1.0, -6.0], [-1.0, -6.0, 4.0]]
        );
    }
}
