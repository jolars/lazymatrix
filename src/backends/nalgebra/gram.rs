use super::{ClosedAddAssign, ClosedMulAssign, nalgebra, nalgebra_sparse};
use crate::gram::{
    GramData, TILE, dense_gram_direct, dense_is_finite, normalize, upper_tiles, validate,
    write_tile,
};
use crate::{VectorViewMut, WeightedColumnSumsInto, WeightedColumnSumsKernel};

use crate::{MatrixRead, MatrixWrite, Scalar, VectorView, WeightedGramInto, WeightedGramKernel};
use nalgebra::{DMatrix, Dim, Matrix, RawStorage, RawStorageMut};
use nalgebra_sparse::{CscMatrix, CsrMatrix};

impl<F, R, C, S> MatrixWrite<F> for Matrix<F, R, C, S>
where
    F: Scalar + nalgebra::Scalar,
    R: Dim,
    C: Dim,
    S: RawStorageMut<F, R, C>,
{
    fn set(&mut self, row: usize, column: usize, value: F) {
        self[(row, column)] = value;
    }

    fn write_rows_first(&self) -> Option<bool> {
        Some(false)
    }

    fn contiguous_entries_mut(&mut self, rows_first: bool, outer: usize) -> Option<&mut [F]> {
        if rows_first || self.strides().0 != 1 {
            return None;
        }
        let rows = self.nrows();
        if rows == 0 {
            return Some(&mut []);
        }
        // SAFETY: The selected column has unit stride and exactly rows
        // initialized elements. Its borrow is tied to the matrix borrow.
        Some(unsafe { std::slice::from_raw_parts_mut(self.column_mut(outer).as_mut_ptr(), rows) })
    }

    #[cfg(feature = "parallel")]
    fn try_parallel_lanes(
        &mut self,
        rows_first: bool,
        visit: &(dyn Fn(usize, &mut dyn VectorViewMut<F>) + Sync),
    ) -> bool
    where
        F: Send + Sync,
    {
        if rows_first {
            return false;
        }
        let Some(workers) = crate::materialize::parallel::lane_workers(self, false) else {
            return false;
        };
        visit_columns(self, 0, workers, visit);
        true
    }
}

#[cfg(feature = "parallel")]
fn visit_columns<F, R, C, S>(
    data: &mut Matrix<F, R, C, S>,
    origin: usize,
    workers: usize,
    visit: &(dyn Fn(usize, &mut dyn VectorViewMut<F>) + Sync),
) where
    F: Scalar + nalgebra::Scalar + Send + Sync,
    R: Dim,
    C: Dim,
    S: RawStorageMut<F, R, C>,
{
    let columns = data.ncols();
    if workers == 1 || columns <= 1 {
        for (i, mut column) in data.column_iter_mut().enumerate() {
            visit(origin + i, &mut column);
        }
    } else {
        let mid = columns / 2;
        let (mut left, mut right) = data.columns_range_pair_mut(..mid, mid..);
        rayon::join(
            || visit_columns(&mut left, origin, workers / 2, visit),
            || visit_columns(&mut right, origin + mid, workers - workers / 2, visit),
        );
    }
}

impl<F, R, C, S> WeightedGramInto<F> for Matrix<F, R, C, S>
where
    F: Scalar + GramData + nalgebra::Scalar + ClosedAddAssign + ClosedMulAssign,
    R: Dim,
    C: Dim,
    S: RawStorage<F, R, C>,
{
    crate::gram::raw_gram!();
}

impl<F, R, C, S> WeightedGramKernel<F> for Matrix<F, R, C, S>
where
    F: Scalar + GramData + nalgebra::Scalar + ClosedAddAssign + ClosedMulAssign,
    R: Dim,
    C: Dim,
    S: RawStorage<F, R, C>,
{
    crate::gram::default_gram_kernel!();

    fn weighted_gram_normalized_with_execution<W, O>(
        &self,
        weights: &W,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
        _execution: &crate::Execution,
    ) -> Result<(), Self::Error>
    where
        W: VectorView<F> + ?Sized,
        O: MatrixWrite<F> + ?Sized,
    {
        let (n, p) = self.shape();
        validate(n, p, weights, centers, scales, out);
        if p == 0 {
            return Ok(());
        }
        let at = |i, j| self[(i, j)];
        if n == 0 || !dense_is_finite((n, p), at, weights, centers, scales) {
            dense_gram_direct((n, p), at, weights, centers, scales, out);
            return Ok(());
        }
        let matrix = self.columns(0, p);
        #[cfg(feature = "parallel")]
        if crate::gram::should_parallelize_dense(n, p)
            && crate::gram::parallel_tiles(
                _execution,
                p,
                weights,
                || GramTile::new(n, p),
                |tile, weights, j, k| tile.compute(&matrix, weights, centers, scales, j, k),
                |tile, j, k| write_tile(p, j, k, out, |a, b| tile.block[(a, b)]),
            )
        {
            return Ok(());
        }

        let mut tile = GramTile::new(n, p);
        for (j, k) in upper_tiles(p) {
            tile.compute(&matrix, weights, centers, scales, j, k);
            write_tile(p, j, k, out, |a, b| tile.block[(a, b)]);
        }
        Ok(())
    }
}

const PANEL_ROWS: usize = 256;

struct GramTile<F> {
    left: DMatrix<F>,
    right: DMatrix<F>,
    block: DMatrix<F>,
}

impl<F> GramTile<F>
where
    F: Scalar + nalgebra::Scalar + ClosedAddAssign + ClosedMulAssign,
{
    fn new(rows: usize, columns: usize) -> Self {
        let width = columns.min(TILE);
        let depth = rows.min(PANEL_ROWS);
        Self {
            left: DMatrix::zeros(width, depth),
            right: DMatrix::zeros(depth, width),
            block: DMatrix::zeros(width, width),
        }
    }

    fn compute(
        &mut self,
        matrix: &impl MatrixRead<F>,
        weights: &(impl VectorView<F> + ?Sized),
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        j: usize,
        k: usize,
    ) {
        let (n, p) = (matrix.nrows(), matrix.ncols());
        let nj = (p - j).min(TILE);
        let nk = (p - k).min(TILE);
        for start in (0..n).step_by(PANEL_ROWS) {
            let nr = (n - start).min(PANEL_ROWS);
            for r in 0..nr {
                let weight = weights.get(start + r);
                for a in 0..nj {
                    // Pack the weighted panel already transposed for GEMM.
                    self.left[(a, r)] =
                        normalize(matrix.get(start + r, j + a), j + a, centers, scales) * weight;
                }
            }
            for b in 0..nk {
                for r in 0..nr {
                    self.right[(r, b)] =
                        normalize(matrix.get(start + r, k + b), k + b, centers, scales);
                }
            }
            self.block.view_mut((0, 0), (nj, nk)).gemm(
                F::one(),
                &self.left.view((0, 0), (nj, nr)),
                &self.right.view((0, 0), (nr, nk)),
                if start == 0 { F::zero() } else { F::one() },
            );
        }
    }
}

impl<F: Scalar + GramData> WeightedGramInto<F> for CsrMatrix<F> {
    crate::gram::raw_gram!();
}

impl<F: Scalar + GramData> WeightedGramKernel<F> for CsrMatrix<F> {
    crate::gram::default_gram_kernel!();

    fn weighted_gram_normalized_with_execution<W, O>(
        &self,
        weights: &W,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
        execution: &crate::Execution,
    ) -> Result<(), Self::Error>
    where
        W: VectorView<F> + ?Sized,
        O: MatrixWrite<F> + ?Sized,
    {
        crate::gram::sparse_row_gram(self, weights, centers, scales, out, execution);
        Ok(())
    }
}

impl<F> WeightedGramInto<F> for CscMatrix<F>
where
    F: Scalar + crate::gram::GramData,
{
    crate::gram::raw_gram!();
}

impl<F> WeightedGramKernel<F> for CscMatrix<F>
where
    F: Scalar + crate::gram::GramData,
{
    crate::gram::default_gram_kernel!();

    fn weighted_gram_normalized_with_execution<W, O>(
        &self,
        weights: &W,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
        execution: &crate::Execution,
    ) -> Result<(), Self::Error>
    where
        W: VectorView<F> + ?Sized,
        O: MatrixWrite<F> + ?Sized,
    {
        crate::gram::sparse_gram(self, weights, centers, scales, out, execution);
        Ok(())
    }
}

impl<F> WeightedColumnSumsInto<F> for CscMatrix<F>
where
    F: Scalar + crate::execution::ParallelData,
{
    fn weighted_column_sums_into<W, O>(&self, weights: &W, out: &mut O) -> Result<(), Self::Error>
    where
        W: VectorView<F> + ?Sized,
        O: VectorViewMut<F> + ?Sized,
    {
        self.weighted_column_sums_normalized_into(weights, None, None, out)
    }
}

impl<F> WeightedColumnSumsKernel<F> for CscMatrix<F>
where
    F: Scalar + crate::execution::ParallelData,
{
    fn weighted_column_sums_normalized_into<W, O>(
        &self,
        weights: &W,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
    ) -> Result<(), Self::Error>
    where
        W: VectorView<F> + ?Sized,
        O: VectorViewMut<F> + ?Sized,
    {
        crate::weighted_sums::sparse_sums(self, weights, centers, scales, out);
        Ok(())
    }
}
