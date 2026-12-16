use super::{faer, faer_traits};
use crate::gram::{dense_gram_direct, dense_is_finite, normalize, validate};
use crate::{
    MatrixShape, MatrixWrite, Scalar, VectorView, VectorViewMut, WeightedColumnSumsInto,
    WeightedColumnSumsKernel, WeightedGramInto, WeightedGramKernel,
};
use faer::linalg::matmul::matmul;
use faer::sparse::{SparseColMat, SparseColMatMut, SparseColMatRef};
use faer::{Accum, Mat, MatMut, MatRef, Par};

impl<F> MatrixShape for MatMut<'_, F> {
    fn nrows(&self) -> usize {
        MatMut::nrows(self)
    }
    fn ncols(&self) -> usize {
        MatMut::ncols(self)
    }
}
impl<F: Scalar> MatrixWrite<F> for Mat<F> {
    fn set(&mut self, row: usize, column: usize, value: F) {
        self[(row, column)] = value;
    }
}
impl<F: Scalar> MatrixWrite<F> for MatMut<'_, F> {
    fn set(&mut self, row: usize, column: usize, value: F) {
        self[(row, column)] = value;
    }
}

fn dense_gram<F, W, O>(
    matrix: MatRef<'_, F>,
    weights: &W,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &mut O,
) where
    F: Scalar + faer_traits::ComplexField,
    W: VectorView<F> + ?Sized,
    O: MatrixWrite<F> + ?Sized,
{
    let (n, p) = (matrix.nrows(), matrix.ncols());
    validate(n, p, weights, centers, scales, out);
    if p == 0 {
        return;
    }
    if n == 0 || !dense_is_finite((n, p), |i, j| matrix[(i, j)], weights, centers, scales) {
        dense_gram_direct((n, p), |i, j| matrix[(i, j)], weights, centers, scales, out);
        return;
    }

    let tiles = (0..p)
        .step_by(GRAM_TILE_COLUMNS)
        .flat_map(|j| (j..p).step_by(GRAM_TILE_COLUMNS).map(move |k| (j, k)));

    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;

        let columns = p.div_ceil(GRAM_TILE_COLUMNS);
        let workers = rayon::current_num_threads().min(columns.saturating_mul(columns + 1) / 2);
        // Small products rarely amortize weight packing and Rayon dispatch.
        let work = n.saturating_mul(p).saturating_mul(p);
        if workers > 1 && work >= 2_000_000 {
            // VectorView and MatrixWrite need not be thread-safe. Share a copy
            // of the weights and write completed tiles on the calling thread.
            let weights: Vec<_> = (0..n).map(|row| weights.get(row)).collect();
            let mut workspaces: Vec<_> = (0..workers).map(|_| GramTile::new(n, p)).collect();
            let mut tiles = tiles;
            let mut batch = Vec::with_capacity(workers);
            loop {
                batch.extend(tiles.by_ref().take(workers));
                if batch.is_empty() {
                    break;
                }
                workspaces
                    .par_iter_mut()
                    .zip(batch.par_iter())
                    .for_each(|(workspace, &(j, k))| {
                        workspace.compute(matrix, weights.as_slice(), centers, scales, j, k);
                    });
                for (workspace, (j, k)) in workspaces.iter().zip(batch.drain(..)) {
                    workspace.write(p, j, k, out);
                }
            }
            return;
        }
    }

    let mut workspace = GramTile::new(n, p);
    for (j, k) in tiles {
        workspace.compute(matrix, weights, centers, scales, j, k);
        workspace.write(p, j, k, out);
    }
}

const GRAM_TILE_ROWS: usize = 256;
const GRAM_TILE_COLUMNS: usize = 32;

// Bounded panels allow native GEMM without retaining a normalized design.
struct GramTile<F> {
    left: Mat<F>,
    right: Mat<F>,
    block: Mat<F>,
}

impl<F: Scalar + faer_traits::ComplexField> GramTile<F> {
    fn new(rows: usize, columns: usize) -> Self {
        let rows = rows.min(GRAM_TILE_ROWS);
        let columns = columns.min(GRAM_TILE_COLUMNS);
        Self {
            left: Mat::zeros(rows, columns),
            right: Mat::zeros(rows, columns),
            block: Mat::zeros(columns, columns),
        }
    }

    fn compute<W: VectorView<F> + ?Sized>(
        &mut self,
        matrix: MatRef<'_, F>,
        weights: &W,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        j: usize,
        k: usize,
    ) {
        let (n, p) = (matrix.nrows(), matrix.ncols());
        let nj = (p - j).min(GRAM_TILE_COLUMNS);
        let nk = (p - k).min(GRAM_TILE_COLUMNS);
        for row in (0..n).step_by(GRAM_TILE_ROWS) {
            let nr = (n - row).min(GRAM_TILE_ROWS);
            for a in 0..nj {
                for i in 0..nr {
                    self.left[(i, a)] = normalize(matrix[(row + i, j + a)], j + a, centers, scales)
                        * weights.get(row + i);
                }
            }
            for b in 0..nk {
                for i in 0..nr {
                    self.right[(i, b)] =
                        normalize(matrix[(row + i, k + b)], k + b, centers, scales);
                }
            }
            matmul(
                self.block.as_mut().submatrix_mut(0, 0, nj, nk),
                if row == 0 { Accum::Replace } else { Accum::Add },
                self.left.as_ref().submatrix(0, 0, nr, nj).transpose(),
                self.right.as_ref().submatrix(0, 0, nr, nk),
                F::one(),
                Par::Seq,
            );
        }
    }

    fn write<O: MatrixWrite<F> + ?Sized>(&self, p: usize, j: usize, k: usize, out: &mut O) {
        for a in 0..(p - j).min(GRAM_TILE_COLUMNS) {
            for b in 0..(p - k).min(GRAM_TILE_COLUMNS) {
                if j + a <= k + b {
                    let value = self.block[(a, b)];
                    out.set(j + a, k + b, value);
                    if j + a != k + b {
                        out.set(k + b, j + a, value);
                    }
                }
            }
        }
    }
}

macro_rules! impl_dense_weighted_products {
    ($matrix:ty) => {
        impl<F: Scalar + faer_traits::ComplexField> WeightedGramInto<F> for $matrix {
            fn weighted_gram_into<W, O>(&self, weights: &W, out: &mut O) -> Result<(), Self::Error>
            where
                W: VectorView<F> + ?Sized,
                O: MatrixWrite<F> + ?Sized,
            {
                self.weighted_gram_normalized_into(weights, None, None, out)
            }
        }

        impl<F: Scalar + faer_traits::ComplexField> WeightedGramKernel<F> for $matrix {
            fn weighted_gram_normalized_into<W, O>(
                &self,
                weights: &W,
                centers: Option<&[F]>,
                scales: Option<&[F]>,
                out: &mut O,
            ) -> Result<(), Self::Error>
            where
                W: VectorView<F> + ?Sized,
                O: MatrixWrite<F> + ?Sized,
            {
                dense_gram(self.as_ref(), weights, centers, scales, out);
                Ok(())
            }
        }

        impl<F: Scalar> WeightedColumnSumsInto<F> for $matrix {
            fn weighted_column_sums_into<W, O>(
                &self,
                weights: &W,
                out: &mut O,
            ) -> Result<(), Self::Error>
            where
                W: VectorView<F> + ?Sized,
                O: VectorViewMut<F> + ?Sized,
            {
                self.weighted_column_sums_normalized_into(weights, None, None, out)
            }
        }

        impl<F: Scalar> WeightedColumnSumsKernel<F> for $matrix {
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
                crate::weighted_sums::dense_sums(
                    (self.nrows(), self.ncols()),
                    |i, j| self[(i, j)],
                    weights,
                    centers,
                    scales,
                    out,
                );
                Ok(())
            }
        }
    };
}

impl_dense_weighted_products!(Mat<F>);
impl_dense_weighted_products!(MatRef<'_, F>);
impl_dense_weighted_products!(MatMut<'_, F>);

macro_rules! impl_sparse_weighted_products {
    ($matrix:ty) => {
        impl<F> WeightedGramInto<F> for $matrix
        where
            F: Scalar,
        {
            fn weighted_gram_into<W, O>(&self, weights: &W, out: &mut O) -> Result<(), Self::Error>
            where
                W: VectorView<F> + ?Sized,
                O: MatrixWrite<F> + ?Sized,
            {
                self.weighted_gram_normalized_into(weights, None, None, out)
            }
        }

        impl<F> WeightedGramKernel<F> for $matrix
        where
            F: Scalar,
        {
            fn weighted_gram_normalized_into<W, O>(
                &self,
                weights: &W,
                centers: Option<&[F]>,
                scales: Option<&[F]>,
                out: &mut O,
            ) -> Result<(), Self::Error>
            where
                W: VectorView<F> + ?Sized,
                O: MatrixWrite<F> + ?Sized,
            {
                crate::gram::sparse_gram(self, weights, centers, scales, out);
                Ok(())
            }
        }

        impl<F> WeightedColumnSumsInto<F> for $matrix
        where
            F: Scalar,
        {
            fn weighted_column_sums_into<W, O>(
                &self,
                weights: &W,
                out: &mut O,
            ) -> Result<(), Self::Error>
            where
                W: VectorView<F> + ?Sized,
                O: VectorViewMut<F> + ?Sized,
            {
                self.weighted_column_sums_normalized_into(weights, None, None, out)
            }
        }

        impl<F> WeightedColumnSumsKernel<F> for $matrix
        where
            F: Scalar,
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
    };
}

impl_sparse_weighted_products!(SparseColMat<usize, F>);
impl_sparse_weighted_products!(SparseColMatRef<'_, usize, F>);
impl_sparse_weighted_products!(SparseColMatMut<'_, usize, F>);
