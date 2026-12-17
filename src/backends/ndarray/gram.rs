use super::ndarray;

use crate::gram::{
    GramData, TILE, dense_gram_direct, dense_is_finite, normalize, upper_tiles, validate,
    write_tile,
};
use crate::{MatrixWrite, Scalar, VectorView, WeightedGramInto, WeightedGramKernel};
use ndarray::linalg::general_mat_mul;
use ndarray::{Array2, ArrayBase, ArrayView2, Data, DataMut, Ix2, s};

impl<F, S> MatrixWrite<F> for ArrayBase<S, Ix2>
where
    F: Scalar + 'static,
    S: DataMut<Elem = F>,
{
    fn set(&mut self, row: usize, column: usize, value: F) {
        self[(row, column)] = value;
    }
}

impl<F, S> WeightedGramInto<F> for ArrayBase<S, Ix2>
where
    F: Scalar + GramData + 'static,
    S: Data<Elem = F>,
{
    crate::gram::raw_gram!();
}

impl<F, S> WeightedGramKernel<F> for ArrayBase<S, Ix2>
where
    F: Scalar + GramData + 'static,
    S: Data<Elem = F>,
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
        validate(self.nrows(), self.ncols(), weights, centers, scales, out);
        let (n, p) = (self.nrows(), self.ncols());
        if p == 0 {
            return Ok(());
        }
        if n == 0 {
            for j in 0..p {
                for k in 0..p {
                    out.set(j, k, F::zero());
                }
            }
            return Ok(());
        }
        if !dense_is_finite((n, p), |i, j| self[(i, j)], weights, centers, scales) {
            dense_gram_direct((n, p), |i, j| self[(i, j)], weights, centers, scales, out);
            return Ok(());
        }
        let matrix = self.view();
        #[cfg(feature = "parallel")]
        if !super::BLAS
            && crate::gram::should_parallelize_dense(n, p)
            && crate::gram::parallel_tiles(
                _execution,
                p,
                weights,
                || GramTile::new(n, p),
                |workspace, weights, j, k| {
                    workspace.compute(matrix, weights, centers, scales, j, k)
                },
                |workspace, j, k| write_tile(p, j, k, out, |a, b| workspace.block[(a, b)]),
            )
        {
            return Ok(());
        }

        let mut workspace = GramTile::new(n, p);
        for (j, k) in upper_tiles(p) {
            workspace.compute(matrix, weights, centers, scales, j, k);
            write_tile(p, j, k, out, |a, b| workspace.block[(a, b)]);
        }
        Ok(())
    }
}

const ROWS: usize = 256;

// Bounded panels allow GEMM without retaining a normalized design.
struct GramTile<F> {
    left: Array2<F>,
    right: Array2<F>,
    block: Array2<F>,
}

impl<F: Scalar + 'static> GramTile<F> {
    fn new(rows: usize, columns: usize) -> Self {
        let columns = columns.min(TILE);
        let left = Array2::zeros((rows.min(ROWS), columns));
        Self {
            right: left.clone(),
            left,
            block: Array2::zeros((columns, columns)),
        }
    }

    fn compute<W: VectorView<F> + ?Sized>(
        &mut self,
        matrix: ArrayView2<'_, F>,
        weights: &W,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        j: usize,
        k: usize,
    ) {
        let (n, p) = matrix.dim();
        let nj = (p - j).min(TILE);
        let nk = (p - k).min(TILE);
        self.block.fill(F::zero());
        for row in (0..n).step_by(ROWS) {
            let nr = (n - row).min(ROWS);
            for i in 0..nr {
                for a in 0..nj {
                    self.left[(i, a)] = normalize(matrix[(row + i, j + a)], j + a, centers, scales)
                        * weights.get(row + i);
                }
                for b in 0..nk {
                    self.right[(i, b)] =
                        normalize(matrix[(row + i, k + b)], k + b, centers, scales);
                }
            }
            general_mat_mul(
                F::one(),
                &self.left.slice(s![..nr, ..nj]).t(),
                &self.right.slice(s![..nr, ..nk]),
                F::one(),
                &mut self.block.slice_mut(s![..nj, ..nk]),
            );
        }
    }
}

impl<F, S> crate::WeightedColumnSumsInto<F> for ArrayBase<S, Ix2>
where
    F: Scalar + crate::execution::ParallelData + 'static,
    S: Data<Elem = F>,
{
    fn weighted_column_sums_into<W, O>(&self, weights: &W, out: &mut O) -> Result<(), Self::Error>
    where
        W: VectorView<F> + ?Sized,
        O: crate::VectorViewMut<F> + ?Sized,
    {
        crate::WeightedColumnSumsKernel::weighted_column_sums_normalized_into(
            self, weights, None, None, out,
        )
    }
}

impl<F, S> crate::WeightedColumnSumsKernel<F> for ArrayBase<S, Ix2>
where
    F: Scalar + crate::execution::ParallelData + 'static,
    S: Data<Elem = F>,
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
        O: crate::VectorViewMut<F> + ?Sized,
    {
        let matrix = self.view();
        crate::weighted_sums::dense_sums(
            (matrix.nrows(), matrix.ncols()),
            |i, j| matrix[(i, j)],
            weights,
            centers,
            scales,
            out,
        );
        Ok(())
    }
}
