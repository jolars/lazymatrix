use super::{faer, faer_traits};
use crate::gram::{
    GramData, TILE, dense_gram_direct, dense_is_finite, normalize, upper_tiles, validate,
    write_tile,
};
use crate::{
    MatrixShape, MatrixWrite, Scalar, VectorView, VectorViewMut, WeightedColumnSumsInto,
    WeightedColumnSumsKernel, WeightedGramInto, WeightedGramKernel,
};
use faer::linalg::matmul::matmul;
use faer::prelude::Reborrow;
#[cfg(feature = "parallel")]
use faer::prelude::ReborrowMut;
use faer::sparse::{
    SparseColMat, SparseColMatMut, SparseColMatRef, SparseRowMat, SparseRowMatMut, SparseRowMatRef,
};
use faer::{Accum, Mat, MatMut, MatRef, Par};

impl<F> MatrixShape for MatMut<'_, F> {
    fn nrows(&self) -> usize {
        MatMut::nrows(self)
    }
    fn ncols(&self) -> usize {
        MatMut::ncols(self)
    }
}
fn writable_lane<F>(view: MatMut<'_, F>, rows_first: bool, outer: usize) -> Option<&mut [F]> {
    let view = if rows_first {
        view.transpose_mut()
    } else {
        view
    };
    view.col_mut(outer)
        .try_as_col_major_mut()
        .map(|col| col.as_slice_mut())
}

impl<F: Scalar> MatrixWrite<F> for Mat<F> {
    fn set(&mut self, row: usize, column: usize, value: F) {
        self[(row, column)] = value;
    }

    fn write_rows_first(&self) -> Option<bool> {
        Some(false)
    }

    fn contiguous_entries_mut(&mut self, rows_first: bool, outer: usize) -> Option<&mut [F]> {
        writable_lane(self.as_mut().as_dyn_stride_mut(), rows_first, outer)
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
        self.as_mut().try_parallel_lanes(rows_first, visit)
    }
}
impl<F: Scalar> MatrixWrite<F> for MatMut<'_, F> {
    fn set(&mut self, row: usize, column: usize, value: F) {
        self[(row, column)] = value;
    }

    fn write_rows_first(&self) -> Option<bool> {
        Some(self.col_stride().unsigned_abs() < self.row_stride().unsigned_abs())
    }

    fn contiguous_entries_mut(&mut self, rows_first: bool, outer: usize) -> Option<&mut [F]> {
        writable_lane(self.as_mut().as_dyn_stride_mut(), rows_first, outer)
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
        use rayon::prelude::*;

        let Some(workers) = crate::materialize::parallel::lane_workers(self, rows_first) else {
            return false;
        };
        let data = self.rb_mut();
        let data = if rows_first {
            data.transpose_mut()
        } else {
            data
        };
        let width = data.ncols().div_ceil(workers);
        data.par_col_iter_mut()
            .with_min_len(width)
            .enumerate()
            .for_each(|(i, mut lane)| {
                visit(i, &mut lane);
            });
        true
    }
}

fn dense_gram<F, W, O>(
    matrix: MatRef<'_, F>,
    weights: &W,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &mut O,
    _execution: &crate::Execution,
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

    #[cfg(feature = "parallel")]
    if crate::gram::should_parallelize_dense(n, p)
        && crate::gram::parallel_tiles(
            _execution,
            p,
            weights,
            || GramTile::new(n, p),
            |workspace, weights, j, k| workspace.compute(matrix, weights, centers, scales, j, k),
            |workspace, j, k| write_tile(p, j, k, out, |a, b| workspace.block[(a, b)]),
        )
    {
        return;
    }

    if centers.is_none() && scales.is_none() && matrix.row_stride() == 1 && p > TILE {
        raw_column_major_gram(matrix, weights, out);
        return;
    }

    let mut workspace = GramTile::new(n, p);
    for (j, k) in upper_tiles(p) {
        workspace.compute(matrix, weights, centers, scales, j, k);
        write_tile(p, j, k, out, |a, b| workspace.block[(a, b)]);
    }
}

const GRAM_TILE_ROWS: usize = 256;

// Without a normalization transform we can borrow the right operand directly.
// Accumulate several adjacent tiles at once to reuse each weighted left panel.
fn raw_column_major_gram<F, W, O>(matrix: MatRef<'_, F>, weights: &W, out: &mut O)
where
    F: Scalar + faer_traits::ComplexField,
    W: VectorView<F> + ?Sized,
    O: MatrixWrite<F> + ?Sized,
{
    const WIDTH: usize = 8 * TILE;
    let (n, p) = (matrix.nrows(), matrix.ncols());
    let mut left = Mat::zeros(n.min(GRAM_TILE_ROWS), TILE);
    let mut block = Mat::zeros(TILE, p.min(WIDTH));
    for j in (0..p).step_by(TILE) {
        let nj = (p - j).min(TILE);
        for k in (j..p).step_by(WIDTH) {
            let nk = (p - k).min(WIDTH);
            for row in (0..n).step_by(GRAM_TILE_ROWS) {
                let nr = (n - row).min(GRAM_TILE_ROWS);
                for a in 0..nj {
                    for i in 0..nr {
                        left[(i, a)] = matrix[(row + i, j + a)] * weights.get(row + i);
                    }
                }
                matmul(
                    block.as_mut().submatrix_mut(0, 0, nj, nk),
                    if row == 0 { Accum::Replace } else { Accum::Add },
                    left.as_ref().submatrix(0, 0, nr, nj).transpose(),
                    matrix.submatrix(row, k, nr, nk),
                    F::one(),
                    Par::Seq,
                );
            }
            for offset in (0..nk).step_by(TILE) {
                write_tile(p, j, k + offset, out, |a, b| block[(a, offset + b)]);
            }
        }
    }
}

// Bounded panels allow native GEMM without retaining a normalized design.
struct GramTile<F> {
    left: Mat<F>,
    right: Mat<F>,
    block: Mat<F>,
}

impl<F: Scalar + faer_traits::ComplexField> GramTile<F> {
    fn new(rows: usize, columns: usize) -> Self {
        let rows = rows.min(GRAM_TILE_ROWS);
        let columns = columns.min(TILE);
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
        let nj = (p - j).min(TILE);
        let nk = (p - k).min(TILE);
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
}

macro_rules! impl_dense_weighted_products {
    ($matrix:ty) => {
        impl<F: Scalar + faer_traits::ComplexField> WeightedGramInto<F> for $matrix {
            crate::gram::raw_gram!();
        }

        impl<F: Scalar + faer_traits::ComplexField> WeightedGramKernel<F> for $matrix {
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
                dense_gram(self.as_ref(), weights, centers, scales, out, execution);
                Ok(())
            }
        }

        impl<F: Scalar + crate::execution::ParallelData> WeightedColumnSumsInto<F> for $matrix {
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

        impl<F: Scalar + crate::execution::ParallelData> WeightedColumnSumsKernel<F> for $matrix {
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
                let matrix = self.as_ref();
                crate::weighted_sums::dense_sums(&matrix, weights, centers, scales, out);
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
            F: Scalar + GramData,
        {
            crate::gram::raw_gram!();
        }

        impl<F> WeightedGramKernel<F> for $matrix
        where
            F: Scalar + GramData,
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

        impl<F> WeightedColumnSumsInto<F> for $matrix
        where
            F: Scalar + crate::execution::ParallelData,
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
                crate::weighted_sums::sparse_sums(&self.rb(), weights, centers, scales, out);
                Ok(())
            }
        }
    };
}

impl_sparse_weighted_products!(SparseColMat<usize, F>);
impl_sparse_weighted_products!(SparseColMatRef<'_, usize, F>);
impl_sparse_weighted_products!(SparseColMatMut<'_, usize, F>);

macro_rules! impl_csr_gram {
    ($matrix:ty) => {
        impl<F: Scalar + GramData> WeightedGramInto<F> for $matrix {
            crate::gram::raw_gram!();
        }

        impl<F: Scalar + GramData> WeightedGramKernel<F> for $matrix {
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
                crate::gram::sparse_row_gram(&self.rb(), weights, centers, scales, out, execution);
                Ok(())
            }
        }
    };
}

impl_csr_gram!(SparseRowMat<usize, F>);
impl_csr_gram!(SparseRowMatRef<'_, usize, F>);
impl_csr_gram!(SparseRowMatMut<'_, usize, F>);
