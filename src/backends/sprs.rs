//! Sparse operators for sprs CSC and CSR matrices, with checked borrowing.

mod csc;
mod csr;
mod gram;
mod stats;

pub use csc::SprsCsc;
pub use csr::SprsCsr;

use std::ops::Deref;

use sprs::{CsMatBase, SpIndex};

use crate::traits::{
    MatTransposeVec, MatTransposeVecInto, MatTransposeVecScaledInto, MatVec, MatVecInto,
    MatVecScaledInto, MatrixShape, Scalar, VectorView, VectorViewMut,
};

impl<F, I, IP, IS, DS, Iptr> crate::RowStats<F> for CsMatBase<F, I, IP, IS, DS, Iptr>
where
    F: Scalar + crate::execution::ParallelData,
    I: SpIndex,
    Iptr: SpIndex,
    IP: Deref<Target = [Iptr]>,
    IS: Deref<Target = [I]>,
    DS: Deref<Target = [F]>,
{
    fn row_normalization_stats(
        &self,
        spec: crate::RowNormalization,
    ) -> Result<crate::RowNormalizationStats<F>, Self::Error> {
        if self.is_csr() {
            let matrix = self.view();
            return Ok(crate::normalization::row::csr::fit(
                (matrix.rows(), matrix.cols()),
                spec,
                matrix.nnz(),
                |i| matrix.outer_view(i).unwrap().into_raw_storage(),
            ));
        }
        crate::normalization::row::traversal_stats(self, spec)
    }
}

impl<F, I, IP, IS, DS, Iptr> crate::RowNormalizationKernel<F> for CsMatBase<F, I, IP, IS, DS, Iptr>
where
    F: Scalar + crate::execution::ParallelData,
    I: SpIndex,
    Iptr: SpIndex,
    IP: Deref<Target = [Iptr]>,
    IS: Deref<Target = [I]>,
    DS: Deref<Target = [F]>,
{
    crate::row_normalization::sparse_products!();
}

macro_rules! row_normalization {
    ($wrapper:ident) => {
        impl<M: crate::RowStats<F>, F: Scalar> crate::RowStats<F> for $wrapper<M> {
            fn row_normalization_stats(
                &self,
                spec: crate::RowNormalization,
            ) -> Result<crate::RowNormalizationStats<F>, Self::Error> {
                self.as_inner().row_normalization_stats(spec)
            }
        }
        impl<M: crate::RowNormalizationKernel<F>, F: Scalar> crate::RowNormalizationKernel<F>
            for $wrapper<M>
        {
            fn row_normalized_matvec_into<
                X: VectorView<F> + ?Sized,
                Y: VectorViewMut<F> + ?Sized,
            >(
                &self,
                x: &X,
                centers: Option<&[F]>,
                scales: Option<&[F]>,
                out: &mut Y,
            ) -> Result<(), Self::Error> {
                self.as_inner()
                    .row_normalized_matvec_into(x, centers, scales, out)
            }
            fn row_normalized_transpose_into<
                X: VectorView<F> + ?Sized,
                Y: VectorViewMut<F> + ?Sized,
            >(
                &self,
                x: &X,
                centers: Option<&[F]>,
                scales: Option<&[F]>,
                out: &mut Y,
            ) -> Result<(), Self::Error> {
                self.as_inner()
                    .row_normalized_transpose_into(x, centers, scales, out)
            }
        }
    };
}
row_normalization!(SprsCsc);
row_normalization!(SprsCsr);

impl<F, I, IP, IS, DS, Iptr> crate::normalization::pipeline::Source<F>
    for CsMatBase<F, I, IP, IS, DS, Iptr>
where
    F: Scalar,
    I: SpIndex,
    Iptr: SpIndex,
    IP: Deref<Target = [Iptr]>,
    IS: Deref<Target = [I]>,
    DS: Deref<Target = [F]>,
{
    fn traversal_layout(&self) -> crate::normalization::pipeline::source::Layout {
        if self.is_csc() {
            crate::normalization::pipeline::source::Layout::SparseColumns
        } else {
            crate::normalization::pipeline::source::Layout::SparseRows
        }
    }

    #[cfg(feature = "parallel")]
    fn shared_traversal<'a>(
        &'a self,
    ) -> Option<impl crate::MatrixTraversal<F, Error = std::convert::Infallible> + Sync + 'a>
    where
        F: Send + Sync + 'a,
    {
        Some(self.view())
    }

    #[cfg(feature = "parallel")]
    fn traversal_lane_work(&self, lane: usize) -> usize {
        self.indptr().outer_inds_sz(lane).len()
    }

    fn for_each_entry(
        &self,
        rows: std::ops::Range<usize>,
        columns: std::ops::Range<usize>,
        visit: impl FnMut(usize, usize, F),
    ) -> Result<(), Self::Error> {
        crate::normalization::pipeline::sparse(
            self.rows(),
            self.cols(),
            rows,
            columns,
            self.is_csc(),
            |outer, f| {
                for (i, &value) in self.outer_view(outer).unwrap().iter() {
                    f(i, value);
                }
            },
            visit,
        );
        Ok(())
    }
}

macro_rules! pipeline_source {
    ($wrapper:ident) => {
        impl<M: crate::normalization::pipeline::Source<F>, F: Scalar>
            crate::normalization::pipeline::Source<F> for $wrapper<M>
        {
            fn traversal_layout(&self) -> crate::normalization::pipeline::source::Layout {
                self.as_inner().traversal_layout()
            }
            #[cfg(feature = "parallel")]
            fn shared_traversal<'a>(
                &'a self,
            ) -> Option<impl crate::MatrixTraversal<F, Error = std::convert::Infallible> + Sync + 'a>
            where
                F: Send + Sync + 'a,
            {
                self.as_inner().shared_traversal()
            }
            #[cfg(feature = "parallel")]
            fn traversal_lane_work(&self, lane: usize) -> usize {
                self.as_inner().traversal_lane_work(lane)
            }
            fn for_each_entry(
                &self,
                rows: std::ops::Range<usize>,
                columns: std::ops::Range<usize>,
                visit: impl FnMut(usize, usize, F),
            ) -> Result<(), Self::Error> {
                self.as_inner().for_each_entry(rows, columns, visit)
            }
        }
    };
}
pipeline_source!(SprsCsc);
pipeline_source!(SprsCsr);

macro_rules! batched_products {
    ($trait:ident, $product:ident, $configured:ident, $transpose:expr) => {
        impl<F, I, IP, IS, DS, Iptr> crate::$trait<F> for CsMatBase<F, I, IP, IS, DS, Iptr>
        where
            F: Scalar + crate::execution::ParallelData,
            I: SpIndex,
            Iptr: SpIndex,
            IP: Deref<Target = [Iptr]>,
            IS: Deref<Target = [I]>,
            DS: Deref<Target = [F]>,
        {
            fn $product<R, O>(&self, rhs: &R, out: &mut O) -> Result<(), Self::Error>
            where
                R: crate::MatrixRead<F> + ?Sized,
                O: crate::MatrixRead<F> + crate::MatrixWrite<F> + ?Sized,
            {
                self.$configured(rhs, out, &crate::Execution::default())
            }
            fn $configured<R, O>(
                &self,
                rhs: &R,
                out: &mut O,
                _execution: &crate::Execution,
            ) -> Result<(), Self::Error>
            where
                R: crate::MatrixRead<F> + ?Sized,
                O: crate::MatrixRead<F> + crate::MatrixWrite<F> + ?Sized,
            {
                crate::matmat::validate(self, rhs, out, $transpose);
                if rhs.ncols() == 0 || out.nrows() == 0 {
                    return Ok(());
                }
                #[cfg(feature = "parallel")]
                {
                    let pointers = self.indptr();
                    let first = pointers.index(0).index();
                    let storage = crate::sparse_batches::Compressed {
                        outer: self.outer_dims(),
                        offset: |j| pointers.index(j).index() - first,
                        indices: self.indices(),
                        values: self.data(),
                        index: SpIndex::index,
                    };
                    let scatter = self.is_csc() != $transpose;
                    if storage.try_product(rhs, out, scatter, _execution) {
                        return Ok(());
                    }
                }
                crate::matmat::zero(out);
                for (outer, entries) in self.outer_iterator().enumerate() {
                    for (inner, &value) in entries.iter() {
                        let (row, col) = if self.is_csr() {
                            (outer, inner)
                        } else {
                            (inner, outer)
                        };
                        let (destination, source) =
                            if $transpose { (col, row) } else { (row, col) };
                        for k in 0..rhs.ncols() {
                            out.set(
                                destination,
                                k,
                                out.get(destination, k) + value * rhs.get(source, k),
                            );
                        }
                    }
                }
                Ok(())
            }
        }
    };
}
batched_products!(MatMatInto, matmat_into, matmat_with_execution, false);
batched_products!(
    MatTransposeMatInto,
    mat_transpose_mat_into,
    mat_transpose_mat_with_execution,
    true
);

macro_rules! checked_batched_products {
    ($wrapper:ident, $trait:ident, $product:ident, $configured:ident, $normalized:ident) => {
        impl<M: crate::$trait<F>, F: Scalar> crate::$trait<F> for $wrapper<M> {
            fn $product<R, O>(&self, rhs: &R, out: &mut O) -> Result<(), Self::Error>
            where
                R: crate::MatrixRead<F> + ?Sized,
                O: crate::MatrixRead<F> + crate::MatrixWrite<F> + ?Sized,
            {
                self.as_inner().$product(rhs, out)
            }
            fn $configured<R, O>(
                &self,
                rhs: &R,
                out: &mut O,
                execution: &crate::Execution,
            ) -> Result<(), Self::Error>
            where
                R: crate::MatrixRead<F> + ?Sized,
                O: crate::MatrixRead<F> + crate::MatrixWrite<F> + ?Sized,
            {
                self.as_inner().$configured(rhs, out, execution)
            }
            fn $normalized<R, O>(
                &self,
                rhs: &R,
                centers: Option<&[F]>,
                scales: Option<&[F]>,
                out: &mut O,
            ) -> Result<(), Self::Error>
            where
                R: crate::MatrixRead<F> + ?Sized,
                O: crate::MatrixRead<F> + crate::MatrixWrite<F> + ?Sized,
            {
                self.as_inner().$normalized(rhs, centers, scales, out)
            }
        }
    };
}
checked_batched_products!(
    SprsCsc,
    MatMatInto,
    matmat_into,
    matmat_with_execution,
    matmat_normalized_into
);
checked_batched_products!(
    SprsCsr,
    MatMatInto,
    matmat_into,
    matmat_with_execution,
    matmat_normalized_into
);
checked_batched_products!(
    SprsCsc,
    MatTransposeMatInto,
    mat_transpose_mat_into,
    mat_transpose_mat_with_execution,
    mat_transpose_mat_normalized_into
);
checked_batched_products!(
    SprsCsr,
    MatTransposeMatInto,
    mat_transpose_mat_into,
    mat_transpose_mat_with_execution,
    mat_transpose_mat_normalized_into
);

impl<F, I, IP, IS, DS, Iptr> MatrixShape for CsMatBase<F, I, IP, IS, DS, Iptr>
where
    I: SpIndex,
    Iptr: SpIndex,
    IP: Deref<Target = [Iptr]>,
    IS: Deref<Target = [I]>,
    DS: Deref<Target = [F]>,
{
    fn nrows(&self) -> usize {
        self.rows()
    }

    fn ncols(&self) -> usize {
        self.cols()
    }
}

impl<F, I, IP, IS, DS, Iptr, X, Y> MatVecInto<X, Y> for CsMatBase<F, I, IP, IS, DS, Iptr>
where
    F: Scalar + crate::execution::ParallelData,
    I: SpIndex,
    Iptr: SpIndex,
    IP: Deref<Target = [Iptr]>,
    IS: Deref<Target = [I]>,
    DS: Deref<Target = [F]>,
    X: VectorView<F>,
    Y: VectorViewMut<F>,
{
    fn matvec_into(&self, x: &X, out: &mut Y) -> Result<(), Self::Error> {
        self.matvec_scaled_into(F::one(), x, F::zero(), out)
    }
}

impl<F, I, IP, IS, DS, Iptr, X, Y> MatVecScaledInto<X, Y, F> for CsMatBase<F, I, IP, IS, DS, Iptr>
where
    F: Scalar + crate::execution::ParallelData,
    I: SpIndex,
    Iptr: SpIndex,
    IP: Deref<Target = [Iptr]>,
    IS: Deref<Target = [I]>,
    DS: Deref<Target = [F]>,
    X: VectorView<F>,
    Y: VectorViewMut<F>,
{
    fn matvec_scaled_into(&self, alpha: F, x: &X, beta: F, out: &mut Y) -> Result<(), Self::Error> {
        assert_eq!(
            self.cols(),
            x.len(),
            "matvec_scaled_into: dimension mismatch"
        );
        assert_eq!(
            self.rows(),
            out.len(),
            "matvec_scaled_into: output dimension mismatch"
        );
        if alpha == F::zero() {
            for row in 0..out.len() {
                out.set(
                    row,
                    if beta == F::zero() {
                        F::zero()
                    } else {
                        beta * out.get(row)
                    },
                );
            }
            return Ok(());
        }
        if self.is_csr() {
            #[cfg(feature = "parallel")]
            if let (Some(input), Some(output)) =
                (x.contiguous_values(), out.contiguous_values_mut())
            {
                if let Some(workers) = crate::execution::vector_workers(self.nnz(), self.rows()) {
                    let pointers = self.indptr();
                    let indices = self.indices();
                    let values = self.data();
                    // Include each output in the cost so empty rows still get scheduled.
                    let cost = |j| pointers.index(j).index().saturating_add(j);
                    let write = |j, out: &mut F| {
                        let range = pointers.outer_inds_sz(j);
                        let product: F = values[range.clone()]
                            .iter()
                            .zip(&indices[range])
                            .map(|(&value, &col)| value * input[col.index()])
                            .sum();
                        *out = if beta == F::zero() {
                            alpha * product
                        } else {
                            alpha * product + beta * *out
                        };
                    };
                    crate::execution::for_each_weighted_output(output, 0, workers, &cost, &write);
                    return Ok(());
                }
            }
            for (row, values) in self.outer_iterator().enumerate() {
                let product: F = values.iter().map(|(col, &v)| v * x.get(col)).sum();
                out.set(
                    row,
                    if beta == F::zero() {
                        alpha * product
                    } else {
                        alpha * product + beta * out.get(row)
                    },
                );
            }
        } else {
            #[cfg(feature = "parallel")]
            if let (Some(input), Some(output)) =
                (x.contiguous_values(), out.contiguous_values_mut())
            {
                let pointers = self.indptr();
                let indices = self.indices();
                let values = self.data();
                if crate::sparse_scatter::try_product(
                    |j| pointers.index(j).index(),
                    |j| {
                        let range = pointers.outer_inds_sz(j);
                        indices[range.clone()]
                            .iter()
                            .map(|&i| i.index())
                            .zip(values[range].iter().copied())
                    },
                    alpha,
                    input,
                    beta,
                    output,
                    |coefficient| move |value| alpha * (value * coefficient),
                ) {
                    return Ok(());
                }
            }
            for row in 0..out.len() {
                out.set(
                    row,
                    if beta == F::zero() {
                        F::zero()
                    } else {
                        beta * out.get(row)
                    },
                );
            }
            for (col, values) in self.outer_iterator().enumerate() {
                let coefficient = x.get(col);
                for (row, &value) in values.iter() {
                    out.set(row, out.get(row) + alpha * (value * coefficient));
                }
            }
        }
        Ok(())
    }
}

impl<F, I, IP, IS, DS, Iptr, X, Y> MatTransposeVecInto<X, Y> for CsMatBase<F, I, IP, IS, DS, Iptr>
where
    F: Scalar + crate::execution::ParallelData,
    I: SpIndex,
    Iptr: SpIndex,
    IP: Deref<Target = [Iptr]>,
    IS: Deref<Target = [I]>,
    DS: Deref<Target = [F]>,
    X: VectorView<F>,
    Y: VectorViewMut<F>,
{
    fn mat_transpose_vec_into(&self, x: &X, out: &mut Y) -> Result<(), Self::Error> {
        self.mat_transpose_vec_scaled_into(F::one(), x, F::zero(), out)
    }
}

impl<F, I, IP, IS, DS, Iptr, X, Y> MatTransposeVecScaledInto<X, Y, F>
    for CsMatBase<F, I, IP, IS, DS, Iptr>
where
    F: Scalar + crate::execution::ParallelData,
    I: SpIndex,
    Iptr: SpIndex,
    IP: Deref<Target = [Iptr]>,
    IS: Deref<Target = [I]>,
    DS: Deref<Target = [F]>,
    X: VectorView<F>,
    Y: VectorViewMut<F>,
{
    fn mat_transpose_vec_scaled_into(
        &self,
        alpha: F,
        x: &X,
        beta: F,
        out: &mut Y,
    ) -> Result<(), Self::Error> {
        assert_eq!(
            self.rows(),
            x.len(),
            "mat_transpose_vec_scaled_into: dimension mismatch"
        );
        assert_eq!(
            self.cols(),
            out.len(),
            "mat_transpose_vec_scaled_into: output dimension mismatch"
        );
        self.transpose_view()
            .matvec_scaled_into(alpha, x, beta, out)?;
        Ok(())
    }
}

impl<F, I, IP, IS, DS, Iptr, V> MatVec<V> for CsMatBase<F, I, IP, IS, DS, Iptr>
where
    F: Scalar + crate::execution::ParallelData,
    I: SpIndex,
    Iptr: SpIndex,
    IP: Deref<Target = [Iptr]>,
    IS: Deref<Target = [I]>,
    DS: Deref<Target = [F]>,
    V: crate::VectorOwned<F, Owned = V> + VectorViewMut<F>,
{
    fn matvec(&self, x: &V) -> Result<V, Self::Error> {
        let mut out = V::owned_from_fn(self.rows(), |_| F::zero());
        self.matvec_into(x, &mut out)?;
        Ok(out)
    }
}

impl<F, I, IP, IS, DS, Iptr, V> MatTransposeVec<V> for CsMatBase<F, I, IP, IS, DS, Iptr>
where
    F: Scalar + crate::execution::ParallelData,
    I: SpIndex,
    Iptr: SpIndex,
    IP: Deref<Target = [Iptr]>,
    IS: Deref<Target = [I]>,
    DS: Deref<Target = [F]>,
    V: crate::VectorOwned<F, Owned = V> + VectorViewMut<F>,
{
    fn mat_transpose_vec(&self, x: &V) -> Result<V, Self::Error> {
        let mut out = V::owned_from_fn(self.cols(), |_| F::zero());
        self.mat_transpose_vec_into(x, &mut out)?;
        Ok(out)
    }
}

impl<F, I, IP, IS, DS, Iptr> crate::MatrixErrorType for CsMatBase<F, I, IP, IS, DS, Iptr>
where
    I: SpIndex,
    Iptr: SpIndex,
    IP: Deref<Target = [Iptr]>,
    IS: Deref<Target = [I]>,
    DS: Deref<Target = [F]>,
{
    type Error = std::convert::Infallible;
}

impl<F, I, IP, IS, DS, Iptr> crate::MaterializeDense<F> for CsMatBase<F, I, IP, IS, DS, Iptr>
where
    F: Scalar + crate::execution::ParallelData,
    I: SpIndex,
    Iptr: SpIndex,
    IP: Deref<Target = [Iptr]>,
    IS: Deref<Target = [I]>,
    DS: Deref<Target = [F]>,
{
    fn materialize_normalized_into<O: crate::MatrixWrite<F> + ?Sized>(
        &self,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
    ) -> Result<(), Self::Error> {
        let view = self.view();
        crate::materialize::sparse(
            &view,
            view.is_csc(),
            true,
            centers,
            scales,
            out,
            |outer, visit| {
                for (index, &value) in view
                    .outer_view(outer)
                    .expect("in-bounds outer index")
                    .iter()
                {
                    visit(index, value);
                }
            },
        );
        Ok(())
    }
}

impl<F, I, IP, IS, DS, Iptr> crate::SubmatrixKernel<F> for CsMatBase<F, I, IP, IS, DS, Iptr>
where
    F: Scalar + crate::execution::ParallelData,
    I: SpIndex,
    Iptr: SpIndex,
    IP: Deref<Target = [Iptr]>,
    IS: Deref<Target = [I]>,
    DS: Deref<Target = [F]>,
{
    crate::submatrix_weighted::in_memory_gram!(self, self.view());

    fn submatrix_matvec_into<
        X: crate::VectorView<F> + ?Sized,
        Y: crate::VectorViewMut<F> + ?Sized,
    >(
        &self,
        rows: std::ops::Range<usize>,
        columns: std::ops::Range<usize>,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        alpha: F,
        x: &X,
        beta: F,
        out: &mut Y,
    ) -> Result<(), Self::Error> {
        let data = self.view();
        crate::submatrix_kernels::sparse_product(
            self,
            rows,
            columns,
            self.is_csc(),
            |outer| {
                let (indices, values) = data.outer_view(outer).unwrap().into_raw_storage();
                indices
                    .iter()
                    .map(|i| i.index())
                    .zip(values.iter().copied())
            },
            centers,
            scales,
            false,
            alpha,
            x,
            beta,
            out,
        );
        Ok(())
    }
    fn submatrix_transpose_into<
        X: crate::VectorView<F> + ?Sized,
        Y: crate::VectorViewMut<F> + ?Sized,
    >(
        &self,
        rows: std::ops::Range<usize>,
        columns: std::ops::Range<usize>,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        alpha: F,
        x: &X,
        beta: F,
        out: &mut Y,
    ) -> Result<(), Self::Error> {
        let data = self.view();
        crate::submatrix_kernels::sparse_product(
            self,
            rows,
            columns,
            self.is_csc(),
            |outer| {
                let (indices, values) = data.outer_view(outer).unwrap().into_raw_storage();
                indices
                    .iter()
                    .map(|i| i.index())
                    .zip(values.iter().copied())
            },
            centers,
            scales,
            true,
            alpha,
            x,
            beta,
            out,
        );
        Ok(())
    }
    fn materialize_submatrix_into<O: crate::MatrixWrite<F> + ?Sized>(
        &self,
        rows: std::ops::Range<usize>,
        columns: std::ops::Range<usize>,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
    ) -> Result<(), Self::Error> {
        crate::submatrix_kernels::sparse_materialize(
            self,
            rows,
            columns,
            self.is_csc(),
            |outer, f| {
                let vector = self.outer_view(outer).unwrap();
                for (i, &v) in vector.iter() {
                    f(i, v);
                }
            },
            centers,
            scales,
            out,
        );
        Ok(())
    }
}

impl<F, I, IP, IS, DS, Iptr> crate::IndexedRowSource<F> for CsMatBase<F, I, IP, IS, DS, Iptr>
where
    F: Scalar,
    I: SpIndex,
    Iptr: SpIndex,
    IP: Deref<Target = [Iptr]>,
    IS: Deref<Target = [I]>,
    DS: Deref<Target = [F]>,
{
    fn for_each_indexed_entry(
        &self,
        rows: &[usize],
        visit: impl FnMut(usize, usize, F),
    ) -> Result<(), Self::Error> {
        crate::indexed_rows_kernels::sparse(
            rows,
            self.cols(),
            self.is_csc(),
            |outer, f| {
                for (i, &value) in self.outer_view(outer).unwrap().iter() {
                    f(i, value);
                }
            },
            visit,
        );
        Ok(())
    }

    #[cfg(feature = "parallel")]
    fn shared_indexed_source<'a>(
        &'a self,
    ) -> Option<impl crate::IndexedRowSource<F, Error = std::convert::Infallible> + Sync + 'a>
    where
        F: Send + Sync + 'a,
    {
        self.is_csr().then(|| self.view())
    }

    #[cfg(feature = "parallel")]
    fn shared_indexed_columns<'a>(&'a self) -> Option<impl crate::RawColumns<F> + Sync + 'a>
    where
        F: Send + Sync + 'a,
    {
        SprsCsc::try_new(self.view()).ok()
    }

    #[cfg(feature = "parallel")]
    fn indexed_row_work(&self, row: usize) -> usize {
        self.indptr().outer_inds_sz(row).len()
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
        debug_assert!(centers.is_none() && scales.is_none());
        let data = self.view();
        crate::indexed_rows_kernels::parallel_sparse(
            rows,
            transpose,
            data.is_csc(),
            x,
            out,
            |outer| {
                let (indices, values) = data.outer_view(outer).unwrap().into_raw_storage();
                indices
                    .iter()
                    .map(|i| i.index())
                    .zip(values.iter().copied())
            },
        )
    }
}

macro_rules! indexed_source {
    ($wrapper:ident) => {
        impl<M: crate::IndexedRowSource<F>, F: Scalar> crate::IndexedRowSource<F> for $wrapper<M> {
            fn for_each_indexed_entry(
                &self,
                rows: &[usize],
                visit: impl FnMut(usize, usize, F),
            ) -> Result<(), Self::Error> {
                self.as_inner().for_each_indexed_entry(rows, visit)
            }

            #[cfg(feature = "parallel")]
            fn shared_indexed_source<'a>(
                &'a self,
            ) -> Option<impl crate::IndexedRowSource<F, Error = std::convert::Infallible> + Sync + 'a>
            where
                F: Send + Sync + 'a,
            {
                self.as_inner().shared_indexed_source()
            }

            #[cfg(feature = "parallel")]
            fn shared_indexed_columns<'a>(&'a self) -> Option<impl crate::RawColumns<F> + Sync + 'a>
            where
                F: Send + Sync + 'a,
            {
                self.as_inner().shared_indexed_columns()
            }

            #[cfg(feature = "parallel")]
            fn indexed_row_work(&self, row: usize) -> usize {
                self.as_inner().indexed_row_work(row)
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
                self.as_inner()
                    .try_parallel_indexed_product(rows, transpose, x, out, centers, scales)
            }
        }
    };
}
indexed_source!(SprsCsc);
indexed_source!(SprsCsr);
