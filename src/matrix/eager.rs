//! Dispatch explicit conversion by fitted metadata and storage capability.

use crate::execution::ParallelData;
use num_traits::Zero;

use crate::normalization::pipeline::{Combine, Stage};
use crate::{
    ColumnNormalizationParams, DenseNormalize, FittedRowNormalization, MaterializeDense,
    MatrixErrorType, MatrixRead, MatrixTraversal, MatrixWrite, NormalizationChainParams,
    NormalizationParams, RowNormalizationParams, Scalar, TraversalLayout,
};

pub trait CopyStage: Stage {
    type OwnedStage: Stage<Scalar = Self::Scalar, Kind = Self::Kind>;
    fn copy_stage(&self) -> Self::OwnedStage;
}

impl<F: Scalar, S: AsRef<[F]>> CopyStage for ColumnNormalizationParams<F, S> {
    type OwnedStage = ColumnNormalizationParams<F>;
    fn copy_stage(&self) -> Self::OwnedStage {
        self.copy_owned()
    }
}

impl<F: Scalar, S: AsRef<[F]>> CopyStage for FittedRowNormalization<RowNormalizationParams<F, S>> {
    type OwnedStage = FittedRowNormalization<RowNormalizationParams<F>>;
    fn copy_stage(&self) -> Self::OwnedStage {
        FittedRowNormalization::from_parts(self.recipe(), self.parameters().copy_owned())
    }
}

impl<A, B> CopyStage for NormalizationChainParams<A, B>
where
    A: CopyStage,
    B: CopyStage<Scalar = A::Scalar>,
    A::Kind: Combine<B::Kind>,
{
    type OwnedStage = NormalizationChainParams<A::OwnedStage, B::OwnedStage>;
    fn copy_stage(&self) -> Self::OwnedStage {
        NormalizationChainParams::from_parts(self.first().copy_stage(), self.next().copy_stage())
    }
}

pub trait Materialize<M: MatrixErrorType>: NormalizationParams {
    type Owned: NormalizationParams<Scalar = Self::Scalar>;
    fn copy_params(&self) -> Self::Owned;
    fn materialize<O: MatrixWrite<Self::Scalar> + ?Sized>(
        &self,
        data: &M,
        out: &mut O,
    ) -> Result<(), M::Error>;
}

impl<M: MaterializeDense<F>, F: Scalar, S: AsRef<[F]>> Materialize<M>
    for ColumnNormalizationParams<F, S>
{
    type Owned = ColumnNormalizationParams<F>;
    fn copy_params(&self) -> Self::Owned {
        self.copy_owned()
    }
    fn materialize<O: MatrixWrite<F> + ?Sized>(
        &self,
        data: &M,
        out: &mut O,
    ) -> Result<(), M::Error> {
        data.materialize_normalized_into(self.centers(), self.scales(), out)
    }
}

fn normalize_contiguous<'a, P: NormalizationParams>(
    params: &P,
    out: &mut (impl MatrixWrite<P::Scalar> + ?Sized),
    source: impl Fn(usize) -> Option<&'a [P::Scalar]>,
    rows_first: bool,
) -> bool
where
    P::Scalar: 'a,
{
    if out.nrows() == 0 || out.ncols() == 0 {
        return true;
    }
    let count = if rows_first { out.nrows() } else { out.ncols() };
    for outer in 0..count {
        let Some(lane) = out.contiguous_entries_mut(rows_first, outer) else {
            assert_eq!(outer, 0, "inconsistent writable lane support");
            return false;
        };
        params.normalize_lane(lane, source(outer), rows_first, outer);
    }
    true
}

fn normalize_in_place<P: NormalizationParams>(
    params: &P,
    data: &mut (impl MatrixRead<P::Scalar> + MatrixWrite<P::Scalar>),
) {
    let rows_first = data.write_rows_first().unwrap_or(false);
    if !normalize_contiguous(params, data, |_| None, rows_first) {
        crate::materialize::map_dense(data, |v, i, j| params.logical_entry(v, i, j));
    }
}

fn traverse<M, P, O>(data: &M, params: &P, out: &mut O) -> Result<(), M::Error>
where
    P: NormalizationParams,
    M: MatrixTraversal<P::Scalar>,
    O: MatrixWrite<P::Scalar> + ?Sized,
{
    if data.nrows() == 0 || data.ncols() == 0 {
        return Ok(());
    }
    if let Some(rows_first) = out.write_rows_first() {
        let source = |outer| data.contiguous_entries(rows_first, outer);
        if source(0).is_some()
            && normalize_contiguous(
                params,
                out,
                |outer| Some(source(outer).expect("inconsistent source lane support")),
                rows_first,
            )
        {
            return Ok(());
        }
    }
    if data.traversal_layout() != TraversalLayout::Full {
        // Implicit zeros undergo every stage. Replacing stored cells afterward
        // avoids subtracting backgrounds, which can lose signed zeros or NaNs.
        for j in 0..data.ncols() {
            for i in 0..data.nrows() {
                out.set(i, j, params.logical_entry(P::Scalar::zero(), i, j));
            }
        }
    }
    data.for_each_entry(0..data.nrows(), 0..data.ncols(), |i, j, value| {
        out.set(i, j, params.logical_entry(value, i, j));
    })
}

impl<M: MatrixTraversal<F>, F: Scalar + ParallelData, S: AsRef<[F]>> Materialize<M>
    for RowNormalizationParams<F, S>
{
    type Owned = RowNormalizationParams<F>;
    fn copy_params(&self) -> Self::Owned {
        self.copy_owned()
    }
    fn materialize<O: MatrixWrite<F> + ?Sized>(
        &self,
        data: &M,
        out: &mut O,
    ) -> Result<(), M::Error> {
        #[cfg(feature = "parallel")]
        let (centers, scales) = (self.centers(), self.scales());
        #[cfg(feature = "parallel")]
        if crate::materialize::parallel::copy_traversal(
            data,
            |v, i, _| crate::materialize::normalized(v, i, centers, scales),
            out,
        ) {
            return Ok(());
        }
        traverse(data, self, out)
    }
}

impl<M, A, B> Materialize<M> for NormalizationChainParams<A, B>
where
    Self: CopyStage,
    Self::Scalar: ParallelData,
    M: MatrixTraversal<Self::Scalar>,
{
    type Owned = <Self as CopyStage>::OwnedStage;
    fn copy_params(&self) -> Self::Owned {
        self.copy_stage()
    }
    fn materialize<O: MatrixWrite<Self::Scalar> + ?Sized>(
        &self,
        data: &M,
        out: &mut O,
    ) -> Result<(), M::Error> {
        #[cfg(feature = "parallel")]
        if crate::materialize::parallel::copy_traversal(data, self.shared_entry(), out) {
            return Ok(());
        }
        traverse(data, self, out)
    }
}

pub trait InPlace<M>: NormalizationParams {
    fn normalize(&self, data: &mut M);
}

impl<M: DenseNormalize<F>, F: Scalar, S: AsRef<[F]>> InPlace<M>
    for ColumnNormalizationParams<F, S>
{
    fn normalize(&self, data: &mut M) {
        data.normalize_in_place(self.centers(), self.scales());
    }
}

impl<M, F: Scalar + ParallelData, S: AsRef<[F]>> InPlace<M> for RowNormalizationParams<F, S>
where
    M: MatrixRead<F> + DenseNormalize<F>,
{
    fn normalize(&self, data: &mut M) {
        let (centers, scales) = (self.centers(), self.scales());
        if centers.is_none() && scales.is_none() {
            return;
        }
        #[cfg(feature = "parallel")]
        if crate::materialize::parallel::map(data, |v, i, _| {
            crate::materialize::normalized(v, i, centers, scales)
        }) {
            return;
        }
        normalize_in_place(self, data);
    }
}

impl<M, A, B> InPlace<M> for NormalizationChainParams<A, B>
where
    Self: Stage,
    Self::Scalar: ParallelData,
    M: MatrixRead<Self::Scalar> + DenseNormalize<Self::Scalar>,
{
    fn normalize(&self, data: &mut M) {
        #[cfg(feature = "parallel")]
        if crate::materialize::parallel::map(data, self.shared_entry()) {
            return;
        }
        normalize_in_place(self, data);
    }
}
