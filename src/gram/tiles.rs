use crate::{MatrixWrite, Scalar};

// All in-memory backends implement one normalized kernel. Raw calls pass
// identity parameters, and unconfigured calls use automatic execution.
#[cfg(any(
    feature = "ndarray_all",
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "sprs_all"
))]
macro_rules! raw_gram {
    () => {
        fn weighted_gram_into<W, O>(&self, weights: &W, out: &mut O) -> Result<(), Self::Error>
        where
            W: crate::VectorView<F> + ?Sized,
            O: crate::MatrixWrite<F> + ?Sized,
        {
            self.weighted_gram_normalized_into(weights, None, None, out)
        }

        fn weighted_gram_with_execution<W, O>(
            &self,
            weights: &W,
            out: &mut O,
            execution: &crate::Execution,
        ) -> Result<(), Self::Error>
        where
            W: crate::VectorView<F> + ?Sized,
            O: crate::MatrixWrite<F> + ?Sized,
        {
            self.weighted_gram_normalized_with_execution(weights, None, None, out, execution)
        }
    };
}
#[cfg(any(
    feature = "ndarray_all",
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "sprs_all"
))]
pub(crate) use raw_gram;

#[cfg(any(
    feature = "ndarray_all",
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "sprs_all"
))]
macro_rules! default_gram_kernel {
    () => {
        fn weighted_gram_normalized_into<W, O>(
            &self,
            weights: &W,
            centers: Option<&[F]>,
            scales: Option<&[F]>,
            out: &mut O,
        ) -> Result<(), Self::Error>
        where
            W: crate::VectorView<F> + ?Sized,
            O: crate::MatrixWrite<F> + ?Sized,
        {
            self.weighted_gram_normalized_with_execution(
                weights,
                centers,
                scales,
                out,
                &crate::Execution::default(),
            )
        }
    };
}
#[cfg(any(
    feature = "ndarray_all",
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "sprs_all"
))]
pub(crate) use default_gram_kernel;

pub(crate) const TILE: usize = 32;

pub(crate) fn upper_tiles(columns: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..columns)
        .step_by(TILE)
        .flat_map(move |j| (j..columns).step_by(TILE).map(move |k| (j, k)))
}

pub(crate) fn write_tile<F: Scalar, O: MatrixWrite<F> + ?Sized>(
    columns: usize,
    j: usize,
    k: usize,
    out: &mut O,
    mut value: impl FnMut(usize, usize) -> F,
) {
    for a in 0..(columns - j).min(TILE) {
        let start = if j == k { a } else { 0 };
        for b in start..(columns - k).min(TILE) {
            let value = value(a, b);
            out.set(j + a, k + b, value);
            if j + a != k + b {
                out.set(k + b, j + a, value);
            }
        }
    }
}

#[cfg(any(
    feature = "ndarray_all",
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "sprs_all"
))]
pub(crate) use crate::execution::ParallelData as GramData;

#[cfg(feature = "parallel")]
pub(crate) fn should_parallelize_dense(rows: usize, columns: usize) -> bool {
    // Small products rarely amortize weight packing and Rayon dispatch.
    dense_work(rows, columns) >= 1_500_000
}

#[cfg(feature = "parallel")]
fn dense_work(rows: usize, columns: usize) -> usize {
    rows.saturating_mul(columns).saturating_mul(columns)
}

#[cfg(feature = "parallel")]
pub(crate) fn parallel_tiles<F, W, S>(
    execution: &crate::Execution,
    columns: usize,
    weights: &W,
    new_workspace: impl FnMut() -> S,
    compute: impl Fn(&mut S, &[F], usize, usize) + Sync,
    mut write: impl FnMut(&S, usize, usize),
) -> bool
where
    F: Scalar + Sync,
    W: crate::VectorView<F> + ?Sized,
    S: Send,
{
    use rayon::prelude::*;

    let blocks = columns.div_ceil(TILE);
    if execution.is_serial() || crate::execution::serial_requested() || blocks < 2 {
        return false;
    }
    // At the crossover, extra workspaces and short edge tiles can cost
    // more than spreading the full-sized tiles over additional workers.
    let limit = if dense_work(weights.len(), columns) < 2_000_000 {
        4
    } else {
        8
    };
    let workers = rayon::current_num_threads()
        .min(limit)
        .min(blocks.saturating_mul(blocks + 1) / 2);
    if workers < 2 {
        return false;
    }

    let weights: Vec<_> = (0..weights.len()).map(|row| weights.get(row)).collect();
    let mut workspaces: Vec<_> = std::iter::repeat_with(new_workspace)
        .take(workers)
        .collect();
    let _simd = execution.simd().enter();
    let simd = crate::Simd::current();
    let mut tiles = upper_tiles(columns);
    let mut batch = Vec::with_capacity(workers);
    loop {
        batch.extend(tiles.by_ref().take(workers));
        if batch.is_empty() {
            return true;
        }
        workspaces
            .par_iter_mut()
            .zip(batch.par_iter())
            .for_each(|(workspace, &(j, k))| {
                let _simd = simd.enter();
                compute(workspace, &weights, j, k)
            });
        for (workspace, (j, k)) in workspaces.iter().zip(batch.drain(..)) {
            write(workspace, j, k);
        }
    }
}
