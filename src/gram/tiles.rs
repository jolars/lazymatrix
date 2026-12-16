use crate::{MatrixWrite, Scalar};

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

// Require thread-safe scalars and borrowed input only in builds that can
// dispatch work to Rayon. Weight views and destinations stay on the caller.
#[cfg(feature = "parallel")]
pub(crate) trait GramData: Send + Sync {}
#[cfg(feature = "parallel")]
impl<T: Send + Sync + ?Sized> GramData for T {}
#[cfg(not(feature = "parallel"))]
pub(crate) trait GramData {}
#[cfg(not(feature = "parallel"))]
impl<T: ?Sized> GramData for T {}

#[cfg(feature = "parallel")]
pub(crate) fn should_parallelize_dense(rows: usize, columns: usize) -> bool {
    // Small products rarely amortize weight packing and Rayon dispatch.
    rows.saturating_mul(columns).saturating_mul(columns) >= 2_000_000
}

#[cfg(feature = "parallel")]
pub(crate) fn parallel_tiles<F, W, S>(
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
    if blocks < 2 {
        return false;
    }
    let workers = rayon::current_num_threads().min(blocks.saturating_mul(blocks + 1) / 2);
    if workers < 2 {
        return false;
    }

    let weights: Vec<_> = (0..weights.len()).map(|row| weights.get(row)).collect();
    let mut workspaces: Vec<_> = std::iter::repeat_with(new_workspace)
        .take(workers)
        .collect();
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
            .for_each(|(workspace, &(j, k))| compute(workspace, &weights, j, k));
        for (workspace, (j, k)) in workspaces.iter().zip(batch.drain(..)) {
            write(workspace, j, k);
        }
    }
}
