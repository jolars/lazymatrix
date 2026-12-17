//! Parallel products whose selected output positions have independent dots.

use rayon::prelude::*;

#[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
use crate::{Scalar, execution::vector_workers, indexed_rows_kernels::Accumulator};

pub(crate) fn output_ranges<F: Send>(
    output: &mut [F],
    workers: usize,
    compute: impl Fn(usize, &mut [F]) + Sync,
) {
    let len = output.len().div_ceil(workers);
    output
        .par_chunks_mut(len)
        .enumerate()
        .for_each(|(chunk, output)| compute(chunk * len, output));
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
pub(crate) fn sparse_workers(outputs: usize, stored_len: impl Fn(usize) -> usize) -> Option<usize> {
    let work = (0..outputs).fold(0usize, |work, j| {
        // Each stored entry needs index filtering, coalescing and a gathered input.
        work.saturating_add(stored_len(j).saturating_mul(8).saturating_add(1))
    });
    vector_workers(work, outputs)
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
pub(crate) fn sparse_dots<F: Scalar + Send, E: Iterator<Item = (usize, F)>>(
    output: &mut [F],
    inner: usize,
    workers: usize,
    entries: impl Fn(usize) -> E + Sync,
    inner_index: impl Fn(usize) -> Option<usize> + Sync,
    input: impl Fn(usize) -> F + Sync,
    write: impl Fn(usize, F, &mut F) + Sync,
) {
    output_ranges(output, workers, |start, output| {
        let mut cells = Accumulator::new(inner);
        for (i, out) in output.iter_mut().enumerate() {
            let j = start + i;
            for (index, value) in entries(j) {
                if let Some(local) = inner_index(index) {
                    cells.add(local, value);
                }
            }
            let mut product = F::zero();
            cells.drain(|index, value| product = product + value * input(index));
            write(j, product, out);
        }
    });
}
