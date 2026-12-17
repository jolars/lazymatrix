//! Bounded batched products over compressed sparse storage.

use std::{mem::size_of, ops::Range};

use rayon::prelude::*;

use crate::{Execution, MatrixRead, MatrixWrite, Scalar};

const SCRATCH_BYTES: usize = 8 * 1024 * 1024;
const WORK_PER_TASK: usize = 256 * 1024;

pub(crate) struct Compressed<'a, F, I, P, C> {
    pub outer: usize,
    pub offset: P,
    pub indices: &'a [I],
    pub values: &'a [F],
    pub index: C,
}

impl<F, I, P, C> Compressed<'_, F, I, P, C>
where
    F: Scalar + Send + Sync,
    I: Copy + Sync,
    P: Fn(usize) -> usize + Sync,
    C: Fn(I) -> usize + Sync,
{
    pub(crate) fn try_product(
        &self,
        rhs: &(impl MatrixRead<F> + ?Sized),
        out: &mut (impl MatrixWrite<F> + ?Sized),
        scatter: bool,
        execution: &Execution,
    ) -> bool {
        let (depth, rows, responses) = (rhs.nrows(), out.nrows(), rhs.ncols());
        if rows == 0
            || depth == 0
            || responses < 8
            || execution.is_serial()
            || crate::execution::serial_requested()
        {
            return false;
        }
        let entries = (self.offset)(self.outer) - (self.offset)(0);
        let work = entries.saturating_mul(responses);
        if work < 2 * WORK_PER_TASK {
            return false;
        }
        let workers = (work / WORK_PER_TASK)
            .min(rayon::current_num_threads())
            .min(8);
        if workers < 2 {
            return false;
        }
        let slots = SCRATCH_BYTES / size_of::<F>().max(1);
        let width_limit = slots / depth.saturating_add(rows);
        if scatter {
            // Different response panels can scatter into independent outputs.
            let min_width = if responses < 16 { 4 } else { 8 };
            let workers = workers
                .min(responses / min_width)
                .min(width_limit / min_width);
            if workers < 2 {
                return false;
            }
            let width = responses
                .div_ceil(workers)
                .min(16)
                .min(width_limit / workers);
            self.response_panels(rhs, out, width, workers);
        } else {
            // Each worker owns complete output rows and shares the packed RHS.
            let width = width_limit.min(responses).min(64);
            let workers = workers.min(self.outer);
            if workers < 2 || width < 8 {
                return false;
            }
            let mut input = vec![F::zero(); depth * width];
            let mut output = vec![F::zero(); rows * width];
            for start in (0..responses).step_by(width) {
                let count = width.min(responses - start);
                let input = &mut input[..depth * count];
                let output = &mut output[..rows * count];
                pack(rhs, start, count, input);
                self.gather(input, output, 0, count, workers);
                write(out, start, count, output);
            }
        }
        true
    }

    fn gather(&self, input: &[F], output: &mut [F], first: usize, width: usize, workers: usize) {
        let last = first + output.len() / width;
        if workers > 1 && last - first > 1 {
            let middle = self.split(first..last, workers);
            let (left, right) = output.split_at_mut((middle - first) * width);
            rayon::join(
                || self.gather(input, left, first, width, workers / 2),
                || self.gather(input, right, middle, width, workers - workers / 2),
            );
            return;
        }

        for (outer, sums) in (first..last).zip(output.chunks_exact_mut(width)) {
            sums.fill(F::zero());
            for (inner, value) in self.entries(outer) {
                accumulate(sums, &input[inner * width..][..width], value);
            }
        }
    }

    fn response_panels(
        &self,
        rhs: &(impl MatrixRead<F> + ?Sized),
        out: &mut (impl MatrixWrite<F> + ?Sized),
        panel_width: usize,
        workers: usize,
    ) {
        let width = panel_width * workers;
        let mut panels: Vec<_> = (0..workers)
            .map(|_| {
                (
                    vec![F::zero(); rhs.nrows() * panel_width],
                    vec![F::zero(); out.nrows() * panel_width],
                )
            })
            .collect();
        for start in (0..rhs.ncols()).step_by(width) {
            let count = width.min(rhs.ncols() - start);
            let panels = &mut panels[..count.div_ceil(panel_width)];
            for (i, (input, _)) in panels.iter_mut().enumerate() {
                let offset = i * panel_width;
                pack(rhs, start + offset, panel_width.min(count - offset), input);
            }
            panels
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, (input, output))| {
                    let width = panel_width.min(count - i * panel_width);
                    output.fill(F::zero());
                    self.scatter(input, output, width);
                });
            for (i, (_, output)) in panels.iter().enumerate() {
                let offset = i * panel_width;
                write(out, start + offset, panel_width.min(count - offset), output);
            }
        }
    }

    fn scatter(&self, input: &[F], output: &mut [F], width: usize) {
        for j in 0..self.outer {
            let coefficients = &input[j * width..][..width];
            for (inner, value) in self.entries(j) {
                accumulate(&mut output[inner * width..][..width], coefficients, value);
            }
        }
    }

    fn split(&self, range: Range<usize>, workers: usize) -> usize {
        let first = (self.offset)(range.start);
        let entries = (self.offset)(range.end) - first;
        let work = entries.saturating_add(range.len());
        let target = work / workers * (workers / 2);
        let mut lo = range.start + 1;
        let mut hi = range.end - 1;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let cost = ((self.offset)(mid) - first).saturating_add(mid - range.start);
            if cost < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    fn entries(&self, outer: usize) -> impl Iterator<Item = (usize, F)> + '_ {
        let range = (self.offset)(outer)..(self.offset)(outer + 1);
        self.indices[range.clone()]
            .iter()
            .copied()
            .map(&self.index)
            .zip(self.values[range].iter().copied())
    }
}

fn accumulate<F: Scalar>(sums: &mut [F], coefficients: &[F], value: F) {
    for (sum, &coefficient) in sums.iter_mut().zip(coefficients) {
        *sum = *sum + value * coefficient;
    }
}

fn pack<F: Scalar>(
    rhs: &(impl MatrixRead<F> + ?Sized),
    start: usize,
    width: usize,
    input: &mut [F],
) {
    for i in 0..rhs.nrows() {
        for k in 0..width {
            input[i * width + k] = rhs.get(i, start + k);
        }
    }
}

fn write<F: Scalar>(
    out: &mut (impl MatrixWrite<F> + ?Sized),
    start: usize,
    width: usize,
    output: &[F],
) {
    for i in 0..out.nrows() {
        for k in 0..width {
            out.set(i, start + k, output[i * width + k]);
        }
    }
}
