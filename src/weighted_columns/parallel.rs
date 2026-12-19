use rayon::prelude::*;

use crate::Scalar;

const MIN_WORK: usize = 128 * 1024;

pub(crate) fn eligible(rows: usize, cols: usize) -> bool {
    cols > 1 && rows.saturating_mul(cols) >= MIN_WORK && !crate::execution::serial_requested()
}

pub(crate) fn workers(work: usize, cols: usize) -> Option<usize> {
    if work < MIN_WORK {
        return None;
    }
    let count = rayon::current_num_threads()
        .min(cols)
        .min(work.div_ceil(MIN_WORK / 2));
    (count > 1).then_some(count)
}

pub(crate) struct Tasks<F, T> {
    jobs: Vec<Job<F, T>>,
}

struct Job<F, T> {
    column: Vec<F>,
    totals: Vec<T>,
}

impl<F, T> Tasks<F, T> {
    pub(crate) const fn new() -> Self {
        Self { jobs: Vec::new() }
    }
}

impl<F: Scalar + Send, T: Send> Tasks<F, T> {
    pub(crate) fn reduce(
        &mut self,
        workers: usize,
        boundary: impl Fn(usize) -> usize + Sync,
        compute: impl Fn(usize, &mut Vec<F>) -> T + Sync,
        mut write: impl FnMut(usize, T),
    ) {
        if self.jobs.len() < workers {
            self.jobs.resize_with(workers, || Job {
                column: Vec::new(),
                totals: Vec::new(),
            });
        }
        let jobs = &mut self.jobs[..workers];
        let simd = crate::Simd::current();
        jobs.par_iter_mut().enumerate().for_each(|(job, scratch)| {
            let _simd = simd.enter();
            scratch.totals.clear();
            scratch.totals.extend(
                (boundary(job)..boundary(job + 1)).map(|j| compute(j, &mut scratch.column)),
            );
        });
        for (index, value) in jobs
            .iter_mut()
            .flat_map(|job| job.totals.drain(..))
            .enumerate()
        {
            write(index, value);
        }
    }
}

pub(crate) fn boundary(cost: &[usize], workers: usize, job: usize) -> usize {
    if job == 0 {
        return 0;
    }
    let cols = cost.len() - 1;
    if job == workers {
        return cols;
    }
    let target = cost[cols] / workers * job;
    cost.partition_point(|&work| work < target)
}
