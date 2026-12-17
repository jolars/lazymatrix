//! Sweep dispatch boundaries with warmed, interleaved timing samples.

use std::{
    hint::black_box,
    time::{Duration, Instant},
};

use lazymatrix::{
    DotSlice, ElemDivAssign, Execution, LazyMatrix, MatMat, MatMatInto, MatTransposeMatInto,
    MatTransposeVecInto, MatVecInto, MatrixShape, ScaledSubSlice, SubScalarAssign, SumEntries,
    WeightedGramInto, WithIntercept,
};
use rayon::{ThreadPool, ThreadPoolBuilder, prelude::*};

#[path = "../tests/common/backend_aliases.rs"]
mod backend_aliases;
#[path = "../examples/common/multiresponse.rs"]
mod multiresponse;
use backend_aliases::{faer, nalgebra, ndarray, sprs};
use ndarray::{Array2, ShapeBuilder};

struct Sweep {
    filter: String,
    pools: Vec<ThreadPool>,
}

impl Sweep {
    fn matches(&self, name: &str) -> bool {
        name.contains(&self.filter)
    }

    fn measure(
        &self,
        name: &str,
        nested: bool,
        mut run: impl FnMut(&Execution, usize) -> f64 + Send,
    ) {
        if !self.matches(name) {
            return;
        }
        let serial = Execution::serial();
        let auto = Execution::default();
        let expected = run(&serial, 1);
        assert!(expected.is_finite(), "{name}");
        let mut policies = vec![(1, &serial, false)];
        policies.extend(
            self.pools
                .iter()
                .map(|pool| (pool.current_num_threads(), &auto, false)),
        );
        if nested {
            policies.extend([&serial, &auto].map(|policy| {
                (
                    self.pools.last().unwrap().current_num_threads(),
                    policy,
                    true,
                )
            }));
        }
        for sample in 0..7 {
            for index in 0..policies.len() {
                let (workers, policy, nested) = policies[(index + sample) % policies.len()];
                let calls = if nested { workers } else { 1 };
                let mut measure = || {
                    let result = run(policy, calls);
                    assert!(
                        (result - expected).abs() <= 1e-8 * expected.abs().max(1.0),
                        "{name}: {result} vs {expected}"
                    );
                    let start = Instant::now();
                    let mut iterations = 0;
                    loop {
                        black_box(run(policy, calls));
                        iterations += 1;
                        let elapsed = start.elapsed();
                        if elapsed >= Duration::from_millis(8) {
                            break elapsed.as_secs_f64() * 1e6
                                / f64::from(iterations)
                                / calls as f64;
                        }
                    }
                };
                let us = if policy.is_serial() && !nested {
                    measure()
                } else {
                    self.pools
                        .iter()
                        .find(|p| p.current_num_threads() == workers)
                        .unwrap()
                        .install(measure)
                };
                println!(
                    "{name},{workers},{},{nested},{sample},{us:.5},{expected:.12e}",
                    if policy.is_serial() { "serial" } else { "auto" }
                );
            }
        }
    }
}

fn vectors<M, V>(sweep: &Sweep, name: &str, matrix: &M, make: impl Fn(Vec<f64>) -> V)
where
    M: MatVecInto<V> + MatTransposeVecInto<V> + Sync,
    V: Clone
        + DotSlice<f64>
        + ElemDivAssign<f64>
        + SubScalarAssign<f64>
        + SumEntries<f64>
        + ScaledSubSlice<f64>
        + std::ops::Index<usize, Output = f64>
        + Send
        + Sync,
{
    let (n, p) = (matrix.nrows(), matrix.ncols());
    let matrix = LazyMatrix::from_column_parts(matrix, Some(vec![0.25; p]), None);
    for transpose in [false, true] {
        let (input, output) = if transpose { (n, p) } else { (p, n) };
        let name = format!(
            "vector/{name}/{n}x{p}/{}",
            if transpose { "transpose" } else { "forward" }
        );
        let input = make((0..input).map(|i| (i % 13) as f64 - 6.0).collect());
        let mut out = make(vec![0.0; output]);
        sweep.measure(&name, false, |execution, _| {
            let op = (&matrix).with_execution(execution.clone());
            if transpose {
                op.mat_transpose_vec_into(black_box(&input), black_box(&mut out))
                    .unwrap();
            } else {
                op.matvec_into(black_box(&input), black_box(&mut out))
                    .unwrap();
            }
            out[output / 3]
        });
    }
}

fn matrix_products<M>(sweep: &Sweep, name: &str, x: &M, responses: usize)
where
    M: MatMatInto<f64> + MatTransposeMatInto<f64> + Sync,
{
    let (n, p) = (x.nrows(), x.ncols());
    for center in [false, true] {
        let matrix = LazyMatrix::from_column_parts(x, center.then(|| vec![0.25; p]), None);
        for transpose in [false, true] {
            let (rows, depth) = if transpose { (p, n) } else { (n, p) };
            let name = format!(
                "batch/{name}/{n}x{p}x{responses}/{}/{}",
                if center { "centered" } else { "raw" },
                if transpose { "transpose" } else { "forward" }
            );
            let rhs =
                Array2::from_shape_fn((depth, responses), |(j, r)| ((j + r) % 7) as f64 - 3.0);
            let mut outputs = vec![
                Array2::zeros((rows, responses));
                sweep.pools.last().unwrap().current_num_threads()
            ];
            sweep.measure(
                &name,
                center && name.contains("ndarray") && responses == 17,
                |execution, calls| {
                    let product = |out: &mut Array2<f64>| {
                        if transpose {
                            matrix
                                .mat_transpose_mat_with_execution(&rhs, out, execution)
                                .unwrap();
                        } else {
                            matrix.matmat_with_execution(&rhs, out, execution).unwrap();
                        }
                    };
                    if calls == 1 {
                        product(&mut outputs[0]);
                    } else {
                        outputs[..calls].par_iter_mut().for_each(product);
                    }
                    outputs[..calls]
                        .iter()
                        .map(|o| o[(rows / 3, responses / 2)])
                        .sum::<f64>()
                        / calls as f64
                },
            );
        }
    }
}

fn gram<M: WeightedGramInto<f64> + Sync>(sweep: &Sweep, name: &str, matrix: &M) {
    let (n, p) = (matrix.nrows(), matrix.ncols());
    let name = format!("gram/{name}/{n}x{p}");
    let weights: Vec<f64> = (0..n).map(|i| [0.5, 1.0, 2.0][i % 3]).collect();
    let mut outputs =
        vec![Array2::zeros((p, p)); sweep.pools.last().unwrap().current_num_threads()];
    sweep.measure(
        &name,
        p == 65 && name.contains("ndarray"),
        |execution, calls| {
            let product = |out: &mut Array2<f64>| {
                matrix
                    .weighted_gram_with_execution(&weights, out, execution)
                    .unwrap();
            };
            if calls == 1 {
                product(&mut outputs[0]);
            } else {
                outputs[..calls].par_iter_mut().for_each(product);
            }
            outputs[..calls]
                .iter()
                .map(|o| o[(p / 3, p / 2)])
                .sum::<f64>()
                / calls as f64
        },
    );
}

fn triplets(n: usize, p: usize, per_column: usize, skew: bool) -> sprs::TriMatI<f64, usize> {
    let mut triplets = sprs::TriMat::with_capacity((n, p), p * per_column);
    for j in 0..p {
        let count = if !skew {
            per_column
        } else if j % 4 == 0 {
            4 * per_column - 3
        } else {
            1
        };
        for i in 0..count {
            let row = (i * 131 + j * 751) % n;
            triplets.add_triplet(row, j, ((i + j) % 15 + 1) as f64 / 16.0);
        }
    }
    triplets
}

fn fits(sweep: &Sweep) {
    // Walsh columns give a known step size and an independent coefficient oracle.
    for (n, p, k) in [(512, 64, 8), (2048, 128, 17)] {
        let name = format!("fit/ndarray/{n}x{p}x{k}");
        if !sweep.matches(&name) {
            continue;
        }
        let x = Array2::from_shape_fn((n, p).f(), |(i, j)| {
            1000.0
                + if (i & (j + 1)).count_ones() % 2 == 0 {
                    1.0
                } else {
                    -1.0
                }
        });
        let matrix = LazyMatrix::from_column_parts(&x, Some(vec![1000.0; p]), Some(vec![2.0; p]));
        let op = WithIntercept::new(&matrix);
        let truth = Array2::from_shape_fn((p + 1, k), |(i, j)| ((i + j) % 9) as f64 / 8.0);
        let y: Array2<f64> = (&op)
            .with_execution(Execution::serial())
            .matmat(&truth)
            .unwrap();
        sweep.measure(&name, false, |execution, _| {
            let fit =
                multiresponse::solve(&(&op).with_execution(execution.clone()), &y, 1., 120, 1e-8)
                    .unwrap();
            assert!(fit.gradient_norm <= 1e-8);
            assert!(
                fit.coefficients
                    .iter()
                    .zip(&truth)
                    .all(|(a, b)| (a - b).abs() <= 1e-8)
            );
            black_box(fit.iterations);
            fit.gradient_norm
        });
    }
}

fn main() {
    let filter = std::env::args()
        .skip(1)
        .find(|s| s != "--bench")
        .unwrap_or_default();
    let sweep = Sweep {
        filter,
        pools: [1, 2, 4, 8]
            .into_iter()
            .map(|n| ThreadPoolBuilder::new().num_threads(n).build().unwrap())
            .collect(),
    };
    println!("case,workers,policy,nested,sample,us,check");
    let values = |i, j| ((i * 13 + j * 7) % 17) as f64 / 8.0;
    for n in [256, 512, 1024, 2048, 4096, 32768] {
        let p = if n == 32768 { 512 } else { 128 };
        if sweep.filter.is_empty()
            || "vector".contains(&sweep.filter)
            || sweep.filter.starts_with("vector")
        {
            vectors(
                &sweep,
                "ndarray-c",
                &Array2::from_shape_fn((n, p), |(i, j)| values(i, j)),
                ndarray::Array1::from_vec,
            );
            vectors(
                &sweep,
                "ndarray-f",
                &Array2::from_shape_fn((n, p).f(), |(i, j)| values(i, j)),
                ndarray::Array1::from_vec,
            );
        }
    }
    for (n, p, per_col) in [
        (4096, 256, 128),
        (8192, 512, 256),
        (8192, 512, 512),
        (8192, 512, 1024),
        (8192, 1024, 1024),
    ] {
        for skew in [false, true] {
            let t = triplets(n, p, per_col, skew);
            let distribution = if skew { "skew" } else { "uniform" };
            vectors(
                &sweep,
                &format!("csc-{distribution}-{per_col}"),
                &t.to_csc::<usize>(),
                |v| v,
            );
            vectors(
                &sweep,
                &format!("csr-{distribution}-{per_col}"),
                &t.to_csr::<usize>(),
                |v| v,
            );
        }
    }
    for (n, p, k) in [
        (512, 129, 8),
        (960, 129, 8),
        (1024, 129, 8),
        (1024, 129, 16),
        (1024, 129, 17),
        (4096, 65, 17),
        (4096, 513, 32),
    ] {
        matrix_products(
            &sweep,
            "ndarray-c",
            &Array2::from_shape_fn((n, p), |(i, j)| values(i, j)),
            k,
        );
        matrix_products(
            &sweep,
            "ndarray-f",
            &Array2::from_shape_fn((n, p).f(), |(i, j)| values(i, j)),
            k,
        );
        matrix_products(
            &sweep,
            "nalgebra",
            &nalgebra::DMatrix::from_fn(n, p, values),
            k,
        );
        matrix_products(&sweep, "faer", &faer::Mat::from_fn(n, p, values), k);
    }
    for (n, p) in [
        (384, 31),
        (224, 65),
        (256, 65),
        (352, 65),
        (384, 65),
        (512, 65),
        (2048, 65),
        (4096, 161),
        (4096, 352),
    ] {
        let x = Array2::from_shape_fn((n, p), |(i, j)| values(i, j));
        let f = Array2::from_shape_fn((n, p).f(), |(i, j)| values(i, j));
        let nalgebra = nalgebra::DMatrix::from_fn(n, p, values);
        let faer = faer::Mat::from_fn(n, p, values);
        let centered = |p| Some(vec![0.25; p]);
        gram(
            &sweep,
            "ndarray-c",
            &LazyMatrix::from_column_parts(&x, centered(p), None),
        );
        gram(
            &sweep,
            "ndarray-f",
            &LazyMatrix::from_column_parts(&f, centered(p), None),
        );
        gram(
            &sweep,
            "nalgebra",
            &LazyMatrix::from_column_parts(&nalgebra, centered(p), None),
        );
        gram(
            &sweep,
            "faer",
            &LazyMatrix::from_column_parts(&faer, centered(p), None),
        );
        let csc = triplets(n, p, n / 32, true).to_csc::<usize>();
        let csc = lazymatrix::SprsCsc::try_new(csc).unwrap();
        gram(
            &sweep,
            "csc-skew",
            &LazyMatrix::from_column_parts(&csc, centered(p), None),
        );
    }
    fits(&sweep);
}
