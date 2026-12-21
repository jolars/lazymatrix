// Included in the disposable copy of clustlasso-cd's normalized module.
use super::{Bench, Check};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn output(values: &[f64]) -> Check {
    Check {
        values: values.to_vec(),
        ..Check::default()
    }
}

pub(super) fn bench(bench: &Bench, n: usize, p: usize) {
    let mut rng = ChaCha8Rng::seed_from_u64(824);
    let beta: Vec<f64> = (0..p).map(|_| rng.random_range(-1.0..1.0)).collect();
    let y: Vec<f64> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();
    for sparse in [false, true] {
        let case = format!(
            "clustlasso,{},{n},{p}",
            if sparse { "csc" } else { "dense" }
        );
        let mut values = Vec::<f64>::new();
        let mut indices = Vec::<i64>::new();
        let mut ptr = vec![0_i64];
        for _ in 0..p {
            for i in 0..n {
                if !sparse || rng.random_bool(0.05) {
                    values.push(rng.random_range(-1.0..1.0));
                    if sparse {
                        indices.push(i as i64);
                    }
                }
            }
            ptr.push(values.len() as i64);
        }
        let (values, indices, ptr) = Python::attach(|py| {
            let array = py.import("array").unwrap().getattr("array").unwrap();
            (
                array.call1(("d", values)).unwrap().unbind(),
                array.call1(("q", indices)).unwrap().unbind(),
                array.call1(("q", ptr)).unwrap().unbind(),
            )
        });
        let build = || {
            Python::attach(|py| {
                if sparse {
                    NormalizedDesign::csc(
                        py,
                        values.bind(py),
                        indices.bind(py),
                        ptr.bind(py),
                        n,
                        p,
                        true,
                        true,
                    )
                } else {
                    NormalizedDesign::dense(py, values.bind(py), n, p, true, true)
                }
                .unwrap()
            })
        };
        bench.measure(
            &format!("{case},normalize"),
            build,
            |d| Check {
                values: d.centers.iter().chain(&d.scales).copied().collect(),
                ..Check::default()
            },
            1e-10,
        );
        bench.select(1);
        let design = bench.pool.install(build);
        bench.measure(
            &format!("{case},norms"),
            || design.column_norms_squared().unwrap(),
            |v| {
                assert_eq!(v.len(), p);
                assert!(v.iter().all(|x| (x - n as f64).abs() < 1e-8 * n as f64));
                output(v)
            },
            1e-10,
        );
        let forward = || Python::attach(|py| design.matvec(py, beta.clone()).unwrap());
        let transpose = || Python::attach(|py| design.transpose_matvec(py, y.clone()).unwrap());
        for id in 0..2 {
            bench.select(id);
            let pool = &bench.pool;
            let a = pool.install(forward);
            let b = pool.install(transpose);
            assert_eq!((a.len(), b.len()), (n, p));
            let left = a.iter().zip(&y).map(|(x, y)| x * y).sum::<f64>();
            let right = b.iter().zip(&beta).map(|(x, y)| x * y).sum::<f64>();
            assert!((left - right).abs() < 1e-9 * (1. + left.abs()));
        }
        bench.measure(&format!("{case},matvec"), forward, |v| output(v), 1e-10);
        bench.measure(
            &format!("{case},transpose"),
            transpose,
            |v| output(v),
            1e-10,
        );
    }
}
