//! Matched consumer workloads. Only the disposable build exposes worker policy controls.
mod normalized;
use lazymatrix::Simd;
use ndarray::{Array2, ShapeBuilder};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::{ThreadPool, ThreadPoolBuilder};
use shrinkage::{
    CrossValidation, FoldAssignments, Lasso, LassoFit, Normalization, ParallelPathOptions,
    Termination,
};
use std::hint::black_box;
use std::time::Instant;

#[derive(Default)]
struct Check {
    values: Vec<f64>,
    kkt: f64,
    selected: Option<usize>,
    sweeps: usize,
}

impl Check {
    fn fit(&mut self, fit: &LassoFit) {
        assert_eq!(fit.termination(), Termination::Converged);
        assert!(fit.kkt_violation() <= 1.01e-7);
        self.kkt = self.kkt.max(fit.kkt_violation());
        self.sweeps += fit.iterations();
        self.values.extend([fit.intercept(), fit.objective()]);
        self.values.extend(fit.coefficients());
    }

    fn difference(&self, reference: &Self) -> f64 {
        assert_eq!(self.selected, reference.selected);
        assert_eq!(self.values.len(), reference.values.len());
        self.values
            .iter()
            .zip(&reference.values)
            .map(|(&x, &y)| {
                assert!(x.is_finite() && y.is_finite());
                (x - y).abs() / (1. + y.abs())
            })
            .fold(0., f64::max)
    }
}

struct Bench {
    pool: ThreadPool,
    threads: usize,
    blocks: usize,
}
impl Bench {
    fn select(&self, id: usize) {
        let policy = if id == 0 || lazymatrix::FOLD_PROBE {
            Simd::Auto
        } else {
            Simd::Portable
        };
        if lazymatrix::FOLD_PROBE {
            lazymatrix::COLUMN_FOLDS.store(id == 0, std::sync::atomic::Ordering::Relaxed);
        }
        self.pool.broadcast(|_| policy.bench_set());
    }

    fn measure<T: Send>(
        &self,
        case: &str,
        run: impl Fn() -> T + Sync,
        check: impl Fn(&T) -> Check,
        tolerance: f64,
    ) {
        if lazymatrix::FOLD_PROBE && !case.ends_with(",cv") {
            return;
        }
        self.select(1);
        let warm = self.pool.install(&run);
        let reference = check(&warm);
        self.select(0);
        let other = check(&self.pool.install(&run));
        assert!(other.difference(&reference) <= tolerance, "{case} warm-up");
        self.select(1);
        let mut reps = 1usize;
        loop {
            let time = self.pool.install(|| {
                let start = Instant::now();
                for _ in 0..reps {
                    drop(black_box(run()));
                }
                start.elapsed().as_secs_f64()
            });
            if time >= 0.004 || reps >= 4096 {
                break;
            }
            reps *= 2;
        }
        for block in 0..self.blocks {
            for id in [block % 2, 1 - block % 2] {
                self.select(id);
                let (ns, result) = self.pool.install(|| {
                    let start = Instant::now();
                    for _ in 1..reps {
                        drop(black_box(run()));
                    }
                    let result = black_box(run());
                    (start.elapsed().as_secs_f64() * 1e9 / reps as f64, result)
                });
                let result = check(&result);
                let error = result.difference(&reference);
                assert!(error <= tolerance, "{case}: {error}");
                println!(
                    "{case},{},{block},{},{reps},{ns:.2},{:.10e},{error:.10e},{},{}",
                    self.threads,
                    if lazymatrix::FOLD_PROBE {
                        ["column", "row"][id]
                    } else {
                        ["auto", "portable"][id]
                    },
                    result.kkt,
                    result.sweeps,
                    result.selected.map_or(String::new(), |x| x.to_string())
                );
            }
        }
    }
}

fn shrinkage(bench: &Bench, n: usize, p: usize, fortran: bool) {
    let mut rng = ChaCha8Rng::seed_from_u64(824);
    let latent: Vec<f64> = (0..n * 8).map(|_| rng.random_range(-1.0..1.0)).collect();
    let x = Array2::from_shape_fn((n, p).f(), |(i, j)| {
        2. + (j % 7) as f64 * 0.1 + 0.35 * latent[(j % 8) * n + i] + rng.random_range(-1.0..1.0)
    });
    let y: Vec<f64> = (0..n)
        .map(|i| {
            1.5 + (0..12)
                .map(|j| x[(i, j)] * (1. - j as f64 * 0.05))
                .sum::<f64>()
                + rng.random_range(-0.15..0.15)
        })
        .collect();
    let x = if fortran {
        x
    } else {
        x.as_standard_layout().to_owned()
    };
    let layout = if fortran { "column" } else { "row" };
    let case = format!("shrinkage,{layout},{n},{p}");
    let model = |lambda| {
        Lasso::new(lambda)
            .normalize(Normalization::Standardize)
            .fit_intercept(true)
            .precompute_gram(false)
            .tolerance(1e-7)
    };
    bench.select(1);
    let top = bench.pool.install(|| model(1.).lambda_max(&x, &y).unwrap());
    let strengths: Vec<_> = (0..24)
        .map(|i| top * 0.003_f64.powf(i as f64 / 23.))
        .collect();
    let model = model(strengths[12]);
    let parallel = ParallelPathOptions::new();
    let cv = CrossValidation::new(FoldAssignments::kfold(n, 4, 17).unwrap());
    bench.measure(
        &format!("{case},fit"),
        || model.fit(&x, &y).unwrap(),
        |fit| {
            let mut c = Check::default();
            c.fit(fit);
            c
        },
        1e-6,
    );
    bench.measure(
        &format!("{case},path"),
        || {
            if bench.threads == 1 {
                model.fit_path(&x, &y, &strengths).unwrap()
            } else {
                model
                    .fit_path_parallel(&x, &y, &strengths, &parallel)
                    .unwrap()
            }
        },
        |path| {
            assert_eq!(path.fits().len(), strengths.len());
            let mut c = Check::default();
            for fit in path.fits() {
                c.fit(fit)
            }
            c
        },
        1e-6,
    );
    bench.measure(
        &format!("{case},cv"),
        || {
            if bench.threads == 1 {
                model.cross_validate_path(&x, &y, &strengths, &cv).unwrap()
            } else {
                model
                    .cross_validate_path_parallel(&x, &y, &strengths, &cv)
                    .unwrap()
            }
        },
        |result| {
            let mut c = Check {
                selected: Some(result.selected_index()),
                ..Check::default()
            };
            assert_eq!(result.folds().len(), 4);
            c.values.extend(result.mean_scores());
            for fold in result.folds() {
                c.values.extend(fold.scores());
                assert_eq!(fold.path().fits().len(), strengths.len());
                for fit in fold.path().fits() {
                    c.fit(fit)
                }
            }
            assert_eq!(result.refit_path().fits().len(), strengths.len());
            for fit in result.refit_path().fits() {
                c.fit(fit)
            }
            c
        },
        1e-6,
    );
}

fn main() {
    println!(
        "consumer,layout,rows,cols,operation,threads,block,{},reps,ns,max_kkt,max_scaled_difference,sweeps,selected",
        if lazymatrix::FOLD_PROBE {
            "fold_layout"
        } else {
            "policy"
        }
    );
    for threads in [1, 4] {
        let bench = Bench {
            pool: ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap(),
            threads,
            blocks: std::env::var("BLOCKS").map_or(8, |s| s.parse().unwrap()),
        };
        for (n, p) in [(512, 128), (536, 1024), (4096, 128)] {
            for fortran in [true, false] {
                if fortran || !lazymatrix::FOLD_PROBE {
                    shrinkage(&bench, n, p, fortran);
                }
            }
            if !lazymatrix::FOLD_PROBE {
                normalized::bench(&bench, n, p);
            }
        }
    }
}
