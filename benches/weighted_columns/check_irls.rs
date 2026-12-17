//! Build as `examples/check_irls.rs` in the Shrinkage checkout.

use criterion::{Criterion, criterion_group, criterion_main};
use faer::Mat;
#[cfg(feature = "parallel-weighted-bench")]
use shrinkage::PenalizedProblem;
#[cfg(not(feature = "parallel-weighted-bench"))]
use shrinkage::Problem as PenalizedProblem;
use shrinkage::lazymatrix::{ColumnStats, RawColumns};
use shrinkage::{
    Binomial, Centering, ElasticNet, Irls, IrlsFit, Normalization, Probit, QuadraticModelDatafit,
    Scaling, Termination,
};
use std::f64::consts::{PI, SQRT_2};
use std::hint::black_box;

#[path = "../benches/common/binomial.rs"]
mod binomial;
#[path = "../benches/common/fixture.rs"]
mod fixture;

fn audit(x: &Mat<f64>, y: &[f64], fit: &IrlsFit, penalty: ElasticNet, probit: bool) -> (f64, f64) {
    let n = y.len() as f64;
    let mut objective = 0.0;
    let derivative: Vec<_> = (0..y.len())
        .map(|i| {
            let eta = fit.intercept()
                + (0..x.ncols())
                    .map(|j| x[(i, j)] * fit.coefficients()[j])
                    .sum::<f64>();
            let (p, q, slope) = if probit {
                (
                    0.5 * libm::erfc(-eta / SQRT_2),
                    0.5 * libm::erfc(eta / SQRT_2),
                    (-0.5 * eta * eta).exp() / (2.0 * PI).sqrt(),
                )
            } else {
                let p = 1.0 / (1.0 + (-eta).exp());
                let q = 1.0 / (1.0 + eta.exp());
                (p, q, p * q)
            };
            if y[i] == 1.0 {
                objective -= p.ln() / n;
                -slope / p / n
            } else {
                objective -= q.ln() / n;
                slope / q / n
            }
        })
        .collect();
    let mut kkt = derivative.iter().sum::<f64>().abs();
    for j in 0..x.ncols() {
        let mean = (0..y.len()).map(|i| x[(i, j)]).sum::<f64>() / n;
        let sd = ((0..y.len())
            .map(|i| (x[(i, j)] - mean).powi(2))
            .sum::<f64>()
            / n)
            .sqrt();
        let center = if fit.preprocessing().centers().is_some() {
            mean
        } else {
            0.0
        };
        let coefficient = fit.coefficients()[j] * sd;
        let gradient = derivative
            .iter()
            .enumerate()
            .map(|(i, &g)| ((x[(i, j)] - center) / sd) * g)
            .sum::<f64>()
            + penalty.l2() * coefficient;
        let violation = if coefficient == 0.0 {
            (gradient.abs() - penalty.l1()).max(0.0)
        } else {
            (gradient + penalty.l1() * coefficient.signum()).abs()
        };
        kkt = kkt.max(violation);
        objective += penalty.l1() * coefficient.abs() + 0.5 * penalty.l2() * coefficient.powi(2);
    }
    assert_eq!(fit.termination(), Termination::Converged);
    assert!(kkt <= fit.stopping_threshold());
    assert!((fit.objective() - objective).abs() < 1e-12);
    assert!((fit.kkt_violation() - kkt).abs() < 1e-12);
    (objective, kkt)
}

fn measure<M, D>(
    c: &mut Criterion,
    name: &str,
    problem: PenalizedProblem<&M, D, ElasticNet>,
    check: impl FnOnce(&IrlsFit) -> (f64, f64),
) where
    M: RawColumns<f64> + ColumnStats<f64>,
    D: QuadraticModelDatafit,
{
    let solver = Irls::new();
    let fit = problem.fit_with(&solver).unwrap();
    let (objective, kkt) = check(&fit);
    eprintln!(
        "fit,{name},{},{},{objective:.16e},{kkt:.16e}",
        fit.iterations(),
        fit.coordinate_sweeps(),
    );
    c.bench_function(name, |b| {
        b.iter(|| black_box(&problem).fit_with(black_box(&solver)).unwrap());
    });
}

fn benchmark(c: &mut Criterion) {
    let (dense, csc, latent) = fixture::dataset(1_024, 64);
    let y = binomial::responses(&latent);
    let penalty = ElasticNet::from_alpha(0.03, 0.8);
    let binomial = Binomial::new(&y);
    let uncentered = Normalization::Custom {
        center: Centering::None,
        scale: Scaling::Sd { df: 0 },
    };
    measure(
        c,
        "logit_dense",
        PenalizedProblem::new(&dense, binomial, penalty),
        |fit| audit(&dense, &y, fit, penalty, false),
    );
    measure(
        c,
        "logit_csc_centered",
        PenalizedProblem::new(&csc, binomial, penalty),
        |fit| audit(&dense, &y, fit, penalty, false),
    );
    measure(
        c,
        "logit_csc_zero_background",
        PenalizedProblem::new(&csc, binomial, penalty).normalize(uncentered),
        |fit| audit(&dense, &y, fit, penalty, false),
    );
    measure(
        c,
        "probit_csc_centered",
        PenalizedProblem::new(&csc, binomial.with_link(Probit), penalty),
        |fit| audit(&dense, &y, fit, penalty, true),
    );
    #[cfg(feature = "parallel-weighted-bench")]
    benchmark_parallel(c);
}

#[cfg(feature = "parallel-weighted-bench")]
fn benchmark_parallel(c: &mut Criterion) {
    use shrinkage::lazymatrix::{Execution, MatrixShape};

    fn measure<M>(
        c: &mut Criterion,
        name: &str,
        dense: &Mat<f64>,
        x: &M,
        y: &[f64],
        working_sets: bool,
    ) where
        M: RawColumns<f64> + ColumnStats<f64> + Sync,
    {
        let penalty = ElasticNet::from_alpha(0.03, 0.8);
        let solver = Irls::new().working_sets(working_sets);
        let mut group = c.benchmark_group(format!("parallel_irls/{name}"));
        for workers in [1, 2, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let execution = if workers == 1 {
                Execution::serial()
            } else {
                Execution::default()
            };
            let design = x.with_execution(execution);
            let problem = PenalizedProblem::new(&design, Binomial::new(y), penalty);
            let fit = pool.install(|| problem.fit_with(&solver).unwrap());
            let (objective, kkt) = audit(dense, y, &fit, penalty, false);
            eprintln!(
                "fit,parallel_irls/{name}/{workers},{},{},{objective:.16e},{kkt:.16e}",
                fit.iterations(),
                fit.coordinate_sweeps(),
            );
            group.bench_function(workers.to_string(), |b| {
                pool.install(|| {
                    b.iter(|| black_box(&problem).fit_with(black_box(&solver)).unwrap());
                });
            });
        }
        group.finish();
    }

    let (dense, csc, latent) = fixture::dataset(8192, 128);
    let y = binomial::responses(&latent);
    measure(c, "dense_full_sweeps", &dense, &dense, &y, false);
    measure(c, "csc_full_sweeps", &dense, &csc, &y, false);
    measure(c, "csc_working_sets", &dense, &csc, &y, true);
}

criterion_group!(benches, benchmark);
criterion_main!(benches);
