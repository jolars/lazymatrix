//! Shrinkage consumer benchmark for dense updates and weighted column statistics.

use std::hint::black_box;
use std::time::Instant;

use ndarray::{Array1, Array2, ShapeBuilder};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use shrinkage::{
    Binomial, ClusteredLasso, ElasticNet, Gaussian, HybridCoordinateDescent, Irls, Normalization,
    PenalizedProblem, Termination,
};

fn audit_design(
    x: &Array2<f64>,
    beta: &[f64],
    intercept: f64,
    centers: &[f64],
    scales: &[f64],
    y: &[f64],
    logistic: bool,
) -> (f64, Vec<f64>, f64, Vec<f64>) {
    let n = y.len() as f64;
    let mut loss = 0.0;
    let derivative: Vec<_> = (0..y.len())
        .map(|i| {
            let eta = intercept + (0..x.ncols()).map(|j| x[(i, j)] * beta[j]).sum::<f64>();
            if logistic {
                loss += (eta.max(0.0) + (-eta.abs()).exp().ln_1p() - y[i] * eta) / n;
                (1.0 / (1.0 + (-eta).exp()) - y[i]) / n
            } else {
                let residual = eta - y[i];
                loss += residual * residual / (2.0 * n);
                residual / n
            }
        })
        .collect();
    let gradient = (0..x.ncols())
        .map(|j| {
            x.column(j)
                .iter()
                .zip(&derivative)
                .map(|(&value, &d)| ((value - centers[j]) / scales[j]) * d)
                .sum::<f64>()
        })
        .collect();
    let intercept_gradient = derivative.iter().sum::<f64>().abs();
    let beta = beta.iter().zip(scales).map(|(&b, &s)| b * s).collect();
    (loss, gradient, intercept_gradient, beta)
}

// Independently compute the clustered-lasso prox by pooling adjacent violations
// of the signed rank-adjusted input, then applying scalar soft thresholding.
fn clustered_mapping(beta: &[f64], gradient: &[f64], step: f64, l1: f64, fusion: f64) -> f64 {
    let input: Vec<_> = beta
        .iter()
        .zip(gradient)
        .map(|(&b, &g)| b - step * g)
        .collect();
    let mut order: Vec<_> = (0..beta.len()).collect();
    order.sort_by(|&a, &b| input[a].total_cmp(&input[b]));
    let mut blocks: Vec<(f64, usize)> = Vec::new();
    for (rank, &j) in order.iter().enumerate() {
        blocks.push((
            input[j] - step * fusion * (2.0 * rank as f64 + 1.0 - beta.len() as f64),
            1,
        ));
        while blocks.len() >= 2 {
            let (a, na) = blocks[blocks.len() - 2];
            let (b, nb) = blocks[blocks.len() - 1];
            if a / na as f64 <= b / nb as f64 {
                break;
            }
            blocks.pop();
            blocks.pop();
            blocks.push((a + b, na + nb));
        }
    }
    let mut mapping = 0.0_f64;
    let mut start = 0;
    for (sum, count) in blocks {
        let level = sum / count as f64;
        let value = level.signum() * (level.abs() - step * l1).max(0.0);
        for &j in &order[start..start + count] {
            mapping = mapping.max((beta[j] - value).abs() / step);
        }
        start += count;
    }
    mapping
}

fn main() {
    let mut rng = ChaCha8Rng::seed_from_u64(7219);
    println!("method,rows,cols,seconds,iterations,sweeps,objective,violation");
    for (rows, cols) in [(536, 128), (536, 512), (5000, 128)] {
        let latent: Vec<_> = (0..rows * 8)
            .map(|_| rng.random_range(-1.0_f64..1.0))
            .collect();
        let x = Array2::from_shape_fn((rows, cols).f(), |(i, j)| {
            2.0 + (j % 7) as f64 * 0.1
                + 0.35 * latent[(j % 8) * rows + i]
                + rng.random_range(-1.0..1.0)
        });
        let signal: Vec<_> = (0..rows)
            .map(|i| {
                (0..12)
                    .map(|j| (x[(i, j)] - 2.0 - (j % 7) as f64 * 0.1) * (1.0 - j as f64 * 0.05))
                    .sum::<f64>()
            })
            .collect();
        let y: Vec<_> = signal
            .iter()
            .map(|&v| 1.5 + v + rng.random_range(-0.15..0.15))
            .collect();
        let (l1, fusion) = (0.015, 0.1 / cols as f64);
        let problem = PenalizedProblem::new(&x, Gaussian::new(&y), ClusteredLasso::new(l1, fusion))
            .normalize(Normalization::Standardize);
        let solver = HybridCoordinateDescent::<Array1<f64>>::new()
            .tolerance(1e-7)
            .precompute_gram(false)
            .working_sets(false);
        let _ = black_box(problem.fit_with(&solver).unwrap());
        let start = Instant::now();
        let fit = black_box(&problem).fit_with(black_box(&solver)).unwrap();
        let seconds = start.elapsed().as_secs_f64();
        let (mut objective, gradient, intercept_gradient, beta) = audit_design(
            &x,
            fit.coefficients(),
            fit.intercept(),
            fit.preprocessing().centers().unwrap(),
            fit.preprocessing().scales().unwrap(),
            &y,
            false,
        );
        for (i, &b) in beta.iter().enumerate() {
            objective += l1 * b.abs();
            for &a in &beta[..i] {
                objective += fusion * (b - a).abs();
            }
        }
        let violation = intercept_gradient.max(clustered_mapping(
            &beta,
            &gradient,
            fit.step_size(),
            l1,
            fusion,
        ));
        assert_eq!(fit.termination(), Termination::Converged);
        assert!(
            violation <= 1.01e-7,
            "clustered {rows}x{cols} violation {violation:e}"
        );
        assert!((objective - fit.objective()).abs() <= 1e-10 * (1.0 + objective.abs()));
        println!(
            "clustered,{rows},{cols},{seconds:.9},{},{},{objective:.17e},{violation:.17e}",
            fit.iterations(),
            fit.coordinate_sweeps()
        );

        let y: Vec<_> = signal
            .iter()
            .map(|&v| f64::from(rng.random::<f64>() < 1.0 / (1.0 + (-v).exp())))
            .collect();
        let penalty = ElasticNet::from_alpha(0.03, 0.8);
        let problem = PenalizedProblem::new(&x, Binomial::new(&y), penalty)
            .normalize(Normalization::Standardize);
        let solver = Irls::new().tolerance(1e-7).working_sets(false);
        let _ = black_box(problem.fit_with(&solver).unwrap());
        let start = Instant::now();
        let fit = black_box(&problem).fit_with(black_box(&solver)).unwrap();
        let seconds = start.elapsed().as_secs_f64();
        let (mut objective, gradient, mut violation, beta) = audit_design(
            &x,
            fit.coefficients(),
            fit.intercept(),
            fit.preprocessing().centers().unwrap(),
            fit.preprocessing().scales().unwrap(),
            &y,
            true,
        );
        for (&b, &g) in beta.iter().zip(&gradient) {
            objective += penalty.l1() * b.abs() + 0.5 * penalty.l2() * b * b;
            let g = g + penalty.l2() * b;
            let kkt = if b == 0.0 {
                (g.abs() - penalty.l1()).max(0.0)
            } else {
                (g + penalty.l1() * b.signum()).abs()
            };
            violation = violation.max(kkt);
        }
        assert_eq!(fit.termination(), Termination::Converged);
        assert!(
            violation <= 1.01e-7,
            "IRLS {rows}x{cols} violation {violation:e}"
        );
        assert!((objective - fit.objective()).abs() <= 1e-10 * (1.0 + objective.abs()));
        println!(
            "irls,{rows},{cols},{seconds:.9},{},{},{objective:.17e},{violation:.17e}",
            fit.iterations(),
            fit.coordinate_sweeps()
        );
    }
}
