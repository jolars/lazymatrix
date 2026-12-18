//! Disposable Shrinkage consumer benchmark for centered column dots.

use std::hint::black_box;
use std::time::Instant;

use ndarray::{Array2, ShapeBuilder};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use shrinkage::{Lasso, Normalization, Termination};

fn main() {
    println!("rows,cols,seconds,sweeps,feature_visits,max_kkt,objective_sum,beta_checksum");
    let mut rng = ChaCha8Rng::seed_from_u64(824);
    for (rows, cols) in [(536, 128), (536, 4096), (5000, 256)] {
        let latent: Vec<f64> = (0..rows * 8).map(|_| rng.random_range(-1.0..1.0)).collect();
        let data = Array2::from_shape_fn((rows, cols).f(), |(i, j)| {
            2.0 + (j % 7) as f64 * 0.1
                + 0.35 * latent[(j % 8) * rows + i]
                + rng.random_range(-1.0..1.0)
        });
        let y: Vec<f64> = (0..rows)
            .map(|i| {
                1.5 + (0..12)
                    .map(|j| data[(i, j)] * (1.0 - j as f64 * 0.05))
                    .sum::<f64>()
                    + rng.random_range(-0.15..0.15)
            })
            .collect();
        let y_mean = y.iter().sum::<f64>() / rows as f64;
        let centers: Vec<f64> = data
            .columns()
            .into_iter()
            .map(|column| column.iter().sum::<f64>() / rows as f64)
            .collect();
        let scales: Vec<f64> = data
            .columns()
            .into_iter()
            .zip(&centers)
            .map(|(column, center)| {
                (column
                    .iter()
                    .map(|value| (value - center).powi(2))
                    .sum::<f64>()
                    / rows as f64)
                    .sqrt()
            })
            .collect();
        let lambda_max = data
            .columns()
            .into_iter()
            .zip(&centers)
            .zip(&scales)
            .map(|((column, center), scale)| {
                (column
                    .iter()
                    .zip(&y)
                    .map(|(&x, &target)| (x - center) / scale * (target - y_mean))
                    .sum::<f64>()
                    / rows as f64)
                    .abs()
            })
            .fold(0.0, f64::max);
        let strengths: Vec<_> = (0..24)
            .map(|j| lambda_max * 0.03_f64.powf(j as f64 / 23.0))
            .collect();
        let model = Lasso::new(lambda_max)
            .normalize(Normalization::Standardize)
            .fit_intercept(true)
            .precompute_gram(false)
            .tolerance(1e-7);
        let warm = model.fit_path(&data, &y, &strengths).unwrap();
        assert_eq!(warm.fits().len(), strengths.len());
        let _ = black_box(warm);
        let start = Instant::now();
        let path = model
            .fit_path(black_box(&data), black_box(&y), black_box(&strengths))
            .unwrap();
        let seconds = start.elapsed().as_secs_f64();
        let mut sweeps = 0;
        let mut visits = 0;
        let mut max_kkt = 0.0_f64;
        let mut objective_sum = 0.0_f64;
        let mut beta_checksum = 0.0_f64;
        for (fit, lambda) in path.fits().iter().zip(&strengths) {
            assert_eq!(fit.termination(), Termination::Converged);
            let beta = fit.coefficients();
            let fit_centers = fit.preprocessing().centers().unwrap();
            let fit_scales = fit.preprocessing().scales().unwrap();
            for ((&center, &scale), (&expected_center, &expected_scale)) in fit_centers
                .iter()
                .zip(fit_scales)
                .zip(centers.iter().zip(&scales))
            {
                assert!(
                    (center - expected_center).abs() <= 1e-12
                        && (scale - expected_scale).abs() <= 1e-12
                );
                assert!(center != 0.0);
            }
            let mut residual: Vec<_> = y.iter().map(|y| y - fit.intercept()).collect();
            for (column, &coefficient) in data.columns().into_iter().zip(beta) {
                if coefficient != 0.0 {
                    for (r, &x) in residual.iter_mut().zip(column) {
                        *r -= x * coefficient;
                    }
                }
            }
            let objective = residual.iter().map(|r| r * r).sum::<f64>() / (2.0 * rows as f64)
                + lambda
                    * beta
                        .iter()
                        .zip(fit_scales)
                        .map(|(b, s)| (b * s).abs())
                        .sum::<f64>();
            assert!((fit.objective() - objective).abs() <= 1e-10 * (1.0 + objective.abs()));
            let mut violation = (residual.iter().sum::<f64>() / rows as f64).abs();
            for (j, &coefficient) in beta.iter().enumerate() {
                let correlation = data
                    .column(j)
                    .iter()
                    .zip(&residual)
                    .map(|(&x, &r)| (x - fit_centers[j]) / fit_scales[j] * r)
                    .sum::<f64>()
                    / rows as f64;
                let diff = if coefficient == 0.0 {
                    (correlation.abs() - lambda).max(0.0)
                } else {
                    (correlation - lambda * coefficient.signum()).abs()
                };
                violation = violation.max(diff);
            }
            assert!(
                violation <= 1.01e-7,
                "{rows}x{cols} independent KKT violation {violation:e}"
            );
            max_kkt = max_kkt.max(violation);
            sweeps += fit.iterations();
            visits += fit.working_set_diagnostics().feature_visits;
            objective_sum += objective;
            beta_checksum += beta
                .iter()
                .enumerate()
                .map(|(j, b)| (j + 1) as f64 * b)
                .sum::<f64>();
        }
        println!(
            "{rows},{cols},{seconds:.9},{sweeps},{visits},{max_kkt:.17e},{objective_sum:.17e},{beta_checksum:.17e}"
        );
    }
}
