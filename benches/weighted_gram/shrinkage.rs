use std::{hint::black_box, time::Instant};

use ndarray::{Array1, Array2, ShapeBuilder};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use shrinkage::{
    ClusteredLasso, Gaussian, HybridCoordinateDescent, Normalization, PenalizedProblem, Termination,
};

fn main() {
    let (rows, cols) = (4096, 160);
    let mut rng = ChaCha8Rng::seed_from_u64(7219);
    let x = Array2::from_shape_fn((rows, cols).f(), |_| 2.0 + rng.random_range(-1.0..1.0));
    let y: Vec<_> = (0..rows)
        .map(|i| {
            1.5 + (0..12)
                .map(|j| (x[(i, j)] - 2.0) * (1.0 - j as f64 * 0.05))
                .sum::<f64>()
                + rng.random_range(-0.15..0.15)
        })
        .collect();
    let problem = PenalizedProblem::new(
        &x,
        Gaussian::new(&y),
        ClusteredLasso::new(0.015, 0.1 / cols as f64),
    )
    .normalize(Normalization::Standardize)
    .with_native_gram();
    let solver = HybridCoordinateDescent::<Array1<f64>>::new()
        .tolerance(1e-8)
        .precompute_gram(true)
        .working_sets(false);
    let mut times = Vec::new();
    for trial in 0..6 {
        let start = Instant::now();
        let fit = black_box(&problem).fit_with(black_box(&solver)).unwrap();
        let elapsed = start.elapsed().as_secs_f64();
        assert_eq!(fit.termination(), Termination::Converged);
        assert!(fit.stopping_value() <= fit.stopping_threshold());
        assert!(fit.coordinate_sweeps() > 0);
        if trial == 1 {
            let hash = fit
                .coefficients()
                .iter()
                .fold(fit.intercept().to_bits(), |a, b| {
                    (a ^ b.to_bits()).wrapping_mul(1099511628211)
                });
            println!(
                "fit,{:016x},{:.17e},{:.17e},{},{}",
                hash,
                fit.objective(),
                fit.stopping_value(),
                fit.iterations(),
                fit.coordinate_sweeps(),
            );
        }
        if trial > 0 {
            times.push(elapsed);
        }
    }
    for elapsed in times {
        println!("time,{elapsed:.9}");
    }
}
