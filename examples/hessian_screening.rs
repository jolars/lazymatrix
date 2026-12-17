//! [Hessian screening] for a Gaussian lasso path on a lazily normalized design.
//!
//! The objective is `||y - Xβ||² / (2n) + λ ||β||₁`, with `X` the logical
//! design. The fixture centers both the response and predictors. Each path
//! step solves on the predicted working set and checks the full KKT conditions
//! before accepting the solution. The example rebuilds the active Hessian at
//! each transition and uses a full transpose product to predict correlations.
//!
//! [Hessian screening]: https://arxiv.org/abs/2104.13026
//!
//! Run with `cargo run --example hessian_screening --features faer`.

#[path = "../tests/common/backend_aliases.rs"]
mod backend_aliases;
use backend_aliases::*;

use std::convert::Infallible;

use faer::linalg::solvers::Solve;
use faer::sparse::{SparseColMat, Triplet};
use faer::{Col, Mat, Side};
use lazymatrix::{
    Centering, ColumnNormalization, LazyMatrix, MatTransposeVecScaledInto, MatrixErrorType,
    RawColumns, Scaling, WeightedGramWorkspace,
};

const TOLERANCE: f64 = 1e-10;

fn violation(coefficient: f64, correlation: f64, lambda: f64) -> f64 {
    if coefficient == 0.0 {
        (correlation.abs() - lambda).max(0.0)
    } else {
        (correlation - lambda * coefficient.signum()).abs()
    }
}

fn fit_point<M>(
    x: &LazyMatrix<M>,
    y: &[f64],
    lambda: f64,
    norms: &[f64],
    beta: &mut [f64],
    mut included: Vec<bool>,
) -> (Vec<f64>, usize)
where
    M: RawColumns<f64> + MatrixErrorType<Error = Infallible>,
{
    let all: Vec<_> = (0..x.ncols()).collect();
    let full = x.select_columns(&all);
    let mut working: Vec<_> = all.iter().copied().filter(|&j| included[j]).collect();
    let warm_start: Vec<_> = working.iter().map(|&j| beta[j]).collect();
    let mut residual = vec![0.0; y.len()];
    x.select_columns(&working)
        .matvec_into(&warm_start, &mut residual)
        .unwrap();
    let n = y.len() as f64;
    for (r, &target) in residual.iter_mut().zip(y) {
        *r = (target - *r) / n;
    }

    let mut correlations = vec![0.0; x.ncols()];
    let mut added = 0;
    for _ in 0..10_000 {
        for &j in &working {
            if norms[j] == 0.0 {
                continue;
            }
            let column = x.column(j);
            let partial = column.dot(&residual) + norms[j] * beta[j];
            let next = partial.signum() * (partial.abs() - lambda).max(0.0) / norms[j];
            if next != beta[j] {
                column.scaled_add_to((beta[j] - next) / n, &mut residual);
                beta[j] = next;
            }
        }
        if working
            .iter()
            .any(|&j| violation(beta[j], x.column(j).dot(&residual), lambda) > TOLERANCE)
        {
            continue;
        }

        full.mat_transpose_vec_into(&residual, &mut correlations)
            .unwrap();
        let mut converged = true;
        for (j, &correlation) in correlations.iter().enumerate() {
            if violation(beta[j], correlation, lambda) > TOLERANCE {
                converged = false;
                if !included[j] {
                    included[j] = true;
                    working.push(j);
                    added += 1;
                }
            }
        }
        if converged {
            return (correlations, added);
        }
    }
    panic!("coordinate descent did not converge at lambda = {lambda}");
}

fn predict_next<M>(
    x: &LazyMatrix<M>,
    beta: &mut [f64],
    correlations: &[f64],
    step: f64,
    lambda_next: f64,
    weights: &[f64],
    workspace: &mut WeightedGramWorkspace<f64>,
) -> Vec<bool>
where
    M: RawColumns<f64> + MatrixErrorType<Error = Infallible>,
{
    let active: Vec<_> = (0..beta.len()).filter(|&j| beta[j] != 0.0).collect();
    let mut predicted = correlations.to_vec();
    if !active.is_empty() {
        let selected = x.select_columns(&active);
        let mut gram = Mat::zeros(active.len(), active.len());
        selected
            .weighted_gram_with_workspace(weights, &mut gram, workspace)
            .unwrap();
        // A singular active Hessian leaves the previous coefficients as the
        // warm start and lets coordinate descent work on the full design.
        let Ok(factor) = gram.llt(Side::Lower) else {
            return vec![true; beta.len()];
        };
        let signs = Col::from_fn(active.len(), |j| beta[active[j]].signum());
        let direction = factor.solve(&signs);
        // The same direction updates the coefficients and changes the
        // correlations by -step * Xᵀ W X_active * direction.
        let mut residual_change = vec![0.0; x.nrows()];
        selected
            .matvec_into(&direction, &mut residual_change)
            .unwrap();
        for (value, &weight) in residual_change.iter_mut().zip(weights) {
            *value *= -step * weight;
        }
        let all: Vec<_> = (0..beta.len()).collect();
        x.select_columns(&all)
            .mat_transpose_vec_scaled_into(1.0, &residual_change, 1.0, &mut predicted)
            .unwrap();
        for (i, &j) in active.iter().enumerate() {
            beta[j] += step * direction[i];
        }
    }
    beta.iter()
        .zip(predicted)
        .map(|(&coefficient, correlation)| coefficient != 0.0 || correlation.abs() >= lambda_next)
        .collect()
}

fn check_path<M>(label: &str, x: &LazyMatrix<M>, y: &[f64])
where
    M: RawColumns<f64> + MatrixErrorType<Error = Infallible>,
{
    let weights = vec![1.0 / x.nrows() as f64; x.nrows()];
    let norms: Vec<_> = (0..x.ncols())
        .map(|j| x.column(j).norm_squared() * weights[0])
        .collect();
    let lambda_max = (0..x.ncols())
        .map(|j| x.column(j).dot(y).abs() * weights[0])
        .fold(0.0, f64::max);
    let lambdas = [1.0, 0.9, 0.22, 0.15].map(|fraction| fraction * lambda_max);
    let mut beta = vec![0.0; x.ncols()];
    let mut reference = beta.clone();
    let mut working = vec![true; x.ncols()];
    let mut workspace = WeightedGramWorkspace::new();
    let mut readmitted = 0;
    for (i, &lambda) in lambdas.iter().enumerate() {
        let initial_size = working.iter().filter(|&&included| included).count();
        let (correlations, added) = fit_point(x, y, lambda, &norms, &mut beta, working);
        fit_point(x, y, lambda, &norms, &mut reference, vec![true; x.ncols()]);
        approx::assert_abs_diff_eq!(beta.as_slice(), reference.as_slice(), epsilon = 1e-7);
        println!("{label:5} λ={lambda:.2}  initial columns={initial_size}  KKT additions={added}");
        readmitted += added;
        working = lambdas.get(i + 1).map_or_else(Vec::new, |&next| {
            predict_next(
                x,
                &mut beta,
                &correlations,
                lambda - next,
                next,
                &weights,
                &mut workspace,
            )
        });
    }
    assert!(
        readmitted > 0,
        "the fixture must exercise a screening mistake"
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Four centered orthogonal contrasts, each with squared norm n.
    let contrast = |i, j| {
        if i / 2 == j {
            2.0 * (1.0 - 2.0 * (i % 2) as f64)
        } else {
            0.0
        }
    };
    let mixing = (1.0_f64 - 2.0 * 0.7_f64.powi(2)).sqrt();
    let raw = Mat::from_fn(8, 4, |i, j| {
        if j == 2 {
            0.25 + 0.7 * (contrast(i, 0) + contrast(i, 1)) + mixing * contrast(i, 2)
        } else {
            contrast(i, j)
        }
    });
    // The third predictor is correlated with the first two. When the second
    // enters on a coarse path step, the local prediction misses the third.
    let y: Vec<_> = (0..8)
        .map(|i| contrast(i, 0) + 0.8 * contrast(i, 1) - 0.56 / mixing * contrast(i, 2))
        .collect();
    let mut entries = Vec::new();
    for j in 0..raw.ncols() {
        for i in 0..raw.nrows() {
            if raw[(i, j)] != 0.0 {
                entries.push(Triplet::new(i, j, raw[(i, j)]));
            }
        }
    }
    let sparse = SparseColMat::try_new_from_triplets(raw.nrows(), raw.ncols(), &entries)?;
    let recipe = ColumnNormalization::new(Centering::Mean, Scaling::Sd { df: 0 });
    check_path("dense", &LazyMatrix::new(raw, recipe)?, &y);
    check_path("CSC", &LazyMatrix::new(sparse, recipe)?, &y);
    Ok(())
}
