//! Weighted Gaussian lasso on a fitted CSC column selection.
//!
//! Minimize `sum_i weights[i] * ((A beta)[i] - y[i])² / 2 + lambda * ||beta[1..]||₁`.
//! The intercept is the first coefficient. The ADMM coefficient update solves
//! `(Aᵀ W A + rho diag(0, 1, …, 1)) beta = rhs` by conjugate gradients using
//! weighted squared column norms for diagonal preconditioning. A separate
//! probe compares dense and sparse LLᵀ on an uncentered grid design, where
//! overlaps between predictors give the normal matrix a sparse pattern.
//!
//! Run `cargo run --release --locked --example weighted_admm --features faer`.

#[path = "../tests/common/backend_aliases.rs"]
mod backend_aliases;
#[path = "weighted_admm/factors.rs"]
mod factors;

use backend_aliases::faer;
use faer::sparse::{SparseColMat, Triplet};
use faer::{Mat, Par};
use lazymatrix::{
    ColumnNormalization, ColumnSelection, DotProduct, L2Norm, LazyMatrix, MatrixShape, ScaleAssign,
    ScaledAddAssign, WithIntercept,
};

type Fitted = LazyMatrix<SparseColMat<usize, f64>>;
type Selected<'a> = ColumnSelection<'a, Fitted>;

struct NormalEquations<'a> {
    design: WithIntercept<Selected<'a>, f64>,
    weights: &'a [f64],
    rho: f64,
    rows: Vec<f64>,
    slopes: Vec<f64>,
}

impl<'a> NormalEquations<'a> {
    fn new(predictors: Selected<'a>, weights: &'a [f64], rho: f64) -> Self {
        assert_eq!(weights.len(), predictors.nrows());
        Self {
            design: WithIntercept::new(predictors),
            weights,
            rho,
            rows: vec![0.0; predictors.nrows()],
            slopes: vec![0.0; predictors.ncols()],
        }
    }

    fn diagonal(&self) -> Vec<f64> {
        let predictors = self.design.as_inner();
        std::iter::once(self.weights.iter().sum())
            .chain(
                (0..predictors.ncols())
                    .map(|j| predictors.column(j).weighted_norm_squared(self.weights) + self.rho),
            )
            .collect()
    }

    fn weighted_transpose(&mut self, out: &mut Vec<f64>) {
        for (value, &weight) in self.rows.iter_mut().zip(self.weights) {
            *value *= weight;
        }
        self.design
            .mat_transpose_vec_scaled_with_workspace(1.0, &self.rows, 0.0, out, &mut self.slopes)
            .unwrap();
    }

    fn apply(&mut self, input: &Vec<f64>, out: &mut Vec<f64>) {
        self.design
            .matvec_scaled_with_workspace(1.0, input, 0.0, &mut self.rows, &mut self.slopes)
            .unwrap();
        self.weighted_transpose(out);
        for (value, &coefficient) in out[1..].iter_mut().zip(&input[1..]) {
            *value += self.rho * coefficient;
        }
    }
}

struct Cg {
    residual: Vec<f64>,
    direction: Vec<f64>,
    work: Vec<f64>,
}

impl Cg {
    fn new(n: usize) -> Self {
        Self {
            residual: vec![0.0; n],
            direction: vec![0.0; n],
            work: vec![0.0; n],
        }
    }

    fn solve(
        &mut self,
        system: &mut NormalEquations<'_>,
        diagonal: &[f64],
        rhs: &Vec<f64>,
        beta: &mut Vec<f64>,
    ) {
        system.apply(beta, &mut self.work);
        self.residual.copy_from_slice(rhs);
        self.residual.scaled_add_assign(-1.0, &self.work);
        let tolerance = 1e-12 * rhs.norm_l2().max(1.0);
        let mut previous = None;
        for _ in 0..100 {
            if self.residual.norm_l2() <= tolerance {
                return;
            }
            for ((z, &r), &d) in self.work.iter_mut().zip(&self.residual).zip(diagonal) {
                *z = r / d;
            }
            let rz = self.residual.dot(&self.work);
            if let Some(previous) = previous {
                self.direction.scale_assign(rz / previous);
                self.direction.scaled_add_assign(1.0, &self.work);
            } else {
                self.direction.copy_from_slice(&self.work);
            }
            system.apply(&self.direction, &mut self.work);
            let curvature = self.direction.dot(&self.work);
            assert!(curvature.is_finite() && curvature > 0.0);
            let step = rz / curvature;
            beta.scaled_add_assign(step, &self.direction);
            self.residual.scaled_add_assign(-step, &self.work);
            previous = Some(rz);
        }
        assert!(self.residual.norm_l2() <= tolerance, "CG did not converge");
    }
}

fn fit_admm(system: &mut NormalEquations<'_>, response: &[f64], lambda: f64) -> (Vec<f64>, usize) {
    // Positive rho gives curvature in the slopes, and positive total row
    // weight gives curvature in the remaining intercept direction.
    assert!(system.rho > 0.0 && system.rho.is_finite());
    assert!(system.weights.iter().all(|w| w.is_finite() && *w >= 0.0));
    let diagonal = system.diagonal();
    assert!(diagonal.iter().all(|d| d.is_finite() && *d > 0.0));

    let n = system.design.ncols();
    let mut beta = vec![0.0; n];
    let mut z = vec![0.0; n - 1];
    let mut u = vec![0.0; n - 1];
    let mut data_rhs = vec![0.0; n];
    system.rows.copy_from_slice(response);
    system.weighted_transpose(&mut data_rhs);
    let mut rhs = data_rhs.clone();
    let mut cg = Cg::new(n);
    let rho = system.rho;
    for iteration in 1..=1_000 {
        for (j, (&z, &u)) in z.iter().zip(&u).enumerate() {
            rhs[j + 1] = data_rhs[j + 1] + rho * (z - u);
        }
        cg.solve(system, &diagonal, &rhs, &mut beta);

        let mut primal_sq = 0.0;
        let mut dual_sq = 0.0;
        for ((z, u), &slope) in z.iter_mut().zip(&mut u).zip(&beta[1..]) {
            let old_z = *z;
            let value = slope + *u;
            *z = (value.abs() - lambda / rho).max(0.0).copysign(value);
            *u += slope - *z;
            primal_sq += (slope - *z).powi(2);
            dual_sq += (rho * (*z - old_z)).powi(2);
        }
        if primal_sq.sqrt().max(dual_sq.sqrt()) <= 1e-10 {
            beta[1..].copy_from_slice(&z);
            return (beta, iteration);
        }
    }
    panic!("ADMM did not converge");
}

fn check_system(system: &mut NormalEquations<'_>, explicit_design: &Mat<f64>, input: &Vec<f64>) {
    let n = input.len();
    let gram = Mat::from_fn(n, n, |j, k| {
        let cross: f64 = (0..explicit_design.nrows())
            .map(|i| explicit_design[(i, j)] * system.weights[i] * explicit_design[(i, k)])
            .sum();
        cross + if j == k && j > 0 { system.rho } else { 0.0 }
    });
    let diagonal = system.diagonal();
    let mut product = vec![f64::NAN; n];
    system.apply(input, &mut product);
    for j in 0..n {
        let expected: f64 = (0..n).map(|k| gram[(j, k)] * input[k]).sum();
        approx::assert_abs_diff_eq!(product[j], expected, epsilon = 1e-11);
        approx::assert_abs_diff_eq!(diagonal[j], gram[(j, j)], epsilon = 1e-11);
    }
}

fn kkt_error(
    design: &Mat<f64>,
    response: &[f64],
    weights: &[f64],
    lambda: f64,
    beta: &[f64],
) -> f64 {
    let residual: Vec<_> = (0..design.nrows())
        .map(|i| {
            (0..beta.len())
                .map(|j| design[(i, j)] * beta[j])
                .sum::<f64>()
                - response[i]
        })
        .collect();
    (0..beta.len())
        .map(|j| {
            let gradient: f64 = (0..design.nrows())
                .map(|i| design[(i, j)] * weights[i] * residual[i])
                .sum();
            if j == 0 {
                gradient.abs()
            } else if beta[j] == 0.0 {
                (gradient.abs() - lambda).max(0.0)
            } else {
                (gradient + lambda * beta[j].signum()).abs()
            }
        })
        .fold(0.0, f64::max)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    faer::set_global_parallelism(Par::Seq);
    let raw = SparseColMat::try_new_from_triplets(
        8,
        4,
        &[
            Triplet::new(0, 2, 2.0),
            Triplet::new(1, 0, 1.0),
            Triplet::new(2, 1, 9.0),
            Triplet::new(2, 2, 1.0),
            Triplet::new(2, 3, -1.0),
            Triplet::new(3, 0, 2.0),
            Triplet::new(4, 2, 2.0),
            Triplet::new(5, 3, 2.0),
            Triplet::new(6, 0, -1.0),
            Triplet::new(7, 2, -1.0),
            Triplet::new(7, 3, -1.0),
        ],
    )?;
    let fitted = LazyMatrix::new(raw, ColumnNormalization::standardize())?;
    let columns = [2, 0, 3];
    let selected = fitted.select_columns(&columns);
    let response = [6.9, 2.2, 5.0, 1.5, 7.1, 3.0, 3.8, 1.1];
    let weights = [1.0, 2.0, 0.5, 1.0, 1.5, 1.0, 2.0, 0.0];
    let (rho, lambda) = (2.0, 0.4);
    let mut system = NormalEquations::new(selected, &weights, rho);
    let (beta, iterations) = fit_admm(&mut system, &response, lambda);

    // Assemble only for the oracle. Use source coordinates and the saved
    // normalization so the reference also checks the transformed raw zeros.
    let raw = fitted.data().to_dense();
    let centers = fitted.normalization().centers().unwrap();
    let scales = fitted.normalization().scales().unwrap();
    let explicit = Mat::from_fn(raw.nrows(), columns.len() + 1, |i, j| {
        if j == 0 {
            1.0
        } else {
            let source = columns[j - 1];
            (raw[(i, source)] - centers[source]) / scales[source]
        }
    });
    let direction = vec![0.5, -2.0, 0.75, 1.0];
    check_system(&mut system, &explicit, &direction);
    let mut signed = weights;
    signed[1] = -12.0;
    check_system(
        &mut NormalEquations::new(selected, &signed, rho),
        &explicit,
        &direction,
    );
    let error = kkt_error(&explicit, &response, &weights, lambda, &beta);
    assert!(error < 1e-8, "KKT residual: {error:e}");
    println!("ADMM: {iterations} updates, KKT residual {error:.2e}, coefficients {beta:.6?}");

    factors::compare()?;
    Ok(())
}
