//! Storage-generic primitives used by a future SLOPE solver.
//!
//! Run with: `cargo run --example slope_primitives --features faer`

#[path = "../tests/common/backend_aliases.rs"]
mod backend_aliases;
use backend_aliases::*;

use faer::linalg::solvers::Solve;
use faer::sparse::{SparseColMat, Triplet};
use faer::{Col, Mat, Side};
use lazymatrix::{
    ColumnNormalizationParams, Columns, LazyMatrix, LogicalColumn, MatrixErrorType, RawColumns,
    WeightedGramWorkspace,
};

fn coordinate_derivatives<X: Columns<f64>>(
    matrix: &X,
    j: usize,
    residual: &[f64],
    weights: &[f64],
) -> (f64, f64) {
    let column = matrix.column(j);
    (
        column.weighted_dot(residual, weights),
        column.weighted_norm_squared(weights),
    )
}

fn add_active_column<X: Columns<f64>>(
    matrix: &X,
    j: usize,
    coefficient: f64,
    predictor: &mut [f64],
) {
    matrix.column(j).scaled_add_to(coefficient, predictor);
}

fn check_slope_newton<M>(matrix: &LazyMatrix<M>, weights: &[f64; 4])
where
    M: RawColumns<f64> + MatrixErrorType<Error = std::convert::Infallible>,
{
    // At the proximal input [4, -3, 1.5] in selection order, subtracting
    // [3, 1, 1] from sorted magnitudes gives [1, 2, 0.5]. Pooling the first
    // two gives magnitudes [1.5, 1.5, 0.5]. The Jacobian on this face is QQᵀ,
    // with one signed unit vector per positive block.
    let columns = [2, 0, 1];
    let selected = matrix.select_columns(&columns);
    let sign = 1.0 / 2.0_f64.sqrt();
    let q = faer::mat![[sign, 0.0], [-sign, 0.0], [0.0, 1.0]];
    let mut gram = Mat::zeros(3, 3);
    selected
        .weighted_gram_with_workspace(weights, &mut gram, &mut WeightedGramWorkspace::new())
        .unwrap();
    let sigma = 0.75;
    let mut reduced = q.transpose() * &gram * &q;
    for j in 0..2 {
        reduced[(j, j)] += 1.0 / sigma;
    }

    // Solve the dual Newton equation (I + sigma BBᵀ) d = rhs with
    // B = sqrt(W) A Q. Woodbury needs only the two-by-two system above.
    let rhs = faer::col![0.5, -0.75, 0.25, 1.0];
    let weighted_rhs = Col::from_fn(4, |i| weights[i].sqrt() * rhs[i]);
    let mut selected_rhs = Col::zeros(3);
    selected
        .mat_transpose_vec_into(&weighted_rhs, &mut selected_rhs)
        .unwrap();
    let correction = reduced
        .llt(Side::Lower)
        .unwrap()
        .solve(q.transpose() * &selected_rhs);
    let mut adjustment = Col::zeros(4);
    selected
        .matvec_into(&(&q * &correction), &mut adjustment)
        .unwrap();
    let step = Col::from_fn(4, |i| rhs[i] - weights[i].sqrt() * adjustment[i]);

    // Apply the original three-coordinate Jacobian directly to check the solve.
    let a = Mat::from_fn(4, 3, |i, j| weights[i].sqrt() * selected.column(j).get(i));
    let z = a.transpose() * &step;
    let pooled = (z[0] - z[1]) / 2.0;
    let projected = Col::from_fn(3, |j| [pooled, -pooled, z[2]][j]);
    let residual = &step + (&a * &projected) * faer::Scale(sigma) - &rhs;
    assert!(residual.norm_max() < 1e-12);
}

fn main() {
    let dense = Mat::from_fn(4, 3, |i, j| {
        let values = [
            [1.0, 0.0, 2.0],
            [0.0, -1.0, 0.0],
            [3.0, 0.0, 4.0],
            [0.0, 2.0, 0.0],
        ];
        values[i][j]
    });
    let triplets = [
        Triplet::new(0, 0, 1.0),
        Triplet::new(2, 0, 3.0),
        Triplet::new(1, 1, -1.0),
        Triplet::new(3, 1, 2.0),
        Triplet::new(0, 2, 2.0),
        Triplet::new(2, 2, 4.0),
    ];
    let sparse = SparseColMat::try_new_from_triplets(4, 3, &triplets).unwrap();
    let params = ColumnNormalizationParams::from_parts(
        3,
        Some(vec![1.0, 0.25, 1.5]),
        Some(vec![2.0, 1.5, 0.5]),
    );
    let dense = LazyMatrix::from_parts(dense, params.clone());
    let sparse = LazyMatrix::from_parts(sparse, params);
    let residual = [1.0, -0.5, 2.0, 0.25];
    let weights = [0.5, 1.0, 1.5, 2.0];

    for j in 0..dense.ncols() {
        let dense_derivatives = coordinate_derivatives(&dense, j, &residual, &weights);
        let sparse_derivatives = coordinate_derivatives(&sparse, j, &residual, &weights);
        approx::assert_abs_diff_eq!(dense_derivatives.0, sparse_derivatives.0, epsilon = 1e-12);
        approx::assert_abs_diff_eq!(dense_derivatives.1, sparse_derivatives.1, epsilon = 1e-12);
    }

    let mut dense_predictor = vec![0.0; dense.nrows()];
    let mut sparse_predictor = vec![0.0; sparse.nrows()];
    add_active_column(&dense, 2, -0.75, &mut dense_predictor);
    add_active_column(&sparse, 2, -0.75, &mut sparse_predictor);
    for (dense_value, sparse_value) in dense_predictor.iter().zip(&sparse_predictor) {
        approx::assert_abs_diff_eq!(dense_value, sparse_value, epsilon = 1e-12);
    }

    check_slope_newton(&dense, &weights);
    check_slope_newton(&sparse, &weights);
    println!("dense and sparse SLOPE column primitives and Newton residuals agree");
}
