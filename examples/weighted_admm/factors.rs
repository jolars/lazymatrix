use super::faer;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::{factor, solve};
use faer::sparse::linalg::SupernodalThreshold;
use faer::sparse::linalg::cholesky::{
    CholeskySymbolicParams, SymmetricOrdering, factorize_symbolic_cholesky,
};
use faer::sparse::{SparseColMat, Triplet};
use faer::{Conj, Mat, MatMut, Par, Side};
use std::time::Instant;

pub(super) fn compare() -> Result<(), Box<dyn std::error::Error>> {
    // Each synthetic observation covers the intercept and one grid vertex or
    // one edge. The resulting uncentered Gram has a dense intercept border.
    const SIDE: usize = 16;
    let n = 1 + SIDE * SIDE;
    let mut gram = Mat::zeros(n, n);
    let mut add_row = |features: &[usize], weight: f64| {
        for &j in features {
            for &i in features {
                gram[(i, j)] += weight;
            }
        }
    };
    for j in 1..n {
        add_row(&[0, j], 1.0);
        if j % SIDE != 0 {
            add_row(&[0, j, j + 1], 0.5);
        }
        if j + SIDE < n {
            add_row(&[0, j, j + SIDE], 0.75);
        }
    }

    let mut lower = Vec::new();
    for j in 0..n {
        for i in j..n {
            if gram[(i, j)] != 0.0 {
                lower.push(Triplet::new(i, j, gram[(i, j)]));
            }
        }
    }
    let mut sparse = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &lower)?;
    let par = Par::Seq;
    let start = Instant::now();
    let symbolic = factorize_symbolic_cholesky(
        sparse.symbolic(),
        Side::Lower,
        SymmetricOrdering::Amd,
        CholeskySymbolicParams {
            supernodal_flop_ratio_threshold: SupernodalThreshold::FORCE_SIMPLICIAL,
            ..Default::default()
        },
    )?;
    let symbolic_us = start.elapsed().as_secs_f64() * 1e6;
    println!(
        "{n} coefficients: {} lower-triangular entries, {} in sparse L (+{} fill), {} in dense lower triangle",
        lower.len(),
        symbolic.len_val(),
        symbolic.len_val() - lower.len(),
        n * (n + 1) / 2,
    );
    println!("Sparse symbolic analysis: {symbolic_us:.1} us");

    let mut sparse_numeric = vec![0.0; symbolic.len_val()];
    let mut sparse_factor_mem =
        MemBuffer::new(symbolic.factorize_numeric_llt_scratch::<f64>(par, Default::default()));
    let mut sparse_solve_mem = MemBuffer::new(symbolic.solve_in_place_scratch::<f64>(1, par));
    let mut dense_numeric = Mat::zeros(n, n);
    let mut dense_factor_mem = MemBuffer::new(factor::cholesky_in_place_scratch::<f64>(
        n,
        par,
        Default::default(),
    ));
    let mut dense_solve_mem = MemBuffer::new(solve::solve_in_place_scratch::<f64>(n, 1, par));
    let rhs = Mat::from_fn(n, 64, |i, j| ((i + 3 * j) % 17) as f64 / 8.0 - 1.0);
    let mut solutions = Mat::zeros(n, rhs.ncols());

    let mut previous_rho = 0.0;
    for (pass, rho) in [0.5, 1.0, 2.0].into_iter().enumerate() {
        // A new ADMM penalty changes only the slope diagonals. Keep the
        // original CSC indices, ordering, factor storage, and scratch.
        let (pattern, values) = sparse.parts_mut();
        for j in 1..n {
            gram[(j, j)] += rho - previous_rho;
            let diagonal = pattern.col_ptr()[j];
            assert_eq!(pattern.row_idx()[diagonal], j);
            values[diagonal] = gram[(j, j)];
        }
        previous_rho = rho;
        dense_numeric.copy_from(&gram);
        let start = Instant::now();
        factor::cholesky_in_place(
            dense_numeric.as_mut(),
            Default::default(),
            par,
            MemStack::new(&mut dense_factor_mem),
            Default::default(),
        )?;
        let dense_factor_us = start.elapsed().as_secs_f64() * 1e6;
        let dense_solve_us = solve_rhs(&rhs, &mut solutions, |out| {
            solve::solve_in_place_with_conj(
                dense_numeric.as_ref(),
                Conj::No,
                out,
                par,
                MemStack::new(&mut dense_solve_mem),
            );
        });
        assert!((&gram * &solutions - &rhs).norm_max() < 1e-10);

        let start = Instant::now();
        let sparse_factor = symbolic.factorize_numeric_llt(
            &mut sparse_numeric,
            sparse.as_ref(),
            Side::Lower,
            Default::default(),
            par,
            MemStack::new(&mut sparse_factor_mem),
            Default::default(),
        )?;
        let sparse_factor_us = start.elapsed().as_secs_f64() * 1e6;
        let sparse_solve_us = solve_rhs(&rhs, &mut solutions, |out| {
            sparse_factor.solve_in_place_with_conj(
                Conj::No,
                out,
                par,
                MemStack::new(&mut sparse_solve_mem),
            );
        });
        assert!((&gram * &solutions - &rhs).norm_max() < 1e-10);
        // The first pass warms both factorization and solve paths.
        if pass > 0 {
            println!(
                "rho={rho}: numeric LLᵀ dense {dense_factor_us:.1} us, sparse {sparse_factor_us:.1} us. \
                 Solve per RHS dense {dense_solve_us:.1} us, sparse {sparse_solve_us:.1} us."
            );
        }
    }
    Ok(())
}

fn solve_rhs(
    rhs: &Mat<f64>,
    solutions: &mut Mat<f64>,
    mut solve: impl FnMut(MatMut<'_, f64>),
) -> f64 {
    // Include copying each RHS into the reusable solve buffer.
    let start = Instant::now();
    for (source, mut destination) in rhs.col_iter().zip(solutions.col_iter_mut()) {
        destination.copy_from(source);
        solve(destination.as_mat_mut());
    }
    start.elapsed().as_secs_f64() * 1e6 / rhs.ncols() as f64
}
