//! Keep this check in its own process. Initializing Rayon deliberately at
//! the end detects even a worker-count query during a serial operation.
#![cfg(all(feature = "parallel", feature = "faer_all"))]

#[path = "common/backend_aliases.rs"]
mod backend_aliases;

use lazymatrix::{
    ColumnNormalization, Execution, LazyMatrix, MatMat, MatTransposeMat, MatrixShape, Transpose,
    WeightedGramInto, WithIntercept,
};

macro_rules! check_serial {
    ($backend:ident) => {{
        use backend_aliases::$backend::Mat;
        let (n, p) = (4096, 64);
        let x = Mat::from_fn(n, p, |i, j| ((i + j) % 17) as f64);
        let recipe = ColumnNormalization::standardize();
        let serial = (&x).with_execution(Execution::serial());
        // Neither small inputs nor quantiles should consult the worker pool.
        recipe.fit(&x.as_ref().subcols(0, 2)).unwrap();
        ColumnNormalization::robust().fit(&x).unwrap();
        let fitted = recipe.fit_apply(&serial).unwrap();

        let mut gram = Mat::zeros(p, p);
        fitted.weighted_gram_into(&vec![1.; n], &mut gram).unwrap();
        approx::assert_relative_eq!(gram[(0, 0)], n as f64, epsilon = 1e-8);

        let scaled = LazyMatrix::from_column_parts(&x, None, Some(vec![2.; p]));
        let op = WithIntercept::<_, f64>::new(&scaled).with_execution(Execution::serial());
        let rhs = Mat::from_fn(p + 1, 2, |_, _| 1.);
        let y: Mat<f64> = op.matmat(&rhs).unwrap();
        let t: Mat<f64> = op.mat_transpose_mat(&y).unwrap();
        let view = Transpose::new(&op).with_execution(Execution::default());
        let other: Mat<f64> = view.matmat(&y).unwrap();
        approx::assert_relative_eq!(other[(1, 1)], t[(1, 1)]);
        let mut out = Mat::zeros(p + 1, p + 1);
        op.weighted_gram_into(&vec![1.; n], &mut out).unwrap();
        approx::assert_relative_eq!(out[(0, 0)], n as f64);
    }};
}

#[test]
fn serial_fitting_and_products_leave_rayon_uninitialized() {
    #[cfg(feature = "faer_v0_22")]
    check_serial!(faer_0_22);
    #[cfg(feature = "faer_v0_23")]
    check_serial!(faer_0_23);
    #[cfg(feature = "faer_v0_24")]
    check_serial!(faer_0_24);

    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build_global()
        .expect("serial execution initialized the global pool");
}
