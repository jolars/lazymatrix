//! Keep this check in its own process. Initializing Rayon deliberately at
//! the end detects even a worker-count query during a serial operation.
#![cfg(all(
    feature = "parallel",
    any(
        feature = "faer_all",
        feature = "nalgebra_all",
        feature = "ndarray_all",
        feature = "sprs_all"
    )
))]

#[path = "common/backend_aliases.rs"]
mod backend_aliases;

#[cfg(feature = "faer_all")]
use lazymatrix::{
    ColumnNormalization, MatMat, MatTransposeMat, MatTransposeVec, MatVec, Transpose,
    WeightedGramInto, WithIntercept,
};
use lazymatrix::{Execution, LazyMatrix, MatrixShape};

#[cfg(feature = "ndarray_all")]
fn check_serial_batch_defaults<M, F>(matrix: M, rhs: &impl lazymatrix::MatrixRead<F>)
where
    F: lazymatrix::Scalar,
    M: lazymatrix::MatMatInto<F> + lazymatrix::MatTransposeMatInto<F>,
    M::Error: std::fmt::Debug,
    backend_aliases::ndarray::Array2<F>: lazymatrix::MatrixOwned<F>,
{
    use lazymatrix::{MatMat, MatMatInto, MatTransposeMat, MatTransposeMatInto, MatrixErrorType};

    // An adapter that uses the default configured methods forwards the
    // restriction through the serial scope rather than an explicit argument.
    struct Adapter<M>(M);
    impl<M: MatrixShape> MatrixShape for Adapter<M> {
        fn nrows(&self) -> usize {
            self.0.nrows()
        }
        fn ncols(&self) -> usize {
            self.0.ncols()
        }
    }
    impl<M: MatrixErrorType> MatrixErrorType for Adapter<M> {
        type Error = M::Error;
    }
    impl<M: MatMatInto<F>, F: lazymatrix::Scalar> MatMatInto<F> for Adapter<M> {
        fn matmat_into<R, O>(&self, rhs: &R, out: &mut O) -> Result<(), Self::Error>
        where
            R: lazymatrix::MatrixRead<F> + ?Sized,
            O: lazymatrix::MatrixRead<F> + lazymatrix::MatrixWrite<F> + ?Sized,
        {
            self.0.matmat_into(rhs, out)
        }
    }
    impl<M: MatTransposeMatInto<F>, F: lazymatrix::Scalar> MatTransposeMatInto<F> for Adapter<M> {
        fn mat_transpose_mat_into<R, O>(&self, rhs: &R, out: &mut O) -> Result<(), Self::Error>
        where
            R: lazymatrix::MatrixRead<F> + ?Sized,
            O: lazymatrix::MatrixRead<F> + lazymatrix::MatrixWrite<F> + ?Sized,
        {
            self.0.mat_transpose_mat_into(rhs, out)
        }
    }

    let operator = Adapter(matrix).with_execution(Execution::serial());
    let transposed = lazymatrix::Transpose::new(&operator).with_execution(Execution::default());
    let forward: backend_aliases::ndarray::Array2<F> = transposed.mat_transpose_mat(rhs).unwrap();
    let _: backend_aliases::ndarray::Array2<F> = transposed.matmat(&forward).unwrap();
}

#[cfg(feature = "faer_all")]
macro_rules! check_serial {
    ($backend:ident) => {{
        use backend_aliases::$backend::Mat;
        let (n, p) = (4096, 64);
        let x = Mat::from_fn(n, p, |i, j| ((i + j) % 17) as f64);
        let recipe = ColumnNormalization::standardize();
        let serial = (&x).with_execution(Execution::serial());
        // A small automatic fit and a forced serial quantile fit should
        // both leave the worker pool untouched.
        recipe.fit(&x.as_ref().subcols(0, 2)).unwrap();
        ColumnNormalization::robust().fit(&serial).unwrap();
        let fitted = recipe.fit_apply(&serial).unwrap();

        let input = backend_aliases::$backend::Col::from_fn(n, |_| 1.0);
        let transpose = fitted.mat_transpose_vec(&input).unwrap();
        approx::assert_abs_diff_eq!(transpose[0], 0.0, epsilon = 1e-8);
        let coefficients = backend_aliases::$backend::Col::from_fn(p, |_| 1.0);
        assert!(fitted.matvec(&coefficients).unwrap()[0].is_finite());

        let nrows = 8192;
        let triplets: Vec<_> = (0..p)
            .flat_map(|j| {
                (0..nrows).map(move |i| backend_aliases::$backend::sparse::Triplet::new(i, j, 1.0))
            })
            .collect();
        let sparse = backend_aliases::$backend::sparse::SparseColMat::try_new_from_triplets(
            nrows, p, &triplets,
        )
        .unwrap();
        let serial = (&sparse).with_execution(Execution::serial());
        let input = backend_aliases::$backend::Col::from_fn(nrows, |_| 1.0);
        assert_eq!(
            serial.mat_transpose_vec(&input).unwrap()[p - 1],
            nrows as f64
        );
        assert_eq!(serial.matvec(&coefficients).unwrap()[0], p as f64);

        let csr = sparse
            .as_ref()
            .transpose()
            .with_execution(Execution::serial());
        assert_eq!(csr.matvec(&input).unwrap()[p - 1], nrows as f64);
        assert_eq!(csr.mat_transpose_vec(&coefficients).unwrap()[0], p as f64);

        let rhs = Mat::from_fn(p, 17, |_, _| 1.0);
        let y: Mat<f64> = fitted.matmat(&rhs).unwrap();
        let _: Mat<f64> = fitted.mat_transpose_mat(&y).unwrap();

        let weights = vec![1.0; n];
        let mut sums = vec![f64::NAN; p];
        let mut squares = sums.clone();
        fitted
            .weighted_column_sums_and_squared_norms_into(&weights, &mut sums, &mut squares)
            .unwrap();
        approx::assert_abs_diff_eq!(sums[0], 0.0, epsilon = 1e-8);
        approx::assert_abs_diff_eq!(squares[0], n as f64, epsilon = 1e-8);
        lazymatrix::WeightedColumnSumsInto::weighted_column_sums_into(&fitted, &weights, &mut sums)
            .unwrap();
        approx::assert_abs_diff_eq!(sums[0], 0.0, epsilon = 1e-8);

        let mut gram = Mat::zeros(p, p);
        fitted.weighted_gram_into(&vec![1.; n], &mut gram).unwrap();
        approx::assert_relative_eq!(gram[(0, 0)], n as f64, epsilon = 1e-8);

        let columns: Vec<_> = (0..p).rev().collect();
        let selected = fitted.select_columns(&columns);
        selected
            .mat_transpose_vec_into(&weights, &mut sums)
            .unwrap();
        approx::assert_abs_diff_eq!(sums[0], 0.0, epsilon = 1e-8);

        let rectangle = fitted.submatrix(0..n, 0..p);
        lazymatrix::MatTransposeVecInto::mat_transpose_vec_into(&rectangle, &weights, &mut sums)
            .unwrap();
        approx::assert_abs_diff_eq!(sums[0], 0.0, epsilon = 1e-8);

        let rows: Vec<_> = (0..n).collect();
        let indexed = lazymatrix::IndexedRows::new(&serial, &rows);
        lazymatrix::MatTransposeVecInto::mat_transpose_vec_into(&indexed, &weights, &mut sums)
            .unwrap();
        assert_eq!(sums[0], n as f64);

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

    #[cfg(feature = "nalgebra_all")]
    {
        use backend_aliases::nalgebra::{DMatrix, DVector};
        use backend_aliases::nalgebra_sparse::CscMatrix;
        use lazymatrix::{MatTransposeVec, MatVec};

        let (n, p) = (4096, 128);
        let x = DMatrix::from_element(n, p, 3.0);
        let centered = LazyMatrix::from_column_parts(&x, Some(vec![2.0; p]), None);
        let serial = (&centered).with_execution(Execution::serial());
        let op = (&serial).with_execution(Execution::default());
        let input = DVector::from_element(n, 1.0);
        assert_eq!(op.mat_transpose_vec(&input).unwrap()[p - 1], 4096.0);
        assert_eq!(
            op.matvec(&DVector::from_element(p, 1.0)).unwrap()[0],
            p as f64
        );

        let rhs = DMatrix::from_element(p, 17, 1.0);
        let y: DMatrix<f64> = lazymatrix::MatMat::matmat(&op, &rhs).unwrap();
        let _: DMatrix<f64> = lazymatrix::MatTransposeMat::mat_transpose_mat(&op, &y).unwrap();

        let x = CscMatrix::try_from_csc_data(
            n,
            p,
            (0..=p).map(|j| j * n).collect(),
            (0..p).flat_map(|_| 0..n).collect(),
            vec![3.0; n * p],
        )
        .unwrap();
        let serial = (&x).with_execution(Execution::serial());
        assert_eq!(serial.mat_transpose_vec(&input).unwrap()[p - 1], 12288.0);
        let coefficients = DVector::from_element(p, 1.0);
        assert_eq!(serial.matvec(&coefficients).unwrap()[0], 384.0);
        let csr = x.transpose_as_csr().with_execution(Execution::serial());
        assert_eq!(csr.matvec(&input).unwrap()[p - 1], 12288.0);
        assert_eq!(csr.mat_transpose_vec(&coefficients).unwrap()[0], 384.0);
    }

    #[cfg(feature = "ndarray_all")]
    {
        use backend_aliases::ndarray::{Array1, Array2};
        use lazymatrix::{MatTransposeVec, MatVec, MatVecScaledInto};
        let x = Array2::from_elem((4096, 128), 3.0);
        let input = Array1::ones(128);
        let centered = LazyMatrix::from_column_parts(&x, Some(vec![2.0; 128]), None);
        let serial = (&centered).with_execution(Execution::serial());
        let op = (&serial).with_execution(Execution::default());
        assert_eq!(op.matvec(&input).unwrap()[0], 128.0);
        assert_eq!(
            op.mat_transpose_vec(&Array1::ones(4096)).unwrap()[0],
            4096.0
        );

        let rhs = Array2::from_elem((128, 17), 1.0);
        let y: Array2<f64> = lazymatrix::MatMat::matmat(&op, &rhs).unwrap();
        let _: Array2<f64> = lazymatrix::MatTransposeMat::mat_transpose_mat(&op, &y).unwrap();
        check_serial_batch_defaults(&centered, &rhs);

        let serial = (&x).with_execution(Execution::serial());
        let mut out = Array1::from_elem(4096, f64::NAN);
        serial
            .matvec_scaled_into(2.0, &input, 0.0, &mut out)
            .unwrap();
        assert_eq!(out[4095], 768.0);
    }

    #[cfg(feature = "sprs_all")]
    {
        use lazymatrix::{MatTransposeVec, MatVec};
        let x = backend_aliases::sprs::CsMat::new_csc(
            (4096, 128),
            (0..=128).map(|j| j * 4096).collect(),
            (0..128).flat_map(|_| 0..4096).collect(),
            vec![3.0; 4096 * 128],
        );
        let serial = (&x).with_execution(Execution::serial());
        let centered = LazyMatrix::from_column_parts(&serial, Some(vec![2.0; 128]), None);
        assert_eq!(
            centered.mat_transpose_vec(&vec![1.0; 4096]).unwrap()[127],
            4096.0
        );
        let csr = x.transpose_view().with_execution(Execution::serial());
        assert_eq!(csr.matvec(&vec![1.0; 4096]).unwrap()[127], 12288.0);
        assert_eq!(serial.matvec(&vec![1.0; 128]).unwrap()[0], 384.0);
        assert_eq!(csr.mat_transpose_vec(&vec![1.0; 128]).unwrap()[0], 384.0);
    }

    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build_global()
        .expect("serial execution initialized the global pool");
}
