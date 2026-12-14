use crate::ndarray_0_17 as ndarray;

const BLAS: bool = cfg!(feature = "ndarray_v0_17-blas");

#[path = "dense.rs"]
mod dense;
#[path = "gram.rs"]
mod gram;
#[path = "matmat.rs"]
mod matmat;
#[path = "vector.rs"]
mod vector;
