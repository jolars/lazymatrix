# Backend setup

## Rust backends

The core depends only on `num-traits`. Enable a backend for ready-made matrix
implementations:

```sh
cargo add lazymatrix --features ndarray
cargo add ndarray@0.17
```

| Feature    | Storage                                 | Backend release selected |
| ---------- | --------------------------------------- | ------------------------ |
| `faer`     | Dense, CSC, and CSR sparse matrices     | faer 0.24                |
| `nalgebra` | Dense, CSC, and CSR sparse matrices     | nalgebra 0.35            |
| `ndarray`  | Dense arrays and views                  | ndarray 0.17             |
| `sprs`     | CSC and CSR sparse matrices             | sprs 0.11                |
| `zarrs`    | Synchronous two-dimensional Zarr arrays | zarrs 0.23               |

Match your direct backend dependency to the selected release. Versioned features
such as `nalgebra_v0_34` select an older supported release line. See the
[README](https://github.com/jolars/lazymatrix#matrix-backends) for supported
releases.

## Compiler requirements

The core supports Rust 1.84. Backend dependencies can require a newer compiler.
sprs 0.11.4 requires Rust 1.85, while sprs 0.11.5 and newer require Rust 1.88.
For Rust 1.85 through 1.87, select sprs 0.11.4 using
`cargo update --package sprs --precise 0.11.4`. The `nalgebra` feature requires
Rust 1.89. The `zarrs` feature requires Rust 1.91; `zarrs_v0_22` retains Rust
1.87 support.

## Parallel fitting and products

Enable the `parallel` feature to let LazyMatrix use Rayon automatically. Use
`MatrixShape::with_execution` to opt out for a matrix. For example, when
cross-validation runs several folds concurrently, keep each fold's matrix
operations on its own thread. The full-data refit can use the whole pool.

```rust
use lazymatrix::{ColumnNormalization, Execution, MatrixShape};

let recipe = ColumnNormalization::standardize();
let fold = (&training).with_execution(Execution::serial());
let design = recipe.fit_apply(fold)?;

let refit = recipe.fit_apply(&data)?;
```

The adapter owns the handle you pass in. Use a reference to share the same
data between fits. You can also configure an already fitted operator without
refitting. The policy stays with the handle, so you can reuse fitted parameters
with a different policy.

With `parallel`, ordinary fitting can split large scans on dense faer,
nalgebra, and ndarray matrices and on CSC faer, nalgebra-sparse, and sprs
matrices. Large weighted Gram products and dense faer batched products without
lazy centering can also use Rayon. Eligible Zarr scans can overlap the next
serial read and decode with computation on the current chunk.

`Execution::default()` selects the same automatic behavior as an unwrapped
matrix. `Execution::serial()` disables parallel work scheduled by LazyMatrix.
Both settings are available without the `parallel` feature.

Cargo can enable `parallel` through any dependency that uses the same LazyMatrix
release. To set a Rayon worker budget, run the workload inside
`rayon::ThreadPool::install` on a pool sized by the application. Configure
BLAS threads separately.

## Optional BLAS acceleration

Enable `ndarray-blas` for ndarray 0.17, or use `ndarray_v0_15-blas`,
`ndarray_v0_16-blas`, or `ndarray_v0_17-blas` to select a specific release:

```sh
cargo add lazymatrix --features ndarray-blas
cargo add ndarray@0.17
```

Your application must select and link a BLAS provider. LazyMatrix selects no
provider, so these features work with an application's existing BLAS setup. For
a system LP64 OpenBLAS installation, link the application with:

```sh
RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-l openblas" cargo run
```

For a provider in a nonstandard directory, add its library search path and
configure the runtime loader. In this checkout, the devenv environment supplies
`OPENBLAS_LP64_LIB`; `task test:blas` uses it to set both paths and tests every
supported ndarray release. Without that variable, the task links system
OpenBLAS. `task test` runs the backend suites without requiring a BLAS provider.
Running `cargo test --all-features` directly requires a provider at link time.

BLAS threading is controlled by the provider independently of `parallel`.
For OpenBLAS, set `OPENBLAS_NUM_THREADS` and `OMP_NUM_THREADS` when controlling
threads.

BLAS accelerates uncentered `f32` and `f64` vector and batched products, eager
products, and finite weighted Gram products when memory layouts permit.
Centered lazy products use Rust kernels to preserve small differences between
values with large offsets.

## Python installation

```sh
pip install lazymatrix
```

Python 3.11 or newer is required. Prebuilt wheels are available for Linux
x86_64, macOS on Intel and Apple silicon, and Windows x86_64. Installing from
source also requires Rust 1.89 or newer. The Python package includes its native
extension; Cargo backend features apply to Rust consumers.

### PyTorch adapter

```sh
pip install "lazymatrix[torch]"
```

PyTorch 2.9 or newer is required. Use [PyTorch's installation
instructions](https://pytorch.org/get-started/locally/) when you need a particular
CUDA build. The base LazyMatrix package does not require or import PyTorch.
See [using normalized matrices](/guide/matrix-operations#use-a-pytorch-first-layer)
for a training example.
