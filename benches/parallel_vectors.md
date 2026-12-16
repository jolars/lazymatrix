# Parallel vector products

The [benchmark](parallel_vectors.rs) measures row-major ndarray forward products
and sprs CSC transpose products with reusable contiguous vectors. It runs each
case inside a Rayon pool with one, two, four, or eight workers. The one-worker
case uses the serial kernel. Timings exclude matrix construction, pool startup,
and creation of the column normalization parameters.

The inputs use `f64`, with no BLAS provider enabled. Centered cases use an
explicit center of one for every column. The smaller CSC fixture stores every
other row in each column. The first quarter of the larger CSC fixture uses the
same density, and the remaining columns store one row in 64.

## Results

Times are in microseconds on an AMD Ryzen 9 7900 with Rust 1.98.1, ndarray
0.17.2, and sprs 0.11.6. Each estimate uses 15 Criterion samples after a 100 ms
warmup, with a target measurement time of 300 ms.

  | Product                | Shape          | Normalization | 1 worker | 2 workers | 4 workers | 8 workers |
  | ---------------------- | -------------- | ------------- | -------: | --------: | --------: | --------: |
  | ndarray forward        | 4,096 × 64     | Raw           |     38.5 |      20.8 |      16.2 |      11.9 |
  | ndarray forward        | 4,096 × 64     | Centered      |    250.2 |      63.5 |      35.3 |      26.2 |
  | ndarray forward        | 32,768 × 512   | Raw           |    2,829 |     2,375 |     1,939 |     2,170 |
  | ndarray forward        | 32,768 × 512   | Centered      |   15,783 |     5,624 |     3,538 |     2,547 |
  | sprs transpose         | 4,096 × 256    | Raw           |    303.4 |     163.2 |      83.0 |      55.0 |
  | sprs transpose         | 4,096 × 256    | Centered      |    310.9 |     171.0 |      84.2 |      60.5 |
  | sprs transpose, skewed | 32,768 × 1,024 | Raw           |    4,940 |     2,699 |     1,629 |     1,209 |
  | sprs transpose, skewed | 32,768 × 1,024 | Centered      |    5,203 |     2,706 |     1,481 |     1,184 |

The centered ndarray path also packs column parameters once per call, so its
speedup includes the effect of packing. The large raw ndarray fixture was
fastest with four workers in this run.

## Reproduce

```sh
cargo bench --locked --features parallel,ndarray_v0_17,sprs_v0_11 --bench parallel_vectors
```
