# Parallel vector products

The [benchmark](parallel_vectors.rs) measures row-major ndarray forward products
and sprs CSC transpose products with reusable contiguous vectors. With a faer or
nalgebra feature enabled, it also measures that backend's dense and CSC
transpose products. It runs each case inside a Rayon pool with one, two, four,
or eight workers. The one-worker case uses the serial kernel. Timings exclude
matrix construction, pool startup, and creation of the column normalization
parameters.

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

## Nalgebra

The nalgebra 0.35.0 and nalgebra-sparse 0.12.0 measurements use the same shapes,
sparse patterns, sampling settings, and CPU. Times are in microseconds.

  | Product               | Shape          | Normalization | 1 worker | 2 workers | 4 workers | 8 workers |
  | --------------------- | -------------- | ------------- | -------: | --------: | --------: | --------: |
  | Dense transpose       | 4,096 × 64     | Raw           |    158.8 |      80.2 |      40.8 |      23.8 |
  | Dense transpose       | 4,096 × 64     | Centered      |    154.9 |      81.0 |      39.9 |      23.7 |
  | Dense transpose       | 32,768 × 512   | Raw           |   12,249 |     6,178 |     3,556 |     2,062 |
  | Dense transpose       | 32,768 × 512   | Centered      |   13,765 |     6,562 |     3,641 |     1,994 |
  | CSC transpose         | 4,096 × 256    | Raw           |    307.4 |     150.6 |      79.9 |      45.0 |
  | CSC transpose         | 4,096 × 256    | Centered      |    307.9 |     150.2 |      79.8 |      45.3 |
  | CSC transpose, skewed | 32,768 × 1,024 | Raw           |    4,537 |     2,384 |     1,344 |       897 |
  | CSC transpose, skewed | 32,768 × 1,024 | Centered      |    4,737 |     2,343 |     1,294 |     1,051 |

## Faer

Faer 0.24.4 uses the same fixtures, sampling settings, and CPU. Times are in
microseconds.

  | Product               | Shape          | Normalization | 1 worker | 2 workers | 4 workers | 8 workers |
  | --------------------- | -------------- | ------------- | -------: | --------: | --------: | --------: |
  | Dense transpose       | 4,096 × 64     | Raw           |    145.8 |      74.8 |      45.7 |      23.4 |
  | Dense transpose       | 4,096 × 64     | Centered      |    191.4 |      74.4 |      41.9 |      23.5 |
  | Dense transpose       | 32,768 × 512   | Raw           |   12,735 |     6,100 |     3,590 |     2,452 |
  | Dense transpose       | 32,768 × 512   | Centered      |   16,842 |     6,205 |     3,690 |     2,213 |
  | CSC transpose         | 4,096 × 256    | Raw           |    294.4 |     153.2 |      80.1 |      46.8 |
  | CSC transpose         | 4,096 × 256    | Centered      |    300.8 |     155.4 |      82.4 |      48.2 |
  | CSC transpose, skewed | 32,768 × 1,024 | Raw           |    4,829 |     2,563 |     1,491 |     1,167 |
  | CSC transpose, skewed | 32,768 × 1,024 | Centered      |    5,360 |     2,696 |     1,691 |     1,179 |

The parallel dense kernel also packs the centering and scaling parameters once
per call, including that cost in the timings.

## Reproduce

```sh
cargo bench --locked --features parallel,ndarray_v0_17,sprs_v0_11 --bench parallel_vectors
```

To run the nalgebra cases:

```sh
cargo bench --locked --features parallel,ndarray_v0_17,sprs_v0_11,nalgebra_v0_35 --bench parallel_vectors -- nalgebra
```

To run the faer cases:

```sh
cargo bench --locked --features parallel,ndarray_v0_17,sprs_v0_11,faer_v0_24 --bench parallel_vectors -- faer
```
