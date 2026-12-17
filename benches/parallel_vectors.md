# Parallel vector products

The [benchmark](parallel_vectors.rs) measures row-major ndarray forward
products, CSR forward products, and CSC transpose products with reusable
contiguous vectors. With a faer or nalgebra feature enabled, it also measures
that backend's dense transpose products and sparse vector products. It runs each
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

## CSR forward products

These runs use sprs 0.11.6, nalgebra-sparse 0.12.0, and faer 0.24.4 on eight
physical cores of the same Ryzen 9 7900 (CPUs 4–11). In the smaller fixture,
each row stores every other column. In the larger fixture, the first quarter of
the rows stores every other column and the remaining rows store one in 64.
Centering uses the same fitted column centers as the transpose benchmarks. Times
are in microseconds.

  | Backend  | Shape          | Normalization | 1 worker | 2 workers | 4 workers | 8 workers |
  | -------- | -------------- | ------------- | -------: | --------: | --------: | --------: |
  | sprs     | 4,096 × 256    | Raw           |    247.2 |     117.2 |      62.6 |      35.4 |
  | sprs     | 4,096 × 256    | Centered      |    248.5 |     118.8 |      65.7 |      54.2 |
  | sprs     | 32,768 × 1,024 | Raw           |    3,060 |     1,481 |     831.3 |     839.4 |
  | sprs     | 32,768 × 1,024 | Centered      |    3,081 |     1,491 |     916.2 |     867.4 |
  | nalgebra | 4,096 × 256    | Raw           |    287.9 |     164.1 |     130.7 |      74.5 |
  | nalgebra | 4,096 × 256    | Centered      |    312.6 |     158.0 |     130.9 |      49.1 |
  | nalgebra | 32,768 × 1,024 | Raw           |    3,195 |     1,649 |     1,541 |     873.8 |
  | nalgebra | 32,768 × 1,024 | Centered      |    3,168 |     1,634 |     1,092 |     819.9 |
  | faer     | 4,096 × 256    | Raw           |    302.9 |     154.3 |      89.3 |      46.0 |
  | faer     | 4,096 × 256    | Centered      |    302.1 |     158.2 |     130.2 |      50.9 |
  | faer     | 32,768 × 1,024 | Raw           |    2,973 |     1,619 |     976.9 |     912.4 |
  | faer     | 32,768 × 1,024 | Centered      |    3,011 |     1,606 |     1,084 |     878.4 |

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

To run the CSR cases with the recorded CPU affinity:

```sh
taskset --cpu-list 4-11 cargo bench --locked --features parallel,ndarray_v0_17,sprs_v0_11,nalgebra_v0_35,faer_v0_24 --bench parallel_vectors -- csr_forward
```

## Borrowed views

The [borrowed-view cases](parallel_vectors/borrowed.rs) use an 8,192 × 384
row-major ndarray design and its sprs CSC and CSR forms with about 8.6% stored
entries. Column selections take 4 or 192 columns in indexed order. Indexed row
views take 64 or 4,096 odd-numbered rows. Rectangles cover 64 × 32 or 4,096 × 256
cells at nonzero offsets. CSC and CSR indexed-row products use raw values, and
the other cases use fitted centering and scaling.

Each case reuses contiguous inputs and outputs, and the harness checks equality
with serial execution before timing. The one-worker configuration explicitly
uses `Execution::serial()`. Both builds used Rust 1.98.1 and logical CPUs 4–11
on an AMD Ryzen 9 7900. The baseline uses LazyMatrix `b4288b3` and the same
benchmark source. Timings are medians in microseconds over 20 Criterion samples
with a 200 ms warmup and a 500 ms target measurement time.

The CSC indexed-row product still visits the stored entries in every column
when selecting 64 rows. That scan supplies enough work for multiple workers.
The smaller dense products and the smaller CSR and CSC rectangles stay below
parallel dispatch thresholds.

| Product | Small baseline | Small, 4 workers | Small, 8 workers | Large baseline | Large, 4 workers | Large, 8 workers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Column selection, dense transpose | 31.63 | 32.14 | 34.04 | 1,533.56 | 413.70 | 244.99 |
| Column selection, CSC transpose | 4.77 | 5.46 | 4.88 | 130.01 | 38.41 | 28.38 |
| Indexed rows, dense forward | 35.24 | 35.70 | 35.91 | 4,830.15 | 453.34 | 256.79 |
| Indexed rows, CSC transpose | 735.22 | 232.93 | 241.30 | 2,417.73 | 633.98 | 634.12 |
| Indexed rows, CSR forward | 6.90 | 7.03 | 7.08 | 441.16 | 85.86 | 55.54 |
| Submatrix, dense forward | 2.56 | 2.66 | 2.64 | 1,130.80 | 304.96 | 291.11 |
| Submatrix, dense transpose | 2.26 | 2.24 | 2.24 | 1,957.23 | 561.00 | 323.96 |
| Submatrix, CSC transpose | 9.63 | 8.03 | 9.79 | 450.52 | 82.20 | 47.15 |
| Submatrix, CSR forward | 1.55 | 1.73 | 1.76 | 410.98 | 127.04 | 52.07 |

Baseline times use the eight-worker pool. For eight-worker column-selection
transpose, the interquartile ranges on the large fixture were 241.2–250.3 µs
for dense and 27.9–29.0 µs for CSC. The dense indexed-row forward kernel
gains from both parallel execution and traversing the row-major design by row.
The small CSR rectangle took about 0.2 µs longer than the baseline.

### Reproduce the borrowed-view comparison

Run from the LazyMatrix checkout.

```sh
devenv shell -- taskset -c 4-11 cargo bench --locked \
  --features parallel,ndarray_v0_17,sprs_v0_11 --bench parallel_vectors \
  -- borrowed_products/ --warm-up-time 0.2 --measurement-time 0.5 --sample-size 20 --noplot
```

To compare with the baseline, build the same harness against the archived
revision in a separate Cargo target directory.

```sh
scratch=$(mktemp -d "$PWD/target/borrowed-products.XXXXXX")
mkdir "$scratch/src"
git archive b4288b3cb794b91d6b2a53c46e5d535ec1985d6a | tar -xf - -C "$scratch/src"
mkdir -p "$scratch/src/benches/parallel_vectors"
cp benches/parallel_vectors.rs "$scratch/src/benches/"
cp benches/parallel_vectors/borrowed.rs "$scratch/src/benches/parallel_vectors/"
CRITERION_HOME="$scratch/criterion" devenv shell -- taskset -c 4-11 cargo bench --locked \
  --manifest-path "$scratch/src/Cargo.toml" --target-dir "$scratch/build" \
  --features parallel,ndarray_v0_17,sprs_v0_11 --bench parallel_vectors \
  -- borrowed_products/ --warm-up-time 0.2 --measurement-time 0.5 --sample-size 20 --noplot
```

## Dense layouts and strided operands

The [dense layout cases](parallel_vectors/dense_layouts.rs) cover column-major
faer and nalgebra forward products and centered, scaled ndarray transpose in
both layouts. The kernels split independent output ranges and traverse the
matrix in its native layout. Ndarray also splits mutable strided output views
without copying vector entries. The benchmark tests 2,048 × 64, 4,096 × 128,
and 16,384 × 512 matrices. The smallest fixture falls below the Rayon cutoff.

These measurements use faer 0.24.4, nalgebra 0.35.0, ndarray 0.17.2, and Rust
1.98.1 on CPUs 4–11 of an AMD Ryzen 9 7900. Each result uses 20 Criterion
samples, a 200 ms warmup, and a 500 ms target measurement time. The baseline
uses LazyMatrix `61823c1`. The table gives medians and interquartile ranges in
microseconds on the 16,384 × 512 fixture, with an eight-worker pool in both
builds. All six cases use contiguous vectors.

| Product | Baseline (µs) | Parallel (µs) | Speedup |
| --- | ---: | ---: | ---: |
| faer forward, raw | 4,775 [4,636–4,931] | 1,566 [1,532–1,759] | 3.0× |
| faer forward, standardized | 6,278 [6,042–6,451] | 1,757 [1,711–2,755] | 3.6× |
| nalgebra forward, raw | 4,548 [4,474–4,724] | 1,457 [1,418–1,646] | 3.1× |
| nalgebra forward, standardized | 5,719 [5,268–5,923] | 1,682 [1,649–1,729] | 3.4× |
| ndarray transpose, row-major | 11,168 [11,110–11,296] | 2,829 [2,716–4,051] | 3.9× |
| ndarray transpose, column-major | 9,224 [9,197–9,246] | 1,654 [1,415–2,085] | 5.6× |

The strided transpose fixture reads every second input entry in reverse order
and writes every second output entry. Packing times include copying the input
and scattering the output on each call. The allocated case also creates both
buffers on each call. Direct traversal had lower medians in both layouts at
4,096 × 128. At 16,384 × 512 the interquartile ranges overlap, so the kernel
uses direct traversal for strided operands.

| Matrix layout and shape | Direct (µs) | Reused packing (µs) | Allocated packing (µs) |
| --- | ---: | ---: | ---: |
| Row-major, 4,096 × 128 | 48.2 [47.7–48.8] | 52.5 [52.0–53.0] | 59.4 [59.1–59.8] |
| Column-major, 4,096 × 128 | 71.6 [71.3–72.7] | 80.5 [77.5–136.8] | 81.6 [81.1–82.4] |
| Row-major, 16,384 × 512 | 2,567 [2,459–3,447] | 2,616 [2,475–3,625] | 2,818 [2,672–3,149] |
| Column-major, 16,384 × 512 | 1,813 [1,450–2,226] | 1,859 [1,655–2,473] | 1,743 [1,566–1,904] |

### Reproduce the dense layout comparison

```sh
devenv shell -- taskset -c 4-11 cargo bench --locked \
  --features parallel,ndarray_v0_17,sprs_v0_11,nalgebra_v0_35,faer_v0_24 \
  --bench parallel_vectors -- 'dense_layout/.*(4096x128|16384x512)/.*/8$' \
  --warm-up-time 0.2 --measurement-time 0.5 --sample-size 20 --noplot
```

For the baseline, copy the harness into an archive of
`61823c129139d26e7c313caa99ff42290a8439fc` and use a separate Cargo target.

```sh
scratch=$(mktemp -d "$PWD/target/dense-layouts.XXXXXX")
mkdir "$scratch/src"
git archive 61823c129139d26e7c313caa99ff42290a8439fc | tar -xf - -C "$scratch/src"
cp benches/parallel_vectors.rs "$scratch/src/benches/"
cp benches/parallel_vectors/dense_layouts.rs "$scratch/src/benches/parallel_vectors/"
CRITERION_HOME="$scratch/criterion" devenv shell -- taskset -c 4-11 cargo bench --locked \
  --manifest-path "$scratch/src/Cargo.toml" --target-dir "$scratch/build" \
  --features parallel,ndarray_v0_17,sprs_v0_11,nalgebra_v0_35,faer_v0_24 \
  --bench parallel_vectors -- 'dense_layout/.*(4096x128|16384x512)/.*/8$' \
  --warm-up-time 0.2 --measurement-time 0.5 --sample-size 20 --noplot
```

## Sparse scatter products

The [scatter benchmark](sparse_scatter.rs) compares CSC forward and CSR
transpose products. The CSR fixture represents the transpose of the CSC
fixture, so both products traverse the same compressed arrays in native order.
The uniform fixtures store the same number of entries in every CSC column or
CSR row. The skewed fixtures place 75% of the entries in the first quarter of
those vectors and keep the total entry count fixed.

The prototype splits the stored vectors either by outer index or by cumulative
stored-entry count. Both variants accumulate private dense outputs and merge
those outputs in order. A third prototype partitions the destination and uses
binary searches in the sorted index arrays to find each worker's entries. It
requires no partial output buffers and repeats the outer traversal per worker.

### Strategy comparison

Times are medians in microseconds on logical CPUs 4–11 of an AMD Ryzen 9 7900
with Rust 1.98.1 and sprs 0.11.6. Each result uses 15 Criterion samples, a 150 ms
warmup, and a 400 ms target measurement time. The parallel prototypes request
an eight-worker pool. The widest output caps the partial-buffer strategies at
four actual tasks. Prototype times include allocating, clearing, and merging
the buffers.

| Output × input | Distribution | Serial CSC | Equal outer ranges | Stored-entry ranges | Output ranges |
| --- | --- | ---: | ---: | ---: | ---: |
| 4,096 × 256 | Uniform | 6.1 | 37.5 | 38.5 | 11.9 |
| 4,096 × 256 | Skewed | 6.0 | 39.0 | 35.2 | 10.4 |
| 32,768 × 2,048 | Uniform | 460.1 | 391.5 | 270.4 | 407.3 |
| 32,768 × 2,048 | Skewed | 456.7 | 453.1 | 279.6 | 244.0 |
| 262,144 × 4,096 | Uniform | 4,108.5 | 2,230.1 | 2,247.8 | 2,444.8 |
| 262,144 × 4,096 | Skewed | 3,724.9 | 3,600.0 | 1,450.2 | 1,615.3 |

Across runs, equal outer ranges lost more time on the widest skewed fixture.
Output ranges were fastest on some skewed fixtures and slowest on the widest
uniform fixture. The production kernel balances by stored entries and caps
private buffers at 8 MiB per call. Its dispatch also limits tasks by stored
entries and output length. On these `f64` fixtures the eight-worker pool uses
no partial buffers for 4,096 outputs, four 256 KiB buffers for 32,768 outputs,
and four 2 MiB buffers for 262,144 outputs. A single unusually long outer vector
constrains the balance because splits stay between stored vectors.

### Backend results

These `f64` measurements use the same commands and fixtures, faer 0.24.4,
nalgebra 0.35.0, and nalgebra-sparse 0.12.0. The backend calls compare
`Execution::serial()` with default execution in an eight-worker pool.
The timings include the finite-arithmetic checks and scratch allocation.
Products with spare capacity in faer, unsuitable arithmetic, or insufficient
work use the native traversal. The backend keeps its multiplication order
inside each task. The merge can change rounding across tasks.

| Output × input | Distribution | Backend | CSC forward serial → auto (µs) | CSR transpose serial → auto (µs) |
| --- | --- | --- | ---: | ---: |
| 32,768 × 2,048 | Uniform | sprs | 460 → 292 | 448 → 318 |
| 32,768 × 2,048 | Uniform | faer | 443 → 316 | 435 → 282 |
| 32,768 × 2,048 | Uniform | nalgebra | 1,675 → 318 | 1,678 → 182 |
| 32,768 × 2,048 | Skewed | sprs | 457 → 315 | 462 → 285 |
| 32,768 × 2,048 | Skewed | faer | 440 → 704 | 913 → 303 |
| 32,768 × 2,048 | Skewed | nalgebra | 1,631 → 323 | 1,627 → 325 |
| 262,144 × 4,096 | Uniform | sprs | 4,109 → 2,354 | 4,082 → 2,712 |
| 262,144 × 4,096 | Uniform | faer | 3,922 → 2,111 | 3,944 → 2,242 |
| 262,144 × 4,096 | Uniform | nalgebra | 8,707 → 2,166 | 8,614 → 2,188 |
| 262,144 × 4,096 | Skewed | sprs | 3,725 → 2,257 | 3,738 → 1,482 |
| 262,144 × 4,096 | Skewed | faer | 3,578 → 2,799 | 3,580 → 2,178 |
| 262,144 × 4,096 | Skewed | nalgebra | 8,465 → 2,940 | 8,550 → 1,467 |

For the widest skewed sprs CSR case, the interquartile range was
3,725–3,951 µs serial and 1,460–1,567 µs with automatic execution. Faer's
32,768-row skewed CSC case was slower with automatic execution in the table
run. A 20-sample rerun measured 437 µs serial and 280 µs with automatic
execution for CSC, and 430 µs and 314 µs for CSR. Nalgebra's speedup includes
replacing its native sparse-dense multiplication loop with a vector-specific
loop. The 4,096-row backend products stayed serial in both configurations.

```sh
devenv shell -- taskset -c 4-11 cargo bench --locked \
  --features parallel,sprs_v0_11,faer_v0_24,nalgebra_v0_35 --bench sparse_scatter \
  -- 'scatter/.*(serial|/8)$' --warm-up-time 0.15 --measurement-time 0.4 --sample-size 15 --noplot
```
