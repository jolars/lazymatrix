# Weighted column sums and squared norms

The fused reduction returns both summaries of a column-normalized design in
caller-owned outputs. On canonical CSC storage, finite weights and a zero
background let it visit only stored entries after one check of the weight
vector. For centered columns with suitable weights, the reduction adds the
weights in each gap between stored entries. A table covers aligned blocks of
up to 256 rows. A sum tree handles gaps spanning larger boundaries, keeping
workspace linear in the row count. The direct path handles mixed-sign weights
and arithmetic that could underflow or overflow when grouped.

## CSC kernels

The [kernel benchmark](../weighted_columns.rs) uses 8,192 × 128 sprs CSC
designs with nominal densities of 1%, 8%, and 20%. The separate operations
call `dot_with_sum` and `weighted_norm_squared`, as in baseline Shrinkage IRLS.
The direct gap loop fuses both summaries and visits each implicit row. The
timed calls reuse outputs and scratch, and the fused timing includes building
the range sums from the current weights. Both implementations agree with
direct evaluation within `1e-10` in every column.

Times are medians in microseconds with interquartile ranges over 30 Criterion
samples. Rust 1.98.1 and sprs 0.11.6 ran on logical CPU 10 of an AMD Ryzen 7
8700G.

| Density | Background | Separate (µs) | Direct gaps (µs) | Fused (µs) |
| ------: | ---------- | ------------: | ---------------: | ---------: |
| 1% | Zero | 621.0 [620.7, 621.6] | n/a | 13.2 [13.2, 13.2] |
| 1% | Centered | 620.6 [620.6, 620.7] | 613.9 [613.9, 614.0] | 106.6 [106.4, 107.0] |
| 8% | Zero | 846.0 [774.6, 851.4] | n/a | 83.2 [83.1, 83.2] |
| 8% | Centered | 847.2 [846.6, 847.9] | 719.7 [719.6, 720.2] | 487.0 [486.3, 487.5] |
| 20% | Zero | 1762.0 [1761.6, 1762.9] | n/a | 198.5 [198.4, 198.7] |
| 20% | Centered | 1763.9 [1762.3, 1764.8] | 1472.0 [1470.9, 1473.9] | 1079.7 [1076.7, 1083.1] |

## Complete Shrinkage IRLS fits

Both builds used Shrinkage `fc296d5e20534328f3c9d9d1a3da964fc8a0d9e4`,
Rust 1.100.1, and faer 0.24.4 on the same logical CPU. The baseline uses
LazyMatrix `d94457745ab0eca7e0ef9d04befd80e791bf8638`. The fused build uses this
implementation and the [IRLS patch](shrinkage-irls.patch). The [fit benchmark](check_irls.rs)
uses Shrinkage's 1,024 × 64 binomial fixture, an elastic net penalty, and the
default IRLS stopping tolerance of `1e-6`. The zero-background case retains
the fitted intercept and uses SD scaling with centering disabled. Timing covers
each complete fit, including preprocessing.

Medians and interquartile ranges pool two 30-sample runs per build. Runs were
ordered baseline, fused, fused, baseline.

| Fit | Baseline (µs) | Fused (µs) | Time saved |
| --- | ------------: | ---------: | ---------: |
| Logit, dense | 645.2 [643.4, 645.9] | 616.6 [614.3, 618.5] | 4.4% |
| Logit, centered CSC | 404.9 [404.7, 405.6] | 361.7 [359.2, 365.5] | 10.7% |
| Logit, zero-background CSC | 400.6 [400.5, 400.9] | 261.5 [259.0, 264.8] | 34.7% |
| Probit, centered CSC | 3858.0 [3857.0, 3860.2] | 3786.6 [3773.1, 3792.6] | 1.9% |

Logit fits took four outer steps and four coordinate sweeps. Probit took six
of each. Independent dense calculations matched the reported objectives and
KKT violations within `1e-12`. The largest independently measured KKT
violation was `1.41e-7`.

The Shrinkage `irls_heap` benchmark measured two extra allocations per centered
CSC fit, with the same allocation count for one outer step and a complete fit.
On the 1,024 × 64 logit case, peak live workspace rose from 54.2 to 134.2 KiB.

## Reproduce

Run the [CSC kernel benchmark](../weighted_columns.rs) from LazyMatrix.

```sh
devenv shell -- taskset -c 10 cargo bench --locked --features sprs_v0_11 \
  --bench weighted_columns -- --warm-up-time 0.6 --measurement-time 1 \
  --sample-size 30 --noplot
```

For the complete-fit comparison, use Shrinkage's Rust 1.100.1 toolchain.
The two archived builds use separate Cargo targets and the same benchmark source.

```sh
matrix=$PWD
scratch=$(mktemp -d)
mkdir "$scratch/lazymatrix-base" "$scratch/base" "$scratch/fused"
git archive d94457745ab0eca7e0ef9d04befd80e791bf8638 \
  | tar -xf - -C "$scratch/lazymatrix-base"
for build in base fused; do
  git -C ../shrinkage archive fc296d5e20534328f3c9d9d1a3da964fc8a0d9e4 \
    | tar -xf - -C "$scratch/$build"
  cp benches/weighted_columns/check_irls.rs "$scratch/$build/examples/"
done
git -C "$scratch/fused" apply "$matrix/benches/weighted_columns/shrinkage-irls.patch"
for build in base fused; do
  upstream=$matrix
  if [ "$build" = base ]; then upstream=$scratch/lazymatrix-base; fi
  (
    cd "$scratch/$build"
    cargo build --release --example check_irls --features faer_v0_24 \
      --config "patch.crates-io.lazymatrix.path='$upstream'"
    cargo bench --bench irls_heap --features faer_v0_24 \
      --config "patch.crates-io.lazymatrix.path='$upstream'"
  )
done
for run in base1 fused1 fused2 base2; do
  build=${run%?}
  CRITERION_HOME="$scratch/$run" taskset -c 10 \
    "$scratch/$build/target/release/examples/check_irls" --bench \
    --warm-up-time 0.6 --measurement-time 1 --sample-size 30 --noplot
done
```

The [raw samples](samples.csv) include elapsed nanoseconds and the iteration
count for each Criterion sample.
