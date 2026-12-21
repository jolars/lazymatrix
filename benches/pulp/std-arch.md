# Pulp and standard intrinsics

The paired weighted reductions reach the same throughput with explicit
`pulp` vectors and `std::arch` intrinsics on the Ryzen 7 8700G. Both keep
the main loop in packed arithmetic across compiler configurations. For
this x86 kernel, either API is fast enough to choose based on dependency
and maintenance cost. A shared implementation for additional architectures
would be a separate benefit of `pulp`.

## Kernel timings

The table gives the median paired change in time for `std::arch` relative to
explicit `pulp` across SIMD-eligible shapes. Negative values favor standard
intrinsics. These measurements use separate release binaries and 16 codegen
units. Combined binaries with one and 16 codegen units provide two additional
comparisons. The data includes the current LazyMatrix implementations and
short inputs that take the fallback paths.
[Per-shape medians and quartiles](std-arch-summary.csv) · [Paired samples](std-arch-samples.csv)

| Kernel | Generic `f32` | Generic `f64` | Native `f32` | Native `f64` |
| --- | ---: | ---: | ---: | ---: |
| Raw dot | +0.1% | −1.3% | +0.6% | −2.6% |
| Centered dot | +0.7% | +0.6% | −0.2% | +0.1% |
| Checked scaled addition | −0.7% | −0.2% | −2.2% | −2.3% |
| Weighted sum and squared norm | +0.5% | +0.1% | 0.0% | −0.1% |
| Weighted Gram panel | +11.5% | +10.5% | +0.3% | −3.8% |

### Weighted reductions

For a cache-resident matrix with 536 rows and 64 columns, these are
median nanoseconds per column in the separate binaries.

| Target | Type | Current | `pulp` | `std::arch` |
| --- | --- | ---: | ---: | ---: |
| Generic x86-64 | `f32` | 152.06 | 46.53 | 46.53 |
| Generic x86-64 | `f64` | 161.03 | 123.76 | 124.04 |
| Native | `f32` | 46.00 | 45.69 | 45.74 |
| Native | `f64` | 121.70 | 121.64 | 121.41 |

The generic `f32` paired time difference between explicit implementations
had a middle 50% range of −0.66% to +0.85%. For `f64` the range ran from
−0.52% to +0.45%. Both hot loops use packed subtract, divide, multiply, and
add instructions and keep the accumulators in registers. In the single-unit
generic build, the production code also runs near 46 ns for `f32`. The two
explicit loops stay near that time in every tested build.

### Gram panels

Both kernels accumulate four input rows per group while keeping each output
entry's original row order. The first intrinsics prototype loaded each
accumulator once and stored it after the fourth update. The earlier `pulp`
loop wrote to the destination after every update. The generic `f64`
disassembly had four stores to the same address per group. Keeping a local
accumulator in the `pulp` loop reduced that to one store.

The separate generic binaries took the following median times per full
off-diagonal panel, in microseconds. The two `pulp` columns come from paired
runs before and after the store change. The standard-intrinsics timings are
from the second run.

| Type | `pulp` before | `pulp` with one store | `std::arch` |
| --- | ---: | ---: | ---: |
| `f32` | 1.62 | 1.07 | 1.18 |
| `f64` | 3.23 | 1.95 | 2.18 |

The generic `pulp` loop retains an advantage on the measured panels.
Rebuilding the intrinsics with the full V3 target-feature list, including
BMI and FMA, changed full-panel times by less than 1% in a separate
six-round test. Native full-panel times were within 1.3% between the APIs.
The benchmark times accumulation into a prepacked tile. It excludes
normalization, packing, and writes to the final Gram matrix.
[V3 feature comparison samples](std-arch-v3-samples.csv)

## Reproduction

The probe builds a temporary copy of the production kernels from
`4518d2b` using Rust 1.100.1 and `pulp` 0.22.3. The array chunks in
`std::arch` use a slice API stabilized in Rust 1.88. Both prototypes use
256-bit registers behind the same cached V3 check, length cutoffs, and
portable fallbacks. They preserve the number of accumulators, the
reduction order, scalar tails, and the fused arithmetic in the `f64` raw
dot. The checked update uses a movemask in `std::arch` and a horizontal
reduction in `pulp`.
[Standard intrinsics](std_arch.rs) · [Pulp vectors](explicit.rs) · [Dispatch experiment](README.md)

Run on x86-64-v3 Linux with `taskset`, GNU binutils, and Python 3. Pick an
available core with `CPU`.

```sh
out=$(mktemp -d)
devenv shell -- env CPU=4 bash benches/pulp/run.sh "$out" std-arch
```

The steady-state samples report nanoseconds per column or panel. Combined
executables run 12 paired rounds, with all execution orders equally frequent.
Separate executables run six paired rounds and verify that only the selected
implementation is linked for the five kernels. For the V3 feature check, the
intrinsics executable was rebuilt with the same target features as
`pulp::x86::V3` on each AVX2 function. The three generic binaries ran all six
process orders. The source change adds `avx,bmi1,bmi2,fma,fxsr,lzcnt,popcnt`
and `sse,sse2,sse3,ssse3,sse4.1,sse4.2` alongside `avx2`.

Both SIMD policies match the production results, including the sign of
zeros, nonfinite classifications, arithmetic on misaligned slices and
tails, and untouched Gram entries. Weighted pairs also check very small,
very large negative, and infinite divisors. Code generation and timings
cover one processor and compiler and exercise the x86-64 V3 path.
