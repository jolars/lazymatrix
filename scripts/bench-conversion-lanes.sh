#!/usr/bin/env bash
# Compare portable conversion, a 32-element probe, and the selected cutoffs.
set -euo pipefail

output=${1:?Specify an output directory.}
mkdir -p "$output"
output=$(realpath "$output")
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
cpu=${PROBE_CPU:-$(python3 -c 'import os; print(min(os.sched_getaffinity(0)))')}
grep -qw avx2 /proc/cpuinfo || { echo "AVX2 required" >&2; exit 1; }
{
    git rev-parse HEAD
    rustc -Vv
    echo "CPU $cpu"
    grep -m1 "^model name" /proc/cpuinfo
} > "$output/host.txt"

# Use the same harness in all three trees. Only the disposable probe lowers
# the f32 cutoff, so the benchmark never needs a public dispatch override.
mkdir "$scratch/base" "$scratch/probe" "$scratch/selected"
git archive 58402fe | tar -x -C "$scratch/base"
cp benches/dense_normalization.rs "$scratch/base/benches/"
git archive HEAD | tar -x -C "$scratch/selected"
cp benches/dense_normalization.rs "$scratch/selected/benches/"
cp src/materialize.rs "$scratch/selected/src/"
cp -R "$scratch/selected/." "$scratch/probe/"
source_file="$scratch/probe/src/materialize.rs"
grep -Fq 'meets_minimum::<F>(len, 64, 32)' "$source_file"
sed -i 's/meets_minimum::<F>(len, 64, 32)/meets_minimum::<F>(len, 32, 32)/' "$source_file"

export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$scratch/target"}
export CRITERION_HOME="$scratch/criterion"
export LAZYMATRIX_LANE_SWEEP=1
for build in base probe selected; do
    tree="$scratch/$build"
    # Cargo can reuse an older tree's binary when archive timestamps predate
    # a shared target directory. Force a fresh crate and benchmark build.
    touch "$tree/src/lib.rs" "$tree/benches/dense_normalization.rs"
    executable=$(cargo bench --manifest-path "$tree/Cargo.toml" --locked --features ndarray_v0_17 \
        --bench dense_normalization --no-run --message-format=json |
        jq -r 'select(.target.name == "dense_normalization" and .executable != null) | .executable')
    cp "$executable" "$scratch/$build.bin"
done
if cmp -s "$scratch/probe.bin" "$scratch/selected.bin"; then
    echo "The probe and selected builds are identical" >&2
    exit 1
fi
for run in base-1 probe-1 selected-1 selected-2 probe-2 base-2; do
    taskset -c "$cpu" "$scratch/${run%-*}.bin" --bench '/(eager|in_place)_(rows|chain|columns)$' \
        --noplot --discard-baseline --output-format bencher > "$output/$run.txt"
done

python3 - "$output" <<'PY'
import csv
from pathlib import Path
import sys

output = Path(sys.argv[1])
names = ["base-1", "probe-1", "selected-1", "selected-2", "probe-2", "base-2"]
runs = []
for name in names:
    times = {}
    for line in (output / f"{name}.txt").read_text().splitlines():
        if line.startswith("test dense_norm/"):
            _, case, _, _, ns, *_ = line.split()
            times[case] = int(ns.replace(",", ""))
    if len(times) != 288:
        raise ValueError(f"{name} produced {len(times)} cases, expected 288")
    runs.append(times)

with (output / "conversion.csv").open("w") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["dtype", "layout", "length", "operation", *[f"{n}_ns" for n in names]])
    for case in runs[0]:
        _, dtype, layout, shape, operation = case.split("/")
        rows, cols = shape.split("x")
        length = cols if layout == "row" else rows
        writer.writerow([dtype, layout, length, operation, *[run[case] for run in runs]])
PY
