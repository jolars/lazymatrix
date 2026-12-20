#!/usr/bin/env bash
# Compare portable and dispatched f64 conversion by operation and remainder.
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

mkdir "$scratch/base" "$scratch/selected"
git archive 58402fe | tar -x -C "$scratch/base"
git archive c4c8a0c | tar -x -C "$scratch/selected"
for build in base selected; do
    cp benches/dense_normalization.rs "$scratch/$build/benches/"
done

export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$scratch/target"}
export CRITERION_HOME="$scratch/criterion"
export LAZYMATRIX_LANE_SWEEP=1
for build in base selected; do
    tree="$scratch/$build"
    # Cargo can reuse an older tree's binary when archive timestamps predate
    # a shared target directory. Force a fresh crate and benchmark build.
    touch "$tree/src/lib.rs" "$tree/benches/dense_normalization.rs"
    executable=$(cargo bench --manifest-path "$tree/Cargo.toml" --locked --features ndarray_v0_17 \
        --bench dense_normalization --no-run --message-format=json |
        jq -r 'select(.target.name == "dense_normalization" and .executable != null) | .executable')
    cp "$executable" "$scratch/$build.bin"
    objdump -d -C -Mintel --no-show-raw-insn "$executable" |
        awk '/^[0-9a-f]+ </ {keep = /materialize::normalize_lane/} keep' > "$output/$build.asm"
done
if cmp -s "$scratch/base.bin" "$scratch/selected.bin"; then
    echo "The baseline and selected builds are identical" >&2
    exit 1
fi
for run in base-1 selected-1 selected-2 base-2; do
    taskset -c "$cpu" "$scratch/${run%-*}.bin" --bench '/(eager|in_place)_(rows|chain|center|scale)$' \
        --noplot --discard-baseline --output-format bencher > "$output/$run.txt"
done

python3 - "$output" <<'PY'
import csv
from pathlib import Path
import sys

output = Path(sys.argv[1])
names = ["base-1", "selected-1", "selected-2", "base-2"]
runs = []
for name in names:
    times = {}
    for line in (output / f"{name}.txt").read_text().splitlines():
        if line.startswith("test dense_norm/"):
            _, case, _, _, ns, *_ = line.split()
            times[case] = int(ns.replace(",", ""))
    if len(times) != 560:
        raise ValueError(f"{name} produced {len(times)} cases, expected 560")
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
