#!/usr/bin/env bash
set -euo pipefail

# Compare two revisions or target CPUs on the same machine.
repository=$(git rev-parse --show-toplevel)
cd "$repository"
output=${1:?Specify an output directory.}
baseline_revision=$(git rev-parse --verify --end-of-options "${2:-HEAD}^{commit}")
baseline_cpu=${PROBE_BASELINE_CPU:-generic}
candidate_cpu=${PROBE_CANDIDATE_CPU:-native}
cpu=${PROBE_CPU:-$(python3 -c 'import os; print(min(os.sched_getaffinity(0)))')}
blocks=${PROBE_BLOCKS:-6}
export PROBE_ELEMENTS=${PROBE_ELEMENTS:-4000000}
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1

mkdir -p "$output"
output=$(realpath "$output")
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
baseline="$scratch/baseline-source"
mkdir -p "$baseline"
git archive "$baseline_revision" | tar -x -C "$baseline"
cp benches/dense_dispatch.rs "$baseline/benches/"
if ! grep -q '^name = "dense_dispatch"$' "$baseline/Cargo.toml"; then
    cat >>"$baseline/Cargo.toml" <<'TOML'

[[bench]]
name = "dense_dispatch"
harness = false
required-features = ["ndarray_all"]
TOML
fi

{
    echo "baseline_revision=$baseline_revision"
    echo "candidate_revision=$(git rev-parse HEAD)"
    echo "candidate_status=$(git status --porcelain)"
    echo "baseline_cpu=$baseline_cpu"
    echo "candidate_cpu=$candidate_cpu"
    echo "rustflags=${RUSTFLAGS:-}"
    echo "codegen_units=$CARGO_PROFILE_RELEASE_CODEGEN_UNITS"
    echo "pinned_cpu=$cpu"
    echo "blocks=$blocks"
    echo "elements=$PROBE_ELEMENTS"
    rustc -Vv
    cargo -V
    echo "Baseline target features:"
    rustc --print cfg -C "target-cpu=$baseline_cpu"
    echo "Candidate target features:"
    rustc --print cfg -C "target-cpu=$candidate_cpu"
    lscpu || sed -n '1,/^$/p' /proc/cpuinfo
    sha256sum Cargo.lock "$baseline/Cargo.lock" benches/dense_dispatch.rs
} >"$output/metadata.txt"

for label in baseline candidate; do
    source_dir=$repository
    target_cpu=$candidate_cpu
    if [[ $label == baseline ]]; then
        source_dir=$baseline
        target_cpu=$baseline_cpu
    fi
    echo "Building $label ($target_cpu)"
    RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=$target_cpu" \
        cargo build --manifest-path "$source_dir/Cargo.toml" --release --locked \
            --target-dir "$scratch/$label-build" --no-default-features \
            --features ndarray_v0_17 --bench dense_dispatch --message-format=json \
            >"$scratch/$label-build.json" 2>"$output/$label-build.log"
    executable=$(python3 - "$scratch/$label-build.json" <<'PY'
import json
import sys

for line in open(sys.argv[1]):
    item = json.loads(line)
    if item.get("executable") and item.get("target", {}).get("name") == "dense_dispatch":
        print(item["executable"])
PY
    )
    cp "$executable" "$scratch/$label"
    sha256sum "$scratch/$label" >>"$output/metadata.txt"
done

echo 'build,block,scalar,operation,rows,cols,calls,ns_per_call' >"$output/samples.csv"
for ((block = 0; block < blocks; block++)); do
    labels=(baseline candidate)
    if ((block % 2 == 1)); then
        labels=(candidate baseline)
    fi
    for label in "${labels[@]}"; do
        echo "Measuring $label, block $block"
        taskset -c "$cpu" "$scratch/$label" >"$scratch/sample.csv"
        sed "1d; s/^/$label,$block,/" "$scratch/sample.csv" >>"$output/samples.csv"
    done
done
