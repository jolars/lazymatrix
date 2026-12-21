#!/usr/bin/env bash
# Usage: devenv shell -- bash benches/pulp/run.sh EMPTY_OUTPUT_DIRECTORY [std-arch]
set -euo pipefail
here=$(realpath "$(dirname "$0")")
comparison=${2:-dispatch}
case "$comparison" in
    dispatch) features=() ;;
    std-arch) features=(--features std-arch) ;;
    *) echo "Expected dispatch or std-arch" >&2; exit 2 ;;
esac
mkdir -p "${1:?supply an empty output directory}"
out=$(realpath "$1")
python3 "$here/prepare.py" "$out/probe"
cd "$out/probe"
cargo tree "${features[@]}" -e normal > "$out/dependencies.txt"
for units in 1 16; do
    for target in x86-64 native; do
        dir="$out/$target-$units"
        CARGO_TARGET_DIR="$dir" RUSTFLAGS="-C target-cpu=$target" \
            CARGO_PROFILE_RELEASE_CODEGEN_UNITS=$units cargo build --release --locked "${features[@]}"
    done
done
for units in 1 16; do
    for target in x86-64 native; do
        dir="$out/$target-$units"
        cp "$dir/release/lazymatrix" "$dir-combined"
        taskset -c "${CPU:-4}" "$dir-combined" > "$dir.csv"
    done
done
python3 "$here/separate.py" "$out" "$comparison"
python3 "$here/summarize.py" "$out" "$comparison"
