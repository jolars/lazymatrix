#!/usr/bin/env bash
set -euo pipefail

faer_versions=(faer_v0_22 faer_v0_23 faer_v0_24)
nalgebra_versions=(nalgebra_v0_32 nalgebra_v0_33 nalgebra_v0_34 nalgebra_v0_35)
ndarray_versions=(ndarray_v0_15 ndarray_v0_16 ndarray_v0_17)
sprs_versions=(sprs_v0_11)
zarrs_versions=(zarrs_v0_22 zarrs_v0_23)
versions=("${faer_versions[@]}" "${nalgebra_versions[@]}" "${ndarray_versions[@]}" "${sprs_versions[@]}" "${zarrs_versions[@]}")

test_features() {
    cargo test --locked --no-default-features "$@"
}

fixture_manifest=tests/feature_unification/Cargo.toml

test_fixtures() {
    cargo test --manifest-path "$fixture_manifest" --locked --no-default-features "$@"
}

test_serial_and_parallel() {
    test_features --features "$1"
    test_features --features "$1,parallel"
}

test_version() {
    test_serial_and_parallel "$1"
    if [[ $1 == faer_v* ]]; then
        cargo test --locked --no-default-features --features "$1" --example least_squares_sgd
        cargo run --locked --no-default-features --features "$1" --example least_squares_sgd
        cargo run --locked --no-default-features --features "$1" --example multiresponse_least_squares
        cargo run --locked --no-default-features --features "$1" --example ridge_primal_dual
        cargo run --locked --no-default-features --features "$1" --example weighted_admm
    fi
}

test_core() {
    cargo test --manifest-path tests/core_consumer/Cargo.toml --locked
    test_features
    test_features --features parallel
    test_features --features mmap --test binary
}

test_mixed_zarr() {
    local feature
    for feature in "${ndarray_versions[@]}"; do
        test_features --features "zarrs,$feature"
    done
}

test_all_versions() {
    local combined
    combined=$(
        IFS=,
        echo "${versions[*]}"
    )
    # Explicit backend versions can coexist without linking a BLAS provider.
    test_features --features "$combined" "$@"
}

test_pairs() {
    local versions=("$@")
    local i j
    for ((i = 0; i < ${#versions[@]}; i++)); do
        for ((j = i + 1; j < ${#versions[@]}; j++)); do
            local pair="${versions[i]},${versions[j]}"
            test_fixtures --features "$pair"
            test_fixtures --features "$pair,parallel"
        done
    done
}

check_aliases() {
    local family=$1
    shift
    local combined
    combined=$(
        IFS=,
        echo "$*"
    )
    # Pairwise runtime coverage uses version features; aliases only select the latest release.
    cargo check --lib --locked --no-default-features --features "$combined,$family"
    cargo check --lib --locked --no-default-features --features "$combined,$family,parallel"
}

test_coexistence() {
    test_pairs "${faer_versions[@]}"
    test_pairs "${nalgebra_versions[@]}"
    test_pairs "${ndarray_versions[@]}"
    # Only the older consumer requests threading; the other keeps its serial API.
    test_fixtures --features ndarray_v0_16,ndarray_v0_17,consumer_ndarray_v0_16/parallel
    test_pairs "${zarrs_versions[@]}"
    check_aliases faer "${faer_versions[@]}"
    check_aliases nalgebra "${nalgebra_versions[@]}"
    check_aliases ndarray "${ndarray_versions[@]}"
    check_aliases zarrs "${zarrs_versions[@]}"
    local combined
    combined=$(
        IFS=,
        echo "${faer_versions[*]},${nalgebra_versions[*]},${ndarray_versions[*]},${zarrs_versions[*]}"
    )
    test_fixtures --features "$combined"
    test_fixtures --features "$combined,parallel"
}

with_openblas() (
    local blas_paths=""
    if [[ -n ${OPENBLAS_LP64_LIB:-} ]]; then
        blas_paths="-L native=$OPENBLAS_LP64_LIB -C link-arg=-Wl,-rpath,$OPENBLAS_LP64_LIB"
    fi
    export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$OPENBLAS_NUM_THREADS}"
    export OMP_DYNAMIC=FALSE
    # rustdoc needs the provider's search and runtime paths for doctest binaries.
    export RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-l openblas${blas_paths:+ $blas_paths}"
    export RUSTDOCFLAGS="${RUSTDOCFLAGS:+$RUSTDOCFLAGS }$blas_paths"
    export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target}/ndarray-blas"
    "$@"
)

test_blas() {
    local feature
    for feature in "${ndarray_versions[@]}"; do
        test_features --features "$feature-blas" --test ndarray_backend
        test_features --features "$feature-blas,parallel" --test ndarray_backend
    done
    test_fixtures --features ndarray_v0_15-blas,ndarray_v0_17
    test_fixtures --features ndarray_v0_15,ndarray_v0_17-blas,parallel
}

test_blas_all_features() {
    test_features --all-features
    test_fixtures --workspace --all-features
}

check_msrv() (
    if [[ $(rustc --version) != "rustc 1.87.0 "* ]]; then
        echo "Run the MSRV checks with the Rust 1.87.0 toolchain." >&2
        exit 1
    fi
    local lockfile fixture_lockfile
    lockfile=$(mktemp)
    fixture_lockfile=$(mktemp)
    cp Cargo.lock "$lockfile"
    cp tests/feature_unification/Cargo.lock "$fixture_lockfile"
    trap 'cp "$lockfile" Cargo.lock; cp "$fixture_lockfile" tests/feature_unification/Cargo.lock; rm -f "$lockfile" "$fixture_lockfile"' EXIT
    # Newer sprs patch releases require Rust 1.88, so test the compatible release.
    cargo update --package sprs --precise 0.11.4
    # uuid 1.29 requires Rust 1.89, but zarrs 0.22 retains Rust 1.87 support.
    cargo update --package uuid --precise 1.26.1
    cargo update --manifest-path "$fixture_manifest" --package uuid --precise 1.26.1
    # pest 2.9.6 requires Rust 1.88; downgrade dependents before their dependencies.
    cargo update --package pest_derive --precise 2.9.5
    cargo update --package pest_generator --precise 2.9.5
    cargo update --package pest_meta --precise 2.9.5
    cargo update --package pest --precise 2.9.5
    # Match pest_stack_guard's exact pin and avoid ar_archive_writer (Rust 1.88).
    cargo update --package psm --precise 0.1.24
    cargo check --all-targets --locked --no-default-features
    cargo check --all-targets --locked --no-default-features --features parallel
    for feature in "${versions[@]}"; do
        if [[ $feature != nalgebra_v0_35 && $feature != zarrs_v0_23 ]]; then
            cargo check --all-targets --locked --no-default-features --features "$feature"
            cargo check --all-targets --locked --no-default-features --features "$feature,parallel"
        fi
    done
    local compatible=() fixture_compatible=()
    for feature in "${versions[@]}"; do
        if [[ $feature != nalgebra_v0_35 && $feature != zarrs_v0_23 ]]; then
            compatible+=("$feature")
            if [[ $feature != sprs_* ]]; then
                fixture_compatible+=("$feature")
            fi
        fi
    done
    local combined fixtures
    combined=$(
        IFS=,
        echo "${compatible[*]}"
    )
    fixtures=$(
        IFS=,
        echo "${fixture_compatible[*]}"
    )
    cargo check --all-targets --locked --no-default-features --features "$combined"
    cargo check --all-targets --locked --no-default-features --features "$combined,parallel"
    cargo check --manifest-path "$fixture_manifest" --all-targets --locked --no-default-features --features "$fixtures"
    cargo check --manifest-path "$fixture_manifest" --all-targets --locked --no-default-features --features "$fixtures,parallel"
    # The Gram example and benchmark require both dense and sparse adapters.
    for feature in "${ndarray_versions[@]}"; do
        cargo check --all-targets --locked --no-default-features --features "$feature,sprs_v0_11"
        cargo check --all-targets --locked --no-default-features --features "$feature-blas,sprs_v0_11"
        cargo check --all-targets --locked --no-default-features --features "$feature-blas,sprs_v0_11,parallel"
    done
)

check_zarrs_msrv() {
    if [[ $(rustc --version) != "rustc 1.91.0 "* ]]; then
        echo "Run the zarrs 0.23 MSRV checks with Rust 1.91.0." >&2
        exit 1
    fi
    local features
    for features in zarrs_v0_23 zarrs_v0_23,parallel zarrs_v0_22,zarrs_v0_23 zarrs_v0_22,zarrs_v0_23,parallel; do
        cargo check --all-targets --locked --no-default-features --features "$features"
        cargo check --manifest-path "$fixture_manifest" --all-targets --locked --no-default-features --features "$features"
    done
}

case "${1:-all}" in
all)
    test_core
    for feature in "${versions[@]}"; do
        test_version "$feature"
    done
    test_serial_and_parallel faer,nalgebra,ndarray,sprs
    test_serial_and_parallel faer_v0_22,nalgebra_v0_32,ndarray_v0_15,sprs
    test_serial_and_parallel sprs,ndarray_v0_16
    test_mixed_zarr
    test_all_versions
    test_all_versions --features parallel
    test_coexistence
    ;;
core) test_core ;;
mixed-current) test_serial_and_parallel faer,nalgebra,ndarray,sprs ;;
mixed-oldest) test_serial_and_parallel faer_v0_22,nalgebra_v0_32,ndarray_v0_15,sprs ;;
mixed-sprs) test_serial_and_parallel sprs,ndarray_v0_16 ;;
mixed-zarr) test_mixed_zarr ;;
all-versions) test_all_versions ;;
all-versions-parallel) test_all_versions --features parallel ;;
version) test_version "${2:?Specify a version feature.}" ;;
coexistence | selection) test_coexistence ;;
blas) with_openblas test_blas ;;
blas-all-features) with_openblas test_blas_all_features ;;
msrv) check_msrv ;;
zarrs-msrv) check_zarrs_msrv ;;
*)
    echo "Usage: $0 [all|core|mixed-current|mixed-oldest|mixed-sprs|mixed-zarr|all-versions|all-versions-parallel|version FEATURE|coexistence|blas|blas-all-features|msrv|zarrs-msrv]" >&2
    exit 1
    ;;
esac
