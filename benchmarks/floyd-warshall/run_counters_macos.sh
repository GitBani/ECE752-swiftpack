#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-$(command -v python3)}"
DRIVER="${DRIVER:-fw_diagnose_parallel.py}"
SIZE="${SIZE:-2048}"
REPS="${REPS:-10}"

BOTTLENECK_TEMPLATE="${BOTTLENECK_TEMPLATE:-CPU Counters}"
CACHE_TEMPLATE="${CACHE_TEMPLATE:-ARM L1D Read Miss Counters}"

IMPLEMENTATIONS=(
    sequential
    parallel
    blocked
)

mkdir -p results/macos/bottlenecks-lg
mkdir -p results/macos/cache_misses-lg

{
    echo "date=$(date -Iseconds)"
    echo "host=$(hostname)"
    echo "system=$(uname -a)"
    echo "python=$($PYTHON --version 2>&1)"
    echo "python_path=$PYTHON"
    echo "size=$SIZE"
    echo "repetitions=$REPS"
    echo "bottleneck_template=$BOTTLENECK_TEMPLATE"
    echo "cache_template=$CACHE_TEMPLATE"
    echo
    system_profiler SPHardwareDataType
} > results/macos/environment.txt

run_trace() {
    local implementation="$1"
    local template="$2"
    local output="$3"

    rm -rf "$output"

    xcrun xctrace record \
        --template "$template" \
        --output "$output" \
        --target-stdout - \
        --launch -- \
        "$PYTHON" "$DRIVER" "$implementation" \
            --size "$SIZE" \
            --repetitions "$REPS"
}

for implementation in "${IMPLEMENTATIONS[@]}"; do
    echo "=== $implementation: CPU bottlenecks ==="

    run_trace \
        "$implementation" \
        "$BOTTLENECK_TEMPLATE" \
        "results/macos/bottlenecks-lg/${implementation}.trace"

    echo "=== $implementation: L1D cache misses ==="

    run_trace \
        "$implementation" \
        "$CACHE_TEMPLATE" \
        "results/macos/cache_misses-lg/${implementation}.trace"
done

echo "All traces recorded."