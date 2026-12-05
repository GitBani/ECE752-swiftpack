#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-$(command -v python3)}"
DRIVER="${DRIVER:-fw_diagnose_parallel.py}"

SIZE="${SIZE:-512}"
REPS="${REPS:-10}"

BOTTLENECK_TEMPLATE="${BOTTLENECK_TEMPLATE:-CPU Counters}"
CACHE_TEMPLATE="${CACHE_TEMPLATE:-ARM L1D Read Miss Counters}"

IMPLEMENTATIONS=(
    sequential
    blocked
    parallel
    parallel-blocked
)

RESULT_ROOT="results/macos"
BOTTLENECK_DIR="${RESULT_ROOT}/bottlenecks"
CACHE_DIR="${RESULT_ROOT}/cache_misses"

mkdir -p "$BOTTLENECK_DIR"
mkdir -p "$CACHE_DIR"

{
    echo "date=$(date -Iseconds)"
    echo "host=$(hostname)"
    echo "system=$(uname -a)"
    echo "python=$($PYTHON --version 2>&1)"
    echo "python_path=$PYTHON"
    echo "driver=$DRIVER"
    echo "size=$SIZE"
    echo "repetitions=$REPS"
    echo "bottleneck_template=$BOTTLENECK_TEMPLATE"
    echo "cache_template=$CACHE_TEMPLATE"
    echo
    system_profiler SPHardwareDataType
} > "${RESULT_ROOT}/environment_N${SIZE}.txt"

run_trace() {
    local implementation="$1"
    local template="$2"
    local output="$3"

    # Overwrite only a previous trace with the same
    # implementation, matrix size, and counter configuration.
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
    echo "=== N=$SIZE, $implementation: CPU bottlenecks ==="

    run_trace \
        "$implementation" \
        "$BOTTLENECK_TEMPLATE" \
        "${BOTTLENECK_DIR}/${implementation}_N${SIZE}.trace"

    echo "=== N=$SIZE, $implementation: L1D cache misses ==="

    run_trace \
        "$implementation" \
        "$CACHE_TEMPLATE" \
        "${CACHE_DIR}/${implementation}_N${SIZE}.trace"
done

echo
echo "All N=$SIZE traces saved under: ${RESULT_ROOT}/"