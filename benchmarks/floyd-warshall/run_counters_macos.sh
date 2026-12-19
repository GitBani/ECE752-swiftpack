#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-$(command -v python3)}"
DRIVER="${DRIVER:-fw_diagnose_parallel.py}"

SIZE="${SIZE:-2048}"
REPS="${REPS:-10}"

TEMPLATE="${TEMPLATE:-Stalls-and-cache}"

IMPLEMENTATIONS=(
    sequential
    blocked
    parallel
    parallel-blocked
)

RESULT_DIR="results/macos"
mkdir -p "$RESULT_DIR"

{
    echo "date=$(date -Iseconds)"
    echo "host=$(hostname)"
    echo "system=$(uname -a)"
    echo "python=$($PYTHON --version 2>&1)"
    echo "python_path=$PYTHON"
    echo "driver=$DRIVER"
    echo "size=$SIZE"
    echo "repetitions=$REPS"
    echo "template=$TEMPLATE"
    echo
    system_profiler SPHardwareDataType
} > "${RESULT_DIR}/environment_N${SIZE}.txt"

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
    echo "=== N=$SIZE, $implementation ==="

    run_trace \
        "$implementation" \
        "$TEMPLATE" \
        "${RESULT_DIR}/${implementation}_N${SIZE}.trace"
done

echo
echo "All N=$SIZE traces saved under: ${RESULT_DIR}/"