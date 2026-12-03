#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-$(command -v python3)}"
DRIVER="${DRIVER:-diagnose_parallel.py}"
SIZE="${SIZE:-512}"
REPS="${REPS:-500}"
TEMPLATE="${TEMPLATE:-CPU Counters}"

IMPLEMENTATIONS=(
    sequential
    parallel
    blocked
)

mkdir -p results/macos

{
    echo "date=$(date -Iseconds)"
    echo "host=$(hostname)"
    echo "system=$(uname -a)"
    echo "python=$($PYTHON --version 2>&1)"
    echo "python_path=$PYTHON"
    echo "size=$SIZE"
    echo "repetitions=$REPS"
    echo "template=$TEMPLATE"
    echo
    system_profiler SPHardwareDataType
} > results/macos/environment.txt

for implementation in "${IMPLEMENTATIONS[@]}"; do
    output="results/macos/${implementation}.trace"

    echo "=== $implementation ==="

    rm -rf "$output"

    xcrun xctrace record \
        --template "$TEMPLATE" \
        --output "$output" \
        --target-stdout - \
        --launch -- \
        "$PYTHON" "$DRIVER" "$implementation" \
            --size "$SIZE" \
            --repetitions "$REPS"

    echo "Saved $output"
    echo
done