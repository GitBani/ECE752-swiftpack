#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python3}"
DRIVER="${DRIVER:-fw_diagnose_parallel.py}"
SIZE="${SIZE:-512}"
REPS="${REPS:-200}"
PERF_REPEATS="${PERF_REPEATS:-5}"

IMPLEMENTATIONS=(
    sequential
    parallel
    blocked
)

EVENTS="cycles,instructions,cache-references,cache-misses,context-switches"

mkdir -p results/linux

{
    echo "date=$(date -Iseconds)"
    echo "host=$(hostname)"
    echo "kernel=$(uname -a)"
    echo "python=$($PYTHON --version 2>&1)"
    echo "size=$SIZE"
    echo "repetitions=$REPS"
    echo "perf_repeats=$PERF_REPEATS"
    echo
} | tee results/linux/environment.txt

for implementation in "${IMPLEMENTATIONS[@]}"; do
    echo "=== $implementation ==="

    perf stat \
        -r "$PERF_REPEATS" \
        -e "$EVENTS" \
        -o "results/linux/${implementation}_perf.txt" \
        -- \
        "$PYTHON" "$DRIVER" "$implementation" \
            --size "$SIZE" \
            --repetitions "$REPS" \
        > "results/linux/${implementation}_program.txt"

    cat "results/linux/${implementation}_program.txt"
    cat "results/linux/${implementation}_perf.txt"
    echo
done