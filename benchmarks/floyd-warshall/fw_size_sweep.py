import os
import sys
import time
import matplotlib.pyplot as plt
from math import ceil
from numba import njit, prange, get_num_threads
import numpy as np
from scipy.sparse.csgraph import floyd_warshall
from floyd_warshall_numba_bench import (
    make_complete_graph,
    fw_python_0,
    fw_numba_1,
    fw_opt_flags_2,
    fw_simd_3,
    fw_blocked_4,
    fw_parallel_i_5,
    fw_par_blocked_6,
    fw_blocked_more_par_7,
)

print("Numba threads:", get_num_threads())


# --------------------------------------------------------
# Multi-size execution and benchmarking
# ---------------------------------------------------------

import csv
from pathlib import Path

MATRIX_SIZES = [128, 256, 512, 1024, 2048, 4096]

RESULTS_DIR = Path("./results")
PLOTS_DIR = RESULTS_DIR / "plots"
ASM_DIR = Path("./asm-files")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
ASM_DIR.mkdir(parents=True, exist_ok=True)


def repetitions_for_size(n):
    """
    Reduce repetitions as O(N^3) work grows.

    These are measured repetitions, excluding compilation/warm-up.
    """
    if n <= 256:
        return 9
    if n <= 512:
        return 7
    if n <= 1024:
        return 5
    if n <= 2048:
        return 3
    return 1


def measure(
    fn,
    in_mtx,
    out_mtx,
    repetitions,
    expected=None,
    warmup=True,
):
    """
    Return:
        GFLOP/s, median seconds per call, correctness

    GFLOP/s counts one floating-point addition per FW update.
    """
    n = in_mtx.shape[0]
    total_flops = n**3

    if warmup:
        fn(in_mtx, out_mtx)

    times = []

    for _ in range(repetitions):
        start = time.perf_counter()
        fn(in_mtx, out_mtx)
        times.append(time.perf_counter() - start)

    elapsed = float(np.median(times))
    gflops = total_flops / elapsed / 1e9

    if expected is None:
        is_correct = True
    else:
        is_correct = np.allclose(
            out_mtx,
            expected,
            rtol=1e-5,
            atol=1e-5,
        )

    return gflops, elapsed, is_correct


def run_benchmark(matrix_size):
    n = matrix_size
    repetitions = repetitions_for_size(n)

    print(
        f"\nRunning Floyd-Warshall benchmarks for " f"N={n}, repetitions={repetitions}"
    )

    in_mtx = make_complete_graph(n)
    out_mtx = np.empty_like(in_mtx)

    functions = []
    results = []

    if n <= 256:
        expected = floyd_warshall(in_mtx)
        functions.append(fw_python_0)
    else:
        fw_simd_3(in_mtx, out_mtx)
        expected = out_mtx.copy()
    if n <= 512:
        functions += [fw_numba_1, fw_opt_flags_2]
    if n <= 2048:
        functions += [fw_simd_3, fw_blocked_4]
    functions += [fw_parallel_i_5, fw_par_blocked_6, fw_blocked_more_par_7]

    for fn in functions:
        gflops, elapsed, correct = measure(
            fn,
            in_mtx,
            out_mtx,
            repetitions,
            expected,
        )

        results.append(
            {
                "N": n,
                "implementation": fn.__name__,
                "gflops": gflops,
                "seconds": elapsed,
                "correct": correct,
                "repetitions": repetitions,
            }
        )

    return results


def print_results(results):
    """
    For N <= 512:
        speedup baseline is pure Python.

    For N > 512:
        speedup baseline is fw_simd_3.
    """
    header = (
        f"| {'Baseline Implementation':<33} "
        f"| {'GFLOP/s':>10} "
        f"| {'Time (s)':>10} "
        f"| {'Base Speedup':>12} "
        f"| {'Rel Speedup':>12} "
        f"| {'Correct':<8} |"
    )

    divider = "-" * len(header)

    print(divider)
    print(header)
    print(divider)

    baseline_elapsed = results[0]["seconds"]
    previous_elapsed = None

    for result in results:
        elapsed = result["seconds"]

        base_speedup = baseline_elapsed / elapsed

        if previous_elapsed is None:
            relative_speedup = 1.0
        else:
            relative_speedup = previous_elapsed / elapsed

        status = "PASS" if result["correct"] else "FAIL"

        print(
            f"| {result['implementation']:<33} "
            f"| {result['gflops']:10.3f} "
            f"| {elapsed:10.6f} "
            f"| {base_speedup:12.2f}x "
            f"| {relative_speedup:12.2f}x "
            f"| {status:<8} |"
        )

        previous_elapsed = elapsed

    print(divider)


def save_csv(all_results):
    output_path = RESULTS_DIR / "floyd_warshall_size_sweep.csv"

    fieldnames = [
        "N",
        "implementation",
        "gflops",
        "seconds",
        "correct",
        "repetitions",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)

    print(f"\nRaw results written to {output_path}")


def plot_size_sweep(all_results):
    implementations = [
        fw_python_0.__name__,
        fw_numba_1.__name__,
        fw_opt_flags_2.__name__,
        fw_simd_3.__name__,
        fw_blocked_4.__name__,
        fw_parallel_i_5.__name__,
        fw_par_blocked_6.__name__,
        fw_blocked_more_par_7.__name__,
    ]

    plt.figure(figsize=(11, 6))

    for implementation in implementations:
        matching = [
            result
            for result in all_results
            if result["implementation"] == implementation
        ]

        if not matching:
            continue

        matching.sort(key=lambda result: result["N"])

        sizes = [result["N"] for result in matching]
        gflops = [result["gflops"] for result in matching]

        plt.plot(
            sizes,
            gflops,
            marker="o",
            linewidth=1.8,
            label=implementation,
        )

    plt.xscale("log", base=2)
    plt.yscale("log")

    plt.xticks(
        MATRIX_SIZES,
        [str(size) for size in MATRIX_SIZES],
    )

    plt.xlabel("Matrix size N")
    plt.ylabel("GFLOP/s, counting one addition per update")
    plt.title("Floyd-Warshall performance by matrix size")
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.legend(fontsize=8)
    plt.tight_layout()

    output_path = PLOTS_DIR / "floyd_warshall_size_sweep.png"
    plt.savefig(output_path, dpi=200)
    plt.close()

    print(f"Size-sweep plot written to {output_path}")


def write_assembly():
    """
    Call only after all Numba functions have been compiled.
    """
    functions = [
        fw_simd_3,
        fw_parallel_i_5,
        update_block,
    ]

    for fn in functions:
        signatures = fn.inspect_asm()

        for index, assembly in enumerate(signatures.values()):
            output_path = ASM_DIR / f"{fn.__name__}_{index}.asm"

            with output_path.open("w", encoding="utf-8") as file:
                file.write(assembly)


if __name__ == "__main__":
    # Optional command-line sizes:
    #
    #   python floyd_warshall_numba_bench.py
    #   python floyd_warshall_numba_bench.py 512 1024 2048
    #
    if len(sys.argv) > 1:
        matrix_sizes = [int(value) for value in sys.argv[1:]]
    else:
        matrix_sizes = MATRIX_SIZES

    all_results = []

    for matrix_size in matrix_sizes:
        size_results = run_benchmark(matrix_size)
        print_results(size_results)
        all_results.extend(size_results)

    save_csv(all_results)
    plot_size_sweep(all_results)
    write_assembly()
