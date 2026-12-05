"""
Thread-scaling experiment for parallel Floyd-Warshall implementations.

Parallel implementations are tested with 1-10 Numba threads.

Sequential implementations are measured once as references:
    fw_simd_3
    fw_blocked_4

Outputs:
    results/thread_sweep_N_<N>.csv
    results/thread_sweep_time_N_<N>.png
    results/thread_sweep_speedup_N_<N>.png

Examples:
    python fw_thread_sweep.py
    python fw_thread_sweep.py --size 2048
    python fw_thread_sweep.py --size 1024 --repetitions 7
"""

import argparse
import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from numba import get_num_threads, set_num_threads

from floyd_warshall_numba_bench import (
    make_complete_graph,
    fw_simd_3,
    fw_blocked_4,
    fw_parallel_i_5,
    fw_par_blocked_6,
)

PARALLEL_FUNCTIONS = {
    "parallel_unblocked": fw_parallel_i_5,
    "parallel_blocked": fw_par_blocked_6,
}

SEQUENTIAL_FUNCTIONS = {
    "sequential_unblocked": fw_simd_3,
    "sequential_blocked": fw_blocked_4,
}


def benchmark(fn, input_matrix, output_matrix, repetitions):
    """
    Compile/warm up fn, then return the median measured runtime.

    Each Floyd-Warshall function copies input_matrix into output_matrix,
    so output_matrix does not need to be cleared before each call.
    """
    fn(input_matrix, output_matrix)

    times = []

    for _ in range(repetitions):
        start = time.perf_counter()
        fn(input_matrix, output_matrix)
        times.append(time.perf_counter() - start)

    return float(np.median(times))


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--size",
        type=int,
        default=2048,
        help="matrix dimension N",
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        default=3,
        help="timed repetitions per implementation and thread count",
    )

    parser.add_argument(
        "--max-threads",
        type=int,
        default=10,
        help="largest Numba thread count to test",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    n = args.size
    threads = list(range(1, args.max_threads + 1))

    input_matrix = make_complete_graph(n, args.seed)
    output_matrix = np.empty_like(input_matrix)

    print(f"Matrix size: {n} x {n}")
    print(f"Timed repetitions: {args.repetitions}")
    print(f"Thread counts: {threads}")
    print()

    rows = []

    # -----------------------------------------------------
    # Sequential reference measurements
    # -----------------------------------------------------

    print("Sequential references")

    sequential_times = {}

    for name, fn in SEQUENTIAL_FUNCTIONS.items():
        elapsed = benchmark(
            fn,
            input_matrix,
            output_matrix,
            args.repetitions,
        )

        gflops = n**3 / elapsed / 1e9
        sequential_times[name] = elapsed

        rows.append(
            {
                "implementation": name,
                "N": n,
                "threads": 1,
                "seconds": elapsed,
                "gflops": gflops,
                "speedup_vs_own_1_thread": "",
                "speedup_vs_sequential_unblocked": sequential_times[
                    "sequential_unblocked"
                ]
                / elapsed,
            }
        )

        print(f"{name:<28} " f"time={elapsed:9.4f}s  " f"GFLOP/s={gflops:8.3f}  ")

    print()
    print("Parallel thread sweep")

    # -----------------------------------------------------
    # Parallel thread sweep
    # -----------------------------------------------------

    parallel_results = {name: [] for name in PARALLEL_FUNCTIONS}

    for thread_count in threads:
        set_num_threads(thread_count)

        print(f"\nThreads: {thread_count} " f"(Numba reports {get_num_threads()})")

        for name, fn in PARALLEL_FUNCTIONS.items():
            elapsed = benchmark(
                fn,
                input_matrix,
                output_matrix,
                args.repetitions,
            )

            gflops = n**3 / elapsed / 1e9

            parallel_results[name].append(
                {
                    "threads": thread_count,
                    "seconds": elapsed,
                    "gflops": gflops,
                }
            )

            print(f"{name:<28} " f"time={elapsed:9.4f}s  " f"GFLOP/s={gflops:8.3f}  ")

    # -----------------------------------------------------
    # Calculate speedups after all one-thread values exist
    # -----------------------------------------------------

    sequential_reference = sequential_times["sequential_unblocked"]

    for name, measurements in parallel_results.items():
        one_thread_time = measurements[0]["seconds"]

        for measurement in measurements:
            elapsed = measurement["seconds"]

            rows.append(
                {
                    "implementation": name,
                    "N": n,
                    "threads": measurement["threads"],
                    "seconds": elapsed,
                    "gflops": measurement["gflops"],
                    "speedup_vs_own_1_thread": one_thread_time / elapsed,
                    "speedup_vs_sequential_unblocked": sequential_reference / elapsed,
                }
            )

    # -----------------------------------------------------
    # CSV output
    # -----------------------------------------------------

    csv_path = Path(f"results/plots/thread_sweep_N_{n}.csv")

    fieldnames = [
        "implementation",
        "N",
        "threads",
        "seconds",
        "gflops",
        "speedup_vs_own_1_thread",
        "speedup_vs_sequential_unblocked",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # -----------------------------------------------------
    # Plot 1: gflops versus thread count
    # -----------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for name, measurements in parallel_results.items():
        ax.plot(
            threads,
            [entry["gflops"] for entry in measurements],
            marker="o",
            label=name,
        )

    sequential_unblocked_gflops = n**3 / sequential_times["sequential_unblocked"] / 1e9
    sequential_blocked_gflops = n**3 / sequential_times["sequential_blocked"] / 1e9
    ax.axhline(
        sequential_unblocked_gflops,
        linestyle="--",
        color="black",
        label="sequential_unblocked",
    )
    ax.axhline(
        sequential_blocked_gflops,
        linestyle=":",
        color="gray",
        label="sequential_blocked",
    )

    ax.set_xticks(threads)
    ax.set_xlabel("Numba threads")
    ax.set_ylabel("GFLOP/s, counting one addition per update")
    ax.set_title(f"Floyd-Warshall thread scaling, N={n}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    gflops_plot_path = f"results/plots/thread_sweep_gflops_N_{n}.png"
    fig.savefig(gflops_plot_path, dpi=200)
    plt.close(fig)

    # -----------------------------------------------------
    # Plot 2: speedup relative to each implementation's
    # own one-thread execution
    # -----------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for name, measurements in parallel_results.items():
        one_thread_time = measurements[0]["seconds"]

        speedups = [one_thread_time / entry["seconds"] for entry in measurements]

        ax.plot(
            threads,
            speedups,
            marker="o",
            label=name,
        )

    ax.plot(
        threads,
        threads,
        linestyle=":",
        color="gray",
        label="ideal linear speedup",
    )

    ax.set_xticks(threads)
    ax.set_xlabel("Numba threads")
    ax.set_ylabel("Speedup versus same implementation at 1 thread")
    ax.set_title(f"Floyd-Warshall parallel scaling, N={n}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    speedup_plot_path = f"results/plots/thread_sweep_speedup_N_{n}.png"
    fig.savefig(speedup_plot_path, dpi=200)
    plt.close(fig)

    print()
    print(f"CSV:          {csv_path}")
    print(f"GFLOP/s plot:    {gflops_plot_path}")
    print(f"Speedup plot: {speedup_plot_path}")


if __name__ == "__main__":
    main()
