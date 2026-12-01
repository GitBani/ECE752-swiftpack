"""
Experiments to diagnose why parallel Floyd-Warshall is slower than sequential
when tiling is not implemented.
"""

import argparse
import time

import numpy as np
from numba import set_num_threads

from floyd_warshall_numba_bench import (
    fw_simd_3,
    fw_parallel_i_4,
    fw_blocked_5,
)


FUNCTIONS = {
    "sequential": fw_simd_3,
    "parallel": fw_parallel_i_4,
    "blocked": fw_blocked_5,
}


def make_complete_graph(n, seed):
    rng = np.random.default_rng(seed)

    base = np.abs(rng.standard_normal((n, n)))
    potential = rng.standard_normal(n)

    matrix = base + potential[:, None] - potential[None, :]
    np.fill_diagonal(matrix, 0.0)

    return matrix.astype(np.float64)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "implementation",
        choices=FUNCTIONS,
    )
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()

    if args.threads is not None:
        set_num_threads(args.threads)

    function = FUNCTIONS[args.implementation]

    input_matrix = make_complete_graph(args.size, args.seed)
    output_matrix = np.empty_like(input_matrix)

    # Compile and warm up before the measured section.
    function(input_matrix, output_matrix)
    function(input_matrix, output_matrix)

    start = time.perf_counter()

    for _ in range(args.repetitions):
        function(input_matrix, output_matrix)

    elapsed = time.perf_counter() - start
    average = elapsed / args.repetitions

    updates = args.size**3
    gflops_per_second = updates / average / 1e9

    print(f"implementation: {args.implementation}")
    print(f"N:              {args.size}")
    print(f"repetitions:    {args.repetitions}")
    print(f"total time:     {elapsed:.6f} s")
    print(f"average time:   {average:.6f} s")
    print(f"GFLOP/s:        {gflops_per_second:.3f}")


if __name__ == "__main__":
    main()