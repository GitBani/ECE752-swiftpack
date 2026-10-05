import os
import sys
import time
import matplotlib.pyplot as plt
from math import ceil
from numba import njit, prange
import numpy as np
from scipy.sparse.csgraph import floyd_warshall

# Set single-threaded execution for external BLAS libraries to ensure reproducible benchmarks
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

# Default Matrix Dimensions & Block Sizes
N = 512
BLOCK_SIZE = 32
BLOCK_SIZE_L2 = 128
BLOCK_SIZE_L1 = 32

# ---------------------------------------------------------
# Baseline 0: Pure Python Naive Floyd-Warshall
# ---------------------------------------------------------
def fw_python_0(adj_mtx, shortest_paths):
    n = adj_mtx.shape[0]
    shortest_paths[...] = adj_mtx.copy()
    for k in range(n):
        for i in range(n):
            for j in range(n):
                shortest_paths[i, j] = min(shortest_paths[i, k] + shortest_paths[k, j], shortest_paths[i, j])

# ---------------------------------------------------------
# Baseline 1: Naive Floyd Warshall in Numba
# ---------------------------------------------------------
@njit
def fw_numba_1(adj_mtx, shortest_paths):
    n = adj_mtx.shape[0]
    shortest_paths[...] = adj_mtx.copy()
    for k in range(n):
        for i in range(n):
            for j in range(n):
                shortest_paths[i, j] = min(shortest_paths[i, k] + shortest_paths[k, j], shortest_paths[i, j])

# ---------------------------------------------------------
# Baseline 2: Skip inner loops if no updates possible
# Note: loop order cannot change, skip that optimization
# (Also, it already has good locality anyways)
# ---------------------------------------------------------
# @njit
# def fw_continue_2(adj_mtx, shortest_paths):
#     n = adj_mtx.shape[0]
#     shortest_paths = adj_mtx.copy()
#     for k in range(n):
#         for i in range(n):
#             if shortest_paths[i, k] == np.inf:
#                 continue
#             for j in range(n):
#                 shortest_paths[i][j] = min(shortest_paths[i, k] + shortest_paths[k, j], shortest_paths[i, j])

# ---------------------------------------------------------
# Baseline 3: Optimization Flags for Backend
# ---------------------------------------------------------
@njit(fastmath=True)
def fw_opt_flags_3(adj_mtx, shortest_paths):
    n = adj_mtx.shape[0]
    shortest_paths[...] = adj_mtx.copy()
    for k in range(n):
        for i in range(n):
            for j in range(n):
                shortest_paths[i, j] = min(shortest_paths[i, k] + shortest_paths[k, j], shortest_paths[i, j])

# ---------------------------------------------------------
# Baseline 4: Parallel Loop Versions
# ---------------------------------------------------------
# incorrect, k loop sequential
@njit(parallel=True, fastmath=True)
def fw_parallel_k_4(adj_mtx, shortest_paths):
    n = adj_mtx.shape[0]
    shortest_paths[...] = adj_mtx.copy()
    for k in prange(n):
        for i in range(n):
            for j in range(n):
                shortest_paths[i, j] = min(shortest_paths[i, k] + shortest_paths[k, j], shortest_paths[i, j])

@njit(parallel=True, fastmath=True)
def fw_parallel_i_4(adj_mtx, shortest_paths):
    n = adj_mtx.shape[0]
    shortest_paths[...] = adj_mtx.copy()
    for k in range(n):
        for i in prange(n):
            for j in range(n):
                shortest_paths[i, j] = min(shortest_paths[i, k] + shortest_paths[k, j], shortest_paths[i, j])

# hangs
@njit(parallel=True, fastmath=True)
def fw_parallel_j_4(adj_mtx, shortest_paths):
    n = adj_mtx.shape[0]
    shortest_paths[...] = adj_mtx.copy()
    for k in range(n):
        for i in range(n):
            for j in prange(n):
                shortest_paths[i, j] = min(shortest_paths[i, k] + shortest_paths[k, j], shortest_paths[i, j])

# ---------------------------------------------------------
# Baseline 5: Blocked (Tiled) Parallel I Code
# ---------------------------------------------------------
# aux function
@njit(fastmath=True)
def update_block(shortest_paths, i_block, j_block, k_block):
    n = shortest_paths.shape[0]
    k_start = k_block * BLOCK_SIZE
    k_end = min(k_start + BLOCK_SIZE, n)
    for k in range(k_start, k_end):
        i_start = i_block * BLOCK_SIZE
        i_end = min(i_start + BLOCK_SIZE, n)
        for i in range(i_start, i_end):
            j_start = j_block * BLOCK_SIZE
            j_end = min(j_start + BLOCK_SIZE, n)
            for j in range(j_start, j_end):
                shortest_paths[i, j] = min(shortest_paths[i, k] + shortest_paths[k, j], shortest_paths[i, j])

@njit(parallel=True, fastmath=True)
def fw_blocked_5(adj_mtx, shortest_paths):
    n = adj_mtx.shape[0]
    shortest_paths[...] = adj_mtx.copy()
    num_blocks = ceil(n / BLOCK_SIZE)
    for kb in range(num_blocks):
        # diagonal block
        update_block(shortest_paths, kb, kb, kb)

        # update blocks in same row/col as this the diagonal block
        for b in prange(num_blocks):
            update_block(shortest_paths, kb, b, kb) # row
            update_block(shortest_paths, b, kb, kb) # col

        # update remaining blocks
        for ib in prange(num_blocks):
            if ib != kb:
                for jb in range(num_blocks):
                    if jb != kb:
                        update_block(shortest_paths, ib, jb, kb)

# ---------------------------------------------------------
# Baseline 6: Blocked Parallel I using np.minimum for Sub-blocks
# ---------------------------------------------------------
# aux function
@njit(fastmath=True)
def update_block_np(shortest_paths, i_block, j_block, k_block):
    n = shortest_paths.shape[0]
    k_start = k_block * BLOCK_SIZE
    k_end = min(k_start + BLOCK_SIZE, n)
    i_start = i_block * BLOCK_SIZE
    i_end = min(i_start + BLOCK_SIZE, n)
    j_start = j_block * BLOCK_SIZE
    j_end = min(j_start + BLOCK_SIZE, n)
    for k in range(k_start, k_end):
        shortest_paths[i_start : i_end, j_start : j_end] = np.minimum(
            shortest_paths[i_start : i_end, k : k + 1] + shortest_paths[k : k + 1, j_start : j_end],
            shortest_paths[i_start : i_end, j_start : j_end]
        )

@njit(parallel=True, fastmath=True)
def fw_blocked_np_minimum_6(adj_mtx, shortest_paths):
    n = adj_mtx.shape[0]
    shortest_paths[...] = adj_mtx.copy()
    num_blocks = ceil(n / BLOCK_SIZE)
    for kb in range(num_blocks):
        # diagonal block
        update_block(shortest_paths, kb, kb, kb)

        # update blocks in same row/col as this the diagonal block
        for b in prange(num_blocks):
            update_block_np(shortest_paths, kb, b, kb) # row
            update_block_np(shortest_paths, b, kb, kb) # col

        # update remaining blocks
        for ib in prange(num_blocks):
            if ib != kb:
                for jb in range(num_blocks):
                    if jb != kb:
                        update_block_np(shortest_paths, ib, jb, kb)

# ---------------------------------------------------------
# Baseline 7: More parallelism for blocks
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def fw_blocked_more_par_7(adj_mtx, shortest_paths):
    n = adj_mtx.shape[0]
    shortest_paths[...] = adj_mtx.copy()
    num_blocks = ceil(n / BLOCK_SIZE)
    for kb in range(num_blocks):
        # diagonal block
        update_block(shortest_paths, kb, kb, kb)

        # update blocks in same row/col as this the diagonal block
        m = num_blocks - 1
        for idx in prange(2 * m):
            r = idx % m
            t = r if r < kb else r + 1
            if idx < m:
                update_block(shortest_paths, kb, t, kb)
            else:
                update_block(shortest_paths, t, kb, kb)

        # update remaining blocks
        for ib in prange(num_blocks):
            if ib != kb:
                for jb in range(num_blocks):
                    if jb != kb:
                        update_block(shortest_paths, ib, jb, kb)

# ---------------------------------------------------------
# Baseline 8: Two-Level Blocked Parallel I with Temp Copy & np.dot
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def matmul_two_level_blocked_temp_np_dot_9(A, B, C):
    n = A.shape[0]
    l2 = BLOCK_SIZE_L2
    l1 = BLOCK_SIZE_L1
    C.fill(0.0)

    num_l2_i_blocks = (n + l2 - 1) // l2

    for b2 in prange(num_l2_i_blocks):
        i2_start = b2 * l2
        i2_end = min(i2_start + l2, n)

        for j2_start in range(0, n, l2):
            j2_end = min(j2_start + l2, n)

            temp_l2 = C[i2_start:i2_end, j2_start:j2_end].copy()

            for k2_start in range(0, n, l2):
                k2_end = min(k2_start + l2, n)

                for i1_start in range(i2_start, i2_end, l1):
                    i1_end = min(i1_start + l1, i2_end)
                    i1_rel_start = i1_start - i2_start
                    i1_rel_end = i1_end - i2_start

                    for j1_start in range(j2_start, j2_end, l1):
                        j1_end = min(j1_start + l1, j2_end)
                        j1_rel_start = j1_start - j2_start
                        j1_rel_end = j1_end - j2_start

                        temp_l1 = temp_l2[i1_rel_start:i1_rel_end, j1_rel_start:j1_rel_end].copy()

                        for k1_start in range(k2_start, k2_end, l1):
                            k1_end = min(k1_start + l1, k2_end)

                            temp_l1 += np.dot(
                                A[i1_start:i1_end, k1_start:k1_end],
                                B[k1_start:k1_end, j1_start:j1_end]
                            )

                        temp_l2[i1_rel_start:i1_rel_end, j1_rel_start:j1_rel_end] = temp_l1

            C[i2_start:i2_end, j2_start:j2_end] = temp_l2

# ---------------------------------------------------------
# Baseline 9: Zero Allocation Blocked Matmul
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def matmul_blocked_zero_alloc_8(A, B, C):
    n = A.shape[0]
    bs = BLOCK_SIZE

    num_i_blocks = (n + bs - 1) // bs

    for b in prange(num_i_blocks):
        i_block = b * bs
        i_end = min(i_block + bs, n)
        h = i_end - i_block

        temp_tile = np.empty((bs, bs), dtype=A.dtype)
        for j_block in range(0, n, bs):
            j_end = min(j_block + bs, n)
            w = j_end - j_block

            temp = temp_tile[:h, :w]
            temp.fill(0.0)

            for k_block in range(0, n, bs):
                k_end = min(k_block + bs, n)

                temp += np.dot(
                    A[i_block:i_end, k_block:k_end],
                    B[k_block:k_end, j_block:j_end]
                )

            C[i_block:i_end, j_block:j_end] = temp

# ---------------------------------------------------------
# Baseline 10: Reference NumPy dot
# ---------------------------------------------------------
def matmul_np_dot(A, B, C):
    np.copyto(C, np.dot(A, B))

# ---------------------------------------------------------
# Execution & Benchmarking Routine
# ---------------------------------------------------------
def run_benchmark(matrix_size=512):
    global N
    N = matrix_size

    np.random.seed(42)
    # todo understand how this avoids negative cycles
    # * This creates complete graphs with possibly negative edge weights but no negative cycles and no self-loops
    base = np.abs(np.random.randn(N, N))
    p = np.random.randn(N)
    in_mtx = (base + p[:, None] - p[None, :]).astype(np.float64)
    np.fill_diagonal(in_mtx, 0.0)  
    out_mtx = np.zeros((N, N), dtype=np.float64)

    # Compute ground truth reference solution for correctness verification
    expected = floyd_warshall(in_mtx)
    total_flops = 2.0 * (N ** 3) # todo

    def measure(fn, warmup=True, reps=9):
        out_mtx.fill(0.0)
        if warmup:
            fn(in_mtx, out_mtx)

        # Correctness check against reference matrix C_expected
        out_mtx.fill(0.0)
        fn(in_mtx, out_mtx)
        is_correct = np.allclose(out_mtx, expected, rtol=1e-5, atol=1e-5)

        start = time.perf_counter()
        for _ in range(reps):
            out_mtx.fill(0.0)
            fn(in_mtx, out_mtx)
        elapsed = (time.perf_counter() - start) / reps
        gflops = (total_flops / elapsed) / 1e9

        return gflops, elapsed, is_correct

    results = []

    # 0. Pure Python (Run on a smaller dimension if N is large to prevent lockups)
    N_py = min(N, 128)
    in_mtx_py, out_mtx_py = in_mtx[:N_py, :N_py].copy(), np.zeros((N_py, N_py), dtype=np.float64)
    expected_py = floyd_warshall(in_mtx_py)

    t0 = time.perf_counter()
    fw_python_0(in_mtx_py, out_mtx_py)
    py_elapsed = time.perf_counter() - t0
    py_gflops = (2.0 * (N_py ** 3) / py_elapsed) / 1e9 # todo
    py_correct = np.allclose(out_mtx_py, expected_py, rtol=1e-5, atol=1e-5)

    results.append(("0_python_naive", py_gflops, py_elapsed, py_correct))

    # Baseline functions list
    functions = [
        ("1_numba_naive", fw_numba_1),
        # ("2_continue", fw_continue_2),
        ("3_fastmath", fw_opt_flags_3),
        # ("4_parallel_k", fw_parallel_k_4), # doesn't work
        ("4_parallel_i", fw_parallel_i_4),
        # ("4_parallel_j", fw_parallel_j_4), # hangs
        ("5_blocked_parallel_i", fw_blocked_5),
        ("6_blocked_np_minimum", fw_blocked_np_minimum_6),
        ("7_blocked_more_par", fw_blocked_more_par_7),
        # ("8_two_level_blocked_temp_np_dot", matmul_two_level_blocked_temp_np_dot_9),
        # ("9_blocked_zero_alloc", matmul_blocked_zero_alloc_8),
        # ("10_np_dot", matmul_np_dot),
    ]

    for name, fn in functions:
        gflops, elapsed, is_correct = measure(fn)
        results.append((name, gflops, elapsed, is_correct))

    return results

# ---------------------------------------------------------
# Formatting and Output Execution
# ---------------------------------------------------------
if __name__ == "__main__":
    # Get user input for matrix dimension N
    if len(sys.argv) > 1:
        try:
            N_input = int(sys.argv[1])
        except ValueError:
            N_input = 512
    else:
        N_input = 512

    print(f"\nRunning Floyd Warshall Benchmarks for Matrix Size {N_input}x{N_input}...\n")
    benchmark_data = run_benchmark(N_input)

    py_elapsed = benchmark_data[0][2]  # Reference execution time for pure Python naive

    # Table Header Formatting
    header = f"| {'Baseline Implementation':<33} | {'GFLOP/s':<10} | {'Abs Speedup':<12} | {'Rel Speedup':<12} | {'Correct':<8} |"
    divider = "-" * len(header)

    print(divider)
    print(header)
    print(divider)

    prev_elapsed = None

    for name, gflops, elapsed, is_correct in benchmark_data:
        abs_speedup = py_elapsed / elapsed
        rel_speedup = (prev_elapsed / elapsed) if prev_elapsed is not None else 1.0
        status = "PASS" if is_correct else "FAIL"

        print(f"| {name:<33} | {gflops:10.3f} | {abs_speedup:12.2f}x | {rel_speedup:12.2f}x | {status:<8} |")
        prev_elapsed = elapsed

    print(divider)

    # Plotting Output
    names = [row[0] for row in benchmark_data]
    gflops_vals = [row[1] for row in benchmark_data]

    plt.figure(figsize=(16, 6))
    bars = plt.bar(names, gflops_vals, color="skyblue", edgecolor="navy")

    for bar in bars:
        yval = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + (0.02 * max(gflops_vals)),
            f"{yval:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.ylabel("GFLOP/s (Higher is better)")
    plt.title(f"Numba Floyd Warshall Benchmark Performance (N={N_input})")
    plt.xticks(rotation=45, ha="right")
    plt.yscale("log")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.show()