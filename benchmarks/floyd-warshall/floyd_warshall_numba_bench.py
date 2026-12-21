import os
import sys
import time
import matplotlib.pyplot as plt
from math import ceil
from numba import njit, prange, get_num_threads
import numpy as np
from scipy.sparse.csgraph import floyd_warshall
import torch
import triton
import triton.language as tl
from pathlib import Path

DEVICE = torch.device("cuda:0")


# ---------------------------------------------------------
# Baseline 0: Pure Python Naive Floyd-Warshall
# ---------------------------------------------------------
def fw_python_0(adj_mtx, shortest_paths):
    n = adj_mtx.shape[0]
    shortest_paths[...] = adj_mtx.copy()
    for k in range(n):
        for i in range(n):
            for j in range(n):
                shortest_paths[i, j] = min(
                    shortest_paths[i, k] + shortest_paths[k, j], shortest_paths[i, j]
                )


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
                shortest_paths[i, j] = min(
                    shortest_paths[i, k] + shortest_paths[k, j], shortest_paths[i, j]
                )


# ---------------------------------------------------------
# Baseline 2: Optimization Flags for Backend
# ---------------------------------------------------------
@njit(fastmath=True)
def fw_opt_flags_2(adj_mtx, shortest_paths):
    n = adj_mtx.shape[0]
    shortest_paths[...] = adj_mtx.copy()
    for k in range(n):
        for i in range(n):
            for j in range(n):
                shortest_paths[i, j] = min(
                    shortest_paths[i, k] + shortest_paths[k, j], shortest_paths[i, j]
                )


# ---------------------------------------------------------
# Baseline 3: Vectorized
# ---------------------------------------------------------
@njit(fastmath=True)
def fw_simd_3(adj_mtx, shortest_paths):
    n = adj_mtx.shape[0]
    shortest_paths[...] = adj_mtx.copy()
    for k in range(n):
        rowk = shortest_paths[k, :]
        for i in range(n):
            spik = shortest_paths[i, k]
            rowi = shortest_paths[i, :]
            for j in range(n):
                rowi[j] = min(spik + rowk[j], rowi[j])


# ---------------------------------------------------------
# Baseline 4: Tiling without parallelism (cache reuse)
# ---------------------------------------------------------
# aux function
@njit(fastmath=True)
def update_block(shortest_paths, i_block, j_block, k_block, block_size=16):
    n = shortest_paths.shape[0]
    k_start = k_block * block_size
    k_end = min(k_start + block_size, n)
    i_start = i_block * block_size
    i_end = min(i_start + block_size, n)
    j_start = j_block * block_size
    j_end = min(j_start + block_size, n)
    for k in range(k_start, k_end):
        rowk = shortest_paths[k, j_start:j_end]
        for i in range(i_start, i_end):
            spik = shortest_paths[i, k]
            rowi = shortest_paths[i, j_start:j_end]
            for j in range(j_start, j_end):
                rowi[j - j_start] = min(spik + rowk[j - j_start], rowi[j - j_start])


@njit(fastmath=True)
def fw_blocked_4(adj_mtx, shortest_paths, block_size=16):
    n = adj_mtx.shape[0]
    shortest_paths[...] = adj_mtx.copy()
    num_blocks = ceil(n / block_size)
    for kb in range(num_blocks):
        # diagonal block
        update_block(shortest_paths, kb, kb, kb)

        # update blocks in same row/col as the diagonal block
        for b in range(num_blocks):
            if b != kb:
                update_block(shortest_paths, kb, b, kb)  # row
                update_block(shortest_paths, b, kb, kb)  # col

        # update remaining blocks
        for ib in range(num_blocks):
            if ib != kb:
                for jb in range(num_blocks):
                    if jb != kb:
                        update_block(shortest_paths, ib, jb, kb)


# ---------------------------------------------------------
# Baseline 5: Parallel Loop Versions
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def fw_parallel_i_5(adj_mtx, shortest_paths):
    n = adj_mtx.shape[0]
    shortest_paths[...] = adj_mtx.copy()
    for k in range(n):
        rowk = shortest_paths[k, :]
        for i in prange(n):
            spik = shortest_paths[i, k]
            rowi = shortest_paths[i, :]
            for j in range(n):
                rowi[j] = min(spik + rowk[j], rowi[j])


# ---------------------------------------------------------
# Baseline 6: Blocked (Tiled) Parallel I Code
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def fw_par_blocked_6(adj_mtx, shortest_paths, block_size=32):
    n = adj_mtx.shape[0]
    shortest_paths[...] = adj_mtx.copy()
    num_blocks = ceil(n / block_size)
    for kb in range(num_blocks):
        # diagonal block
        update_block(shortest_paths, kb, kb, kb, block_size)

        # update blocks in same row/col as the diagonal block
        for b in prange(num_blocks):
            if b != kb:
                update_block(shortest_paths, kb, b, kb, block_size)  # row
                update_block(shortest_paths, b, kb, kb, block_size)  # col

        # update remaining blocks
        for ib in prange(num_blocks):
            if ib != kb:
                for jb in range(num_blocks):
                    if jb != kb:
                        update_block(shortest_paths, ib, jb, kb, block_size)


# ---------------------------------------------------------
# Baseline 7: More parallelism for blocks
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def fw_blocked_more_par_7(adj_mtx, shortest_paths, block_size=32):
    n = adj_mtx.shape[0]
    shortest_paths[...] = adj_mtx.copy()
    num_blocks = ceil(n / block_size)
    for kb in range(num_blocks):
        # diagonal block
        update_block(shortest_paths, kb, kb, kb, block_size)

        # update blocks in same row/col as the diagonal block
        m = num_blocks - 1
        for idx in prange(2 * m):
            r = idx % m
            t = r if r < kb else r + 1
            if idx < m:
                update_block(shortest_paths, kb, t, kb, block_size)
            else:
                update_block(shortest_paths, t, kb, kb, block_size)

        # update remaining blocks
        for ib in prange(num_blocks):
            if ib != kb:
                for jb in range(num_blocks):
                    if jb != kb:
                        update_block(shortest_paths, ib, jb, kb, block_size)


# ---------------------------------------------------------
# Baseline 8: GPU implementation using wavefronts
# ---------------------------------------------------------
@triton.jit
def fw_wavefront_kernel(sp, k, n, BLOCK_SIZE: tl.constexpr):
    pid_i = tl.program_id(axis=0)
    pid_j = tl.program_id(axis=1)

    offs_i = pid_i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_j = pid_j * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_i = offs_i < n
    mask_j = offs_j < n

    tile_ptrs = sp + offs_i[:, None] * n + offs_j[None, :]
    tile_mask = mask_i[:, None] & mask_j[None, :]

    tile = tl.load(tile_ptrs, mask=tile_mask, other=float("inf"))
    i_to_k = tl.load(sp + offs_i * n + k, mask=mask_i, other=float("inf"))
    k_to_j = tl.load(sp + k * n + offs_j, mask=mask_j, other=float("inf"))

    new_tile = tl.minimum(tile, i_to_k[:, None] + k_to_j[None, :])
    tl.store(tile_ptrs, new_tile, mask=tile_mask)


def fw_gpu_wf_8(adj_mtx, shortest_paths):
    n = adj_mtx.shape[0]
    shortest_paths[...] = adj_mtx.copy()
    sp_gpu = torch.from_numpy(shortest_paths).to(DEVICE)
    grid = lambda meta: (
        triton.cdiv(n, meta["BLOCK_SIZE"]),
        triton.cdiv(n, meta["BLOCK_SIZE"]),
    )
    for k in range(n):
        fw_wavefront_kernel[grid](sp_gpu, k, n, BLOCK_SIZE=32)
    shortest_paths[...] = sp_gpu.cpu().numpy()


# ---------------------------------------------------------
# Baseline 9: Blocked GPU implementation using wavefronts
# ---------------------------------------------------------
@triton.jit
def kernel_phase1(sp, t, n, BLOCK_SIZE: tl.constexpr):
    idx = tl.arange(0, BLOCK_SIZE)
    offs = t * BLOCK_SIZE + idx
    mask = offs < n

    ptrs = sp + offs[:, None] * n + offs[None, :]
    tile_mask = mask[:, None] & mask[None, :]
    tile = tl.load(ptrs, mask=tile_mask, other=float("inf"))

    for kk in range(BLOCK_SIZE):
        col = tl.min(
            tl.where(idx[None, :] == kk, tile, float("inf")), axis=1
        )  # tile[:, kk]
        row = tl.min(
            tl.where(idx[:, None] == kk, tile, float("inf")), axis=0
        )  # tile[kk, :]
        tile = tl.minimum(tile, col[:, None] + row[None, :])

    tl.store(ptrs, tile, mask=tile_mask)


@triton.jit
def kernel_phase2(sp, t, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    T = tl.cdiv(n, BLOCK_SIZE)

    is_row = pid < T - 1
    j = tl.where(is_row, pid, pid - (T - 1))
    j = j + (j >= t).to(tl.int32)
    ti = tl.where(is_row, t, j)
    tj = tl.where(is_row, j, t)

    offs_i = ti * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_j = tj * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_i = offs_i < n
    mask_j = offs_j < n

    tile_ptrs = sp + offs_i[:, None] * n + offs_j[None, :]
    tile_mask = mask_i[:, None] & mask_j[None, :]
    tile = tl.load(tile_ptrs, mask=tile_mask, other=float("inf"))

    for kk in range(BLOCK_SIZE):
        k = t * BLOCK_SIZE + kk
        k_ok = k < n
        i_to_k = tl.load(sp + offs_i * n + k, mask=mask_i & k_ok, other=float("inf"))
        k_to_j = tl.load(sp + k * n + offs_j, mask=mask_j & k_ok, other=float("inf"))
        tile = tl.minimum(tile, i_to_k[:, None] + k_to_j[None, :])

    tl.store(tile_ptrs, tile, mask=tile_mask)


@triton.jit
def kernel_phase3(sp, t, n, BLOCK_SIZE: tl.constexpr):
    pid_i = tl.program_id(axis=0)
    pid_j = tl.program_id(axis=1)
    if pid_i >= t:
        pid_i += 1
    if pid_j >= t:
        pid_j += 1

    offs_i = pid_i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_j = pid_j * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_i = offs_i < n
    mask_j = offs_j < n

    tile_ptrs = sp + offs_i[:, None] * n + offs_j[None, :]
    tile_mask = mask_i[:, None] & mask_j[None, :]
    tile = tl.load(tile_ptrs, mask=tile_mask, other=float("inf"))

    for kk in range(BLOCK_SIZE):
        k = t * BLOCK_SIZE + kk
        k_ok = k < n
        i_to_k = tl.load(sp + offs_i * n + k, mask=mask_i & k_ok, other=float("inf"))
        k_to_j = tl.load(sp + k * n + offs_j, mask=mask_j & k_ok, other=float("inf"))
        tile = tl.minimum(tile, i_to_k[:, None] + k_to_j[None, :])

    tl.store(tile_ptrs, tile, mask=tile_mask)


def fw_gpu_blocked_9(adj_mtx, shortest_paths):
    n = adj_mtx.shape[0]
    shortest_paths[...] = adj_mtx.copy()
    sp_gpu = torch.from_numpy(shortest_paths).to(DEVICE)
    BLOCK_SIZE = 32
    num_blocks = triton.cdiv(n, BLOCK_SIZE)
    for t in range(num_blocks):
        kernel_phase1[(1,)](sp_gpu, t, n, BLOCK_SIZE)
        if num_blocks > 1:
            kernel_phase2[(2 * (num_blocks - 1),)](sp_gpu, t, n, BLOCK_SIZE)
            kernel_phase3[(num_blocks - 1, num_blocks - 1)](sp_gpu, t, n, BLOCK_SIZE)
    shortest_paths[...] = sp_gpu.cpu().numpy()


# ---------------------------------------------------------
# Execution & Benchmarking Routine
# ---------------------------------------------------------

# tile edge used by each blocked baseline (keep in sync with the defaults above)
_BLOCK = {"fw_blocked_4": 16, "fw_par_blocked_6": 32, "fw_blocked_more_par_7": 32}


def roofline_bytes(name, n):
    if name.startswith("0_python"):
        return None  # runner gives Python rows the start row's AI
    b = _BLOCK.get(name)
    return 16 * n**3 / b if b else 16 * n**3


def make_complete_graph(n, seed=42):
    """
    Complete graph with possibly negative edges, no negative cycles,
    and zero diagonal.
    """
    rng = np.random.default_rng(seed)

    base = np.abs(rng.standard_normal((n, n)))
    potential = rng.standard_normal(n)

    matrix = base + potential[:, None] - potential[None, :]
    np.fill_diagonal(matrix, 0.0)

    return matrix.astype(np.float64, copy=False)


def run_benchmark(matrix_size=512):
    global N
    N = matrix_size
    in_mtx = make_complete_graph(N)
    out_mtx = np.zeros((N, N), dtype=np.float64)

    # Compute ground truth reference solution for correctness verification
    expected = floyd_warshall(in_mtx)
    total_flops = N**3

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
    N_py = N
    in_mtx_py, out_mtx_py = in_mtx[:N_py, :N_py].copy(), np.zeros(
        (N_py, N_py), dtype=np.float64
    )
    expected_py = floyd_warshall(in_mtx_py)

    t0 = time.perf_counter()
    fw_python_0(in_mtx_py, out_mtx_py)
    py_elapsed = time.perf_counter() - t0
    py_gflops = (N_py**3) / py_elapsed / 1e9
    py_correct = np.allclose(out_mtx_py, expected_py, rtol=1e-5, atol=1e-5)

    results.append(("0_python_naive", py_gflops, py_elapsed, py_correct))

    # Baseline functions list
    functions = [
        fw_numba_1,
        fw_opt_flags_2,
        fw_simd_3,
        fw_blocked_4,
        fw_parallel_i_5,
        fw_par_blocked_6,
        fw_blocked_more_par_7,
        fw_gpu_wf_8,
        fw_gpu_blocked_9,
    ]

    for fn in functions:
        gflops, elapsed, is_correct = measure(fn)
        results.append((fn.__name__, gflops, elapsed, is_correct))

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

    print(
        f"\nRunning Floyd Warshall Benchmarks for Matrix Size {N_input}x{N_input}...\n"
    )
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

        print(
            f"| {name:<33} | {gflops:10.3f} | {abs_speedup:12.2f}x | {rel_speedup:12.2f}x | {status:<8} |"
        )
        prev_elapsed = elapsed

    print(divider)
    Path("asm-files").mkdir(parents=True, exist_ok=True)
    with open(f"./asm-files/{fw_simd_3.__name__}.asm", "w", encoding="utf-8") as out:
        out.write(list(fw_simd_3.inspect_asm().values())[0])
    with open(
        f"./asm-files/{fw_parallel_i_5.__name__}.asm", "w", encoding="utf-8"
    ) as out:
        out.write(list(fw_parallel_i_5.inspect_asm().values())[0])
    with open(f"./asm-files/{update_block.__name__}.asm", "w", encoding="utf-8") as out:
        out.write(list(update_block.inspect_asm().values())[0])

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
    Path("results/plots").mkdir(parents=True, exist_ok=True)
    plt.savefig("./results/plots/numba-floyd-warshall-benchmark-performance.png")
