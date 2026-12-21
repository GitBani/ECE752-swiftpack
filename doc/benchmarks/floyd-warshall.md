# Floyd-Warshall Optimizations

This document will describe the various optimizations applied to a naive baseline implementation of the Floyd-Warshall algorithm, their effects, and how a compiler can automate them.

## The Algorithm

An all-pairs shortest-path algorithm that works on weighted graphs, possibly with negative edge weights but no negative cycles.

Imagine you have a map of cities. Some pairs of cities have direct roads between them, and each road has a travel cost (distance, time, or anything else you want to measure). You want to answer this question: What is the cheapest way to travel between every possible pair of cities?

The Floyd-Warshall algorithm gradually discovers better routes by considering whether travelling through an additional city would help.

Suppose there are three cities:

![Example 1](../images/fw-ex1.svg)

Initially, the best known route from A to C is the direct road, which costs 10. But there's another possibility: travel from A to B then from B to C, which costs 6. Going through B is cheaper than going directly from A to C.

That is the entire intuition behind Floyd-Warshall: For every pair of cities, ask whether travelling through another city gives you a cheaper route.

Floyd-Warshall systematically considers every city as a possible intermediate stop.

Imagine that we're currently considering city B.

For every pair of cities $i$ and $j$, we compare two possibilities:

1. The best route from $i$ to $j$ that we've found so far.
2. A route that travels from $i$ to $k$, then from $k$ to $j$.

We keep whichever is cheaper. Thus, we have:
$$D[i][j] = \min(D[i][j], D[i][k] + D[k][j])$$

Input to the algorithm is a matrix where element $(i,j)$ stores the edge weight of node $i$ to node $j$. The output is a distance matrix where element $(i,j)$ stores the shortest path distance from node $i$ to node $j$.

### Why does it work?

Imagine we have $n$ cities, numbered $0$ through $n-1$.

First, we allow city 0 to be an intermediate stop. Then we allow cities 0 and 1. Then cities 0, 1, and 2. And so on.

At each stage, we have the following invariant:

After considering city $k$, the matrix contains the shortest paths that use only cities $0$ through $k$ as intermediate stops.

The answer is built up by expanding the set of intermediate cities we're allowed to use.

![Animation](../fw-animation-scripts/floyd_warshall_invariant.gif)

### The Naive Implementation

```python
for k in range(n):
    for i in range(n):
        for j in range(n):
            shortest_paths[i, j] = min(
                shortest_paths[i, k] + shortest_paths[k, j],
                shortest_paths[i, j]
            )
```

### Roofline Model

Naive Floyd-Warshall is memory bound. Tiling improves cache reuse, and shifts it to compute-bound. This roofline is run on my laptop (MacBook M5), and excludes the GPU implementations I run on the Nibi cluster.

![Roofline Class](../../demos/roofline_output/roofline_class.svg)

![Roofline Class](../../demos/roofline_output/roofline_floyd_warshall_N512.svg)

## Optimizations

Benchmarking is done both on my laptop (MacBook M5) and on the Nibi cluster.

Of course, compiling with Numba over plain Python code gives a substantial speedup (~850x on Nibi, ~600x on my laptop). Adding the fast-math flag has little effect since there is only a single FLOP per iteration, and as is, LLVM does not vectorize the kernel anyways.

All results discussed in the following sections are on square matrices of size N = 512, unless stated otherwise. I assume input matrices are complete graphs, that is, every pair of nodes has an edge between them.

### Why not reorder loops?

The invariant demands that at iteration $k$, the distance matrix stores the shortest paths from node $i$ to $j$ using nodes $0$ to $k-1$ along the way. Processing a node after $k$ before finalizing breaks the invariant and thus the algorithm.

If we process 0 → 1 using 3 as the intermediate stop before processing 3 → 1 using 2 as the intermediate stop, we get ∞ because we haven't yet discovered the 3 → 1 subpath, which has a cost of 19. Only after processing pivot 2 can we discover that subpath and subsequently use it to find the shortest path from 0 to 1, with a cost of 21.

Either way, other loop orders would not improve cache locality as it would in matrix multiplication since the innermost loop variable (`j`) is used to index columns as-is.

![Loop reordering animation](../fw-animation-scripts/fw_k_loop_dependency.gif)

### Hoisting / Vectorization-Friendly

We notice that `shortest_paths[i,k]` is loop-invariant in the `j`-loop. So, we can hoist it out. Moreover, the `j`-loop accesses columns of rows `i` and `k`, so we can create aliases to these rows and use a 1-D index (rather than 2-D as we do currently). This is called packing, I also refer to it as "row hoisting". These changes enable Numba to vectorize the loop. This implementation performs 3.180 GFLOP/s on Nibi and 3.865 GFLOP/s on my laptop. These are 1.2x and 1.16x speedups relative to the plain Numba implementation with fast-math (`fw_opt_flags_2`), respectively.

```python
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
```

### Tiling (or Blocking)

Next, *tiling* (used interchangeably with *blocking*; same with *tiles* and *blocks*) is implemented (`fw_blocked_4`) to gain a speedup from cache reuse. It is rather successful for lower values of N on my laptop (MacBook M5): 7.348 GFLOP/s, a 1.9x speedup over the vectorized kernel (`fw_simd_3`) when N = 512. On the Nibi cluster, there is little effect: 3.118 GFLOP/s, 0.98x the speed of `fw_simd_3`. Architecture-specific tuning must be done to have a consistent speedup.

On my laptop, I verify that this speedup came from cache reuse by profiling both implementations. I used `xctrace` and Apple Instruments. The results are below. They are created by running `benchmarks/floyd-warshall/run_counters_macos.sh`, which uses `benchmarks/floyd-warshall/fw_diagnose_parallel.py`.

![unblocked cache metrics 512](../images/sequential_N512_cache.png)

![blocked cache metrics 512](../images/blocked_N512_cache.png)

Without blocking, we observe a miss rate for loads in the L1D cache of ~5%, a miss rate for accesses in the L2 cache of ~70%, and ~26 billion memory accesses.

With blocking, we observe a miss rate for loads in the L1D cache of ~7%, a miss rate for accesses in the L2 cache of ~27%, and ~17 billion memory accesses.

This verifies my hypothesis. Blocking gives us significantly fewer L2 cache misses and memory accesses.

The same cannot be said as N grows. For N > 512, the performance for the blocked implementation plummets (see the size sweep in the results section below). At N = 2048, it is 60% slower than unblocked. Profiling reveals the reason.

![unblocked cache metrics 2048](../images/sequential_N2048_cache.png)

![blocked cache metrics 2048](../images/blocked_N2048_cache.png)

At this larger N value, the L1D miss rate skyrockets using tiling, whereas at N = 512 it stayed relatively the same and L2 reuse improved. Without blocking, the L1D miss rate for loads is ~5%. With blocking, it's ~79%!

Further experimenting with different block sizes can be done. At N < 512, the block size was 16. For N > 512, it was 32.

#### How it works

As previously established, the outermost loop (k) is sequential: later iterations depend on previous ones. This affects tiling: the locations read from a block must have completed a full k-iteration beforehand.

Say the block size is $B$. This means that every iteration of the blocked algorithm corresponds to $B$ iterations of the unblocked implementation. A tile $A$ must be updated after all the tiles it reads from within the current iteration. This gives us three phases:

1. Diagonal block. All reads within this blocks are self-contained. Therefore, it has no dependencies and is updated first in the current iteration.
2. Along the same row/column of the diagonal block. All reads occur within itself and the diagonal tile. That is, these tiles depend on the diagonal tile and must be updated after. Note that the tiles along the same row and tile as the diagonal block do not depend on each other, so these tiles can be updated in parallel (next section).
3. All other blocks. Reads performed from these blocks will depend on the blocks along the same row and column as the diagonal block of this iteration. These updates are independent of each other, similar to (2).

![Blocking animation](../fw-animation-scripts/blocked_fw_phases.gif)

Below is the code that implements this. `update_block` is a micro-kernel applying the Floyd-Warshall algorithm to a block of the input matrix.

```python
@njit(fastmath=True)
def fw_blocked_4(adj_mtx, shortest_paths, block_size=16):
    n = adj_mtx.shape[0]
    shortest_paths[...] = adj_mtx.copy()
    num_blocks = ceil(n / block_size)
    for kb in range(num_blocks):
        # diagonal block
        update_block(shortest_paths, kb, kb, kb)

        # update blocks in same row/col as this the diagonal block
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
```

### Parallel

Next, we add parallelism. First to the untiled version, then to the tiled version.

The results vary drastically between Nibi and my laptop.

On Nibi, the parallel implementation (`fw_parallel_i_5`) is almost 5x faster than the sequential blocked implementation. It performs 15.295 GFLOP/s. Tiling the parallelized implementation (`fw_par_blocked_6`) achieves a further speedup: 24.163 GFLOP/s, 1.58x faster than `fw_parallel_i_5`.

On my laptop, `fw_parallel_i_5` is substantially slower than `fw_blocked_4`: 3.323 GFLOP/s, 0.45x the speed of `fw_blocked_4`. It's even slower than the untiled implementation (which was slower than the tiled one on my laptop). However, tiling the parallel implementation unlocks the benefits of parallelism and is significantly faster than all previous implementations (on my laptop): 17.166 GFLOP/s.

Let's investigate why parallelization slows down the algorithm on my laptop when tiling is not also done. My hypothesis is that parallelization without blocking is too fine grain. Each thread does not perform enough work to warrant the launching and synchronizing overhead. Blocking, however, parallelizes at a much coarser level: rather than `prange(n)`, it's `prange(num_blocks)`. The launch and synchronization overhead is much less relative to the amount of work per thread.

My hypothesis is verified from these flame graphs from the profiling done before.

![Parallel flame graph](../images/parallel_flame_graph_N512.png)

![Parallel blocked flame graph](../images/parblocked_flame_graph_N512.png)

We see that in the untiled parallel implementation, `parallel_for`, which is the i-loop of the algorithm, takes up ~60% of the whole program CPU time, including numba compilation of the function. In the tiled parallel implementation, there are 2 parallel for loops, which use only 3.9% and 3.6% of CPU time. These look at the main thread, which is responsible for launching and synchronizing worker threads. Looking at a specific worker thread for both implementations, we see the synchronization overhead.

![Parallel worker flame graph](../images/parallel_worker_flame_graph_N512.png)

![Parallel blocked worker flame graph](../images/parblocked_worker_flame_graph_N512.png)

The untiled parallel worker thread spends 61.9% of its CPU time waiting (`_pthread_cond_wait`), then 5.3% of its CPU time signaling (`_pthread_cond_signal`). The tiled parallel thread only spends 14.3% of its CPU time waiting and 0.6% of its CPU time signaling.

The other worker threads follow a similar pattern. This verifies my hypothesis.

The code for the parallel-blocked implementation is below.

```python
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
```

Notice that in phase 2, the row and column are updated sequentially. These do not depend on each other, and can also be done in parallel. The implementation below does exactly that, but little effect was observed on both Nibi and my laptop. Essentially, for phase 2, the number of threads is doubled and the amount of work per thread is halved.

```python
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
```

### GPU

Next, we move to the GPU, using Triton. The CPU implementations parallelize across a handful of cores, whereas the GPU runs thousands of threads at once, so the question is how to expose enough independent work. Benchmarking is done on the Nibi cluster only.

#### Wavefront

The `k`-loop is still sequential, so it stays on the host: one kernel launch per `k` (`fw_gpu_wf_8`). Within a single `k`, every `(i, j)` update is independent. The launch is a 2-D grid of `ceil(n / BLOCK_SIZE)^2` programs.

This performs 20.911 GFLOP/s, which is 0.89x the best CPU implementation (`fw_par_blocked_6`). My hypothesis is that this is memory-bound and launch-bound. Thus, I next implement the same three-phase blocking optimization from before to improve reuse.

#### Blocked

The blocked version (`fw_gpu_blocked_9`) applies the same three-phase decomposition as the CPU tiled implementation, so that a tile is loaded once, relaxed through `BLOCK_SIZE` consecutive values of `k`, and stored once. The host loop now runs over `num_blocks` rounds instead of `n` values of `k`, with three launches per round (one for each phase).

The first phase is the diagonal tile. One program runs full Floyd-Warshall on a B by B tile, where B = `BLOCK_SIZE`. The row and column for step `kk` live inside the tile being modified, and Triton cannot index a register tensor with a runtime value, so I extract them with a masked reduction: `tl.where` blanks everything except line `kk` with `inf`, and `tl.min` along the other axis collapses it to a vector. The cost is $O(B^2)$ per step for 2B numbers, but it only runs on one tile per round. This is the only place the extraction is needed.

Phase 2 involves the tiles along the same row or column as the diagonal tile, using a single kernel with `2 * (num_blocks - 1)` programs. The first half are row tiles `(t, j)`, the second half are column tiles `(j, t)`.

```python
is_row = pid < T - 1
j = tl.where(is_row, pid, pid - (T - 1))
j = j + (j >= t).to(tl.int32)
ti = tl.where(is_row, t, j)
tj = tl.where(is_row, j, t)
```

Phase 3 involves the remaining tiles, using a `(num_blocks - 1) x (num_blocks - 1)` grid with a shift on each axis so no program lands on row `t` or column `t`.

Phases 2 and 3 share the same loop body. The strips are read straight from global memory with the global pivot `k = t * BLOCK_SIZE + kk`, while the tile stays in registers:

```python
for kk in range(BLOCK_SIZE):
    k = t * BLOCK_SIZE + kk
    k_ok = k < n
    i_to_k = tl.load(sp + offs_i * n + k, mask=mask_i & k_ok, other=float("inf"))
    k_to_j = tl.load(sp + k * n + offs_j, mask=mask_j & k_ok, other=float("inf"))
    tile = tl.minimum(tile, i_to_k[:, None] + k_to_j[None, :])
```

The padding for `n` not a multiple of `B` is handled by loading `inf` for masked-off entries. `inf` is the identity of `min` and absorbs additions, so padded entries never contaminate real ones, and all stores are masked.

This reaches 72.045 GFLOP/s, a 3.45x speedup over the wavefront kernel and about 3x the best CPU implementation. This is by far the best implementation.

### Results

On the Nibi cluster, in the `benchmarks/floyd-warshall` directory, run:

```txt
sbatch --job-name=fw_bench --account=def-kazem_gpu --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1 --cpus-per-task=8 --mem=8G --time=00:10:00 --export=ALL,NUMBA_NUM_THREADS=8 --output=%x-%j.out --wrap="python -u floyd_warshall_numba_bench.py"
```

![Bar Chart](../../benchmarks/floyd-warshall/results/plots/numba-floyd-warshall-benchmark-performance.png)

On the Nibi cluster:

| Baseline Implementation | GFLOP/s | Abs Speedup | Rel Speedup | Correct |
| :--- | ---: | ---: | ---: | :---: |
| `0_python_naive` | 0.003 | 1.00x | 1.00x | PASS |
| `fw_numba_1` | 2.685 | 852.71x | 852.71x | PASS |
| `fw_opt_flags_2` | 2.659 | 844.28x | 0.99x | PASS |
| `fw_simd_3` | 3.180 | 1009.64x | 1.20x | PASS |
| `fw_blocked_4` | 3.118 | 989.99x | 0.98x | PASS |
| `fw_parallel_i_5` | 15.295 | 4856.52x | 4.91x | PASS |
| `fw_par_blocked_6` | 24.163 | 7672.53x | 1.58x | PASS |
| `fw_blocked_more_par_7` | 23.430 | 7439.51x | 0.97x | PASS |
| `fw_gpu_wf_8` | 20.911 | 6639.91x | 0.89x | PASS |
| `fw_gpu_blocked_9` | 72.045 | 22876.04x | 3.45x | PASS |

On my laptop (MacBook M5):

| Baseline Implementation | GFLOP/s | Abs Speedup | Rel Speedup | Correct |
| :--- | ---: | ---: | ---: | :---: |
| `0_python_naive` | 0.006 | 1.00x | 1.00x | PASS |
| `fw_numba_1` | 3.332 | 595.36x | 595.36x | PASS |
| `fw_opt_flags_2` | 3.333 | 595.48x | 1.00x | PASS |
| `fw_simd_3` | 3.865 | 690.64x | 1.16x | PASS |
| `fw_blocked_4` | 7.348 | 1312.82x | 1.90x | PASS |
| `fw_parallel_i_5` | 3.323 | 593.66x | 0.45x | PASS |
| `fw_par_blocked_6` | 17.166 | 3067.17x | 5.17x | PASS |
| `fw_blocked_more_par_7` | 17.476 | 3122.46x | 1.02x | PASS |

#### Size Sweep

On the Nibi cluster, in the `benchmarks/floyd-warshall` directory, run:

```txt
sbatch --job-name=fw_ss --account=def-kazem_gpu --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1 --cpus-per-task=8 --mem=8G --time=00:20:00 --export=ALL,NUMBA_NUM_THREADS=8 --output=%x-%j.out --wrap="python -u fw_size_sweep.py"
```

![Size sweep](../../benchmarks/floyd-warshall/results/plots/floyd_warshall_size_sweep.png)

A key result from the size sweep is how well the tiled GPU implementation scales. At N = 8192, I measured 182 GFLOP/s.

#### Thread Sweep

On the Nibi cluster, in the `benchmarks/floyd-warshall` directory, run:

```txt
sbatch --job-name=fw_ts --cpus-per-task=8 --mem=8G --time=00:10:00 --export=ALL,NUMBA_NUM_THREADS=8 --output=%x-%j.out --wrap="python -u fw_thread_sweep.py"
```

![Thread sweep](../../benchmarks/floyd-warshall/results/plots/thread_sweep_gflops_N_2048.png)

## Compiler Automation

I automate the optimization applied in `fw_simd_3`: hoisting and packing (which I call row-hoisting). I do not assume that the input is specifically Floyd-Warshall, this approach works for arbitrarily nested `for` loops performing arbitrary operations that involve indexing an array. It is not perfectly general, and the limitations are discussed below.

Hoisting works as follows. `for` loops are recursively visited until the innermost loop. All subscripts in the loop body are checked to see if they use the loop variable. If not, it is added into the candidate set. For all unique elements in the candidate set, a temporary name and an assignment node to that name are created, and all uses of the candidate are replaced with the temporary variable. All such assignment statements are moved to the parent `for`'s body. Then the parent `for` loop is analyzed (since we visited recursively) and the process repeats.

Applying the compiler pass to this function:

```python
    def fw(adj_mtx, shortest_paths):
        n = adj_mtx.shape[0]
        shortest_paths[...] = adj_mtx.copy()

        for k in range(n):
            for i in range(n):
                for j in range(n):
                    shortest_paths[i, j] = min(
                        shortest_paths[i, k] + shortest_paths[k, j],
                        shortest_paths[i, j],
                    )
```

Transforms the source to this:

```python
    def fw(adj_mtx, shortest_paths):
        n = adj_mtx.shape[0]
        shortest_paths[...] = adj_mtx.copy()
        for k in range(n):
            for i in range(n):
                _invariant_0 = shortest_paths[i, k]
                for j in range(n):
                    shortest_paths[i, j] = min(
                        _invariant_0 + shortest_paths[k, j],
                        shortest_paths[i, j],
                    )
```

The loop-invariant access `shortest_paths[i, k]` is hoisted up and replaced with `_invariant_0`.

A limitation of this pass is that invariance is determined by syntax alone (if the subscript does not use loop variable by name). For example, `A[j]` in a loop with variable `k` will be hoisted out, even if `j` depends on `k`. To extend this work, a dataflow graph can be used for true invariance analysis.

Next is packing, which I call row-hoisting here. The purpose is to enable vectorization by the compiler (currently, the 2-D access prevents it). By creating an alias for the row being used and hoisting that alias to the `for` body with the loop variable used to index the row, we can have a 1-D access which gets vectorized.

A similar approach to hoisting is used to implement this, with some additional state. A mapping is maintained between loop variable names and the `for` node they correspond to. On visiting a `for` node, a new entry in the mapping is created, then the body is recursively visited. This is done so that a candidate can be hoisted to the `for` node with the loop variable used to index its row. Candidates are found similarly to before. For every candidate, an alias to the row being accessed is created, and that alias is inserted into the `for` body corresponding to the loop variable indexing the row (the `for` node is found using the mapping). Then, uses of the candidate are replaced with the alias indexed by the loop variable that indexes the column (which is the loop variable of the current `for`).

Applying this pass after hoisting gives the following code, which is now vectorizable by LLVM (whereas before it was not).

```python
    def fw(adj_mtx, shortest_paths):
        n = adj_mtx.shape[0]
        shortest_paths[...] = adj_mtx.copy()
        for k in range(n):
            _row_invariant_1 = shortest_paths[k]
            for i in range(n):
                _row_invariant_0 = shortest_paths[i]
                _invariant_0 = shortest_paths[i, k]
                for j in range(n):
                    _row_invariant_0[j] = min(_invariant_0 + _row_invariant_1[j], _row_invariant_0[j])
```
