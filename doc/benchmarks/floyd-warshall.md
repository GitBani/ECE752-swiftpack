# Floyd-Warshall Optimizations

This document will describe the various optimizations applied to a naive baseline implementation of the Floyd-Warshall algorithm, their effects, and how a compiler can automate them.

## The Algorithm

An all-pairs shortest-path algorithm that works on weighted graphs, possibly with negative edge weights but no negative cycles.

Imagine you have a map of cities. Some pairs of cities have direct roads between them, and each road has a travel cost (distance, time, or anything else you want to measure). You want to answer this question: What is the cheapest way to travel between every possible pair of cities?

The Floyd-Warshall algorithm gradually discovers better routes by considering whether travelling through an additional city would help.

Suppose there are three cities:

![Example 1](../images/fw-ex1.svg)

Initially, the best known route from A to C is the direct road, which costs 10. But there's another possibility: travel from A to B then from B to C, which costs 6. Going through B is cheaper than going directly from A to C. 

That is the entire intuition behind Floyd–Warshall: For every pair of cities, ask whether travelling through another city gives you a cheaper route.

Floyd-Warshall systematically considers every city as a possible intermediate stop.

Imagine that we're currently considering city B.

For every pair of cities $i$ and $j$, we compare two possibilities:

1. The best route from $i$ to $j$ that we've found so far.
2. A route that travels from $i$ to $k$, then from $k$ to $j$.

We keep whichever is cheaper. Thus, we have: 
$$D[i][j] = \min(D[i][j], D[i][k] + D[k][j])$$

Input to the algorithm is a matrix where element $(i,j)$ stores the edge weight of node $i$ to node $j$. The ouput is a distance matrix where element $(i,j)$ stores the shortest path distance from node $i$ to node $j$.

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

As expected, Floyd-Warshall is memory bound. There are 4 memory accesses for every single FLOP (and addition). Note that the minimum operator does not count towards FLOPs

![Roofline Class](../../demos/roofline_output/roofline_class.svg)

![Roofline Class](../../demos/roofline_output/roofline_floyd_warshall_N512.svg)

## Optimizations

Of course, compiling with Numba over plain python code gives a substantial speedup (~600x). Adding the fath-math flag has little effect since there is only a single FLOP per iteration, and as is, LLVM does not vectorize the kernel anyways.

### Why not reorder loops?

The invariant demands that at iteration $k$, the distance matrix stores the shortest paths from node $i$ to $j$ using nodes $0$ to $k-1$ along the way. Processing a node after $k$ before finalizing breaks the invariant and thus the algorithm.

If we process 0 → 1 using 3 as the intermediate stop before processing 3 → 1 using 2 as the intermediate stop, we get ∞ because we haven't yet discovered the 3 → 1 subpath, which has a cost of 19. Only after processing pivot 2 can we discover that subpath and subsequently use it to find the shortest path from 0 to 1, with a cost of 21.

![Loop reordering animation](../fw-animation-scripts/fw_k_loop_dependency.gif)

### Hoisting / Vectorization-Friendly

We notice that `shortest_paths[i,k]` is loop-invariant in the `j`-loop. So, we can hoist it out. Moreover, the `j`-loop accesses columns of rows `i` and `k`, so we can create aliases to these rows and use a 1-D index (rather than 2-D as we do currently). I call this "row hoisting", as I could not find a name for this. These changes enable Numba to vectorize the loop. This gives us a 16% speedup relative to the plain Numba implementation (`fw_numba_1`).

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

Next, *tiling* (used interchangibly with *blocking*; same with *tiles* and *blocks*) is implemented (`fw_blocked_4`) to gain a speedup from cache reuse. It is rather successful for lower values of N: a 90% speedup over the vectorized kernel (`fw_simd_3`) when N = 512.

To verify that this speedup came from cache reuse, I profiled the both implementations. I used `xctrace` and Apple Instruments. The results are below. They are created by running `benchmarks/floyd-warshall/run_counters_macos.sh`, which uses `benchmarks/floyd-warshall/fw_diagnose_parallel.py`.

![unblocked cache metrics 512](../images/sequential_N512_cache.png)

![blocked cache metrics 512](../images/blocked_N512_cache.png)

Without blocking, we observe a miss rate for loads in the L1D cache of ~5%, a miss rate for accesses in the L2 cache of ~70%, and ~26 billion memory accesses.

With blocking, we observe a miss rate for loads in the L1D cache of ~7%, a miss rate for accesses in the L2 cache of ~27%, and ~17 billion memory accesses.

This verifies my hypothesis. Blocking gives us significantly fewer L2 cache misses and memory accesses.

The same cannot be said as N grows. For N > 512, the performance for the blocked implementation plummets (see the size sweep in the results section below). At N = 2048, it is 60% slower than unblocked.

Profiling reveals the reason.

![unblocked cache metrics 2048](../images/sequential_N2048_cache.png)

![blocked cache metrics 2048](../images/blocked_N2048_cache.png)

At this larger N value, the L1D miss rate skyrockets using tiling, whereas at N = 512 it stayed relatively the same and L2 reuse improved. Without blocking, the L1D miss rate for loads is ~5%. With blocking, its ~79%!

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

Next, we add paralelism. First to the untiled version, then to the tiled version.

At N = 512, the parallel implementation (`fw_parallel_i_5`) is substantially slower than the sequential blocked implementation (`fw_blocked_4`), and is also slower than the non-blocked sequential implementation (`fw_simd_3`). The parallel blocked implementation (`fw_par_blocked_6`), however, unlocks the benefits of parallelism and is significantly faster than all previous implementations.

My hypothesis is that parallelization without blocking is too fine grain. Each thread does not perform enough work to warrant the launching and synchronizing overhead. Blocking, however, parallelizes at a much coarser level: rather than `prange(n)`, its `prange(num_blocks)`. The launch and synchronization overhead is much less relative to the amount of work per thread.

My hypothesis is verified from these flame graphs from the profiling done before.

![Parallel flame graph](../images/parallel_flame_graph_N512.png)

![Parallel blocked flame graph](../images/parblocked_flame_graph_N512.png)

We see that in the untiled parallel implementation, `parallel_for`, which is the i-loop of the algorithm, takes up ~60% of the whole program CPU time, including numba compilation of the function. In the tiled parallel implementation, there are 2 parallel for loops, which use only 3.9% and 3.6% of CPU time. These look at the main thread, which is responisble for launching and synchronizing worker threads. Looking at a specific worker thread for both implementations, we see the synchronization overhead.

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

        # update blocks in same row/col as this the diagonal block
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

Notice that in phase 2, the row and column are updated sequentially. These do not depend on each other, and can also be done in parallel. The implementation below does exactly that, but little speedup was observed. Essentially, for phase 2, the number of threads are doubled and the amount of work per thread is halved.

```python
@njit(parallel=True, fastmath=True)
def fw_blocked_more_par_7(adj_mtx, shortest_paths, block_size=32):
    n = adj_mtx.shape[0]
    shortest_paths[...] = adj_mtx.copy()
    num_blocks = ceil(n / block_size)
    for kb in range(num_blocks):
        # diagonal block
        update_block(shortest_paths, kb, kb, kb, block_size)

        # update blocks in same row/col as this the diagonal block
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

### Results

![Bar Chart](../../benchmarks/floyd-warshall/results/plots/numba-floyd-warshall-benchmark-performance.png)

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

Size Sweep:
![Size sweep](../../benchmarks/floyd-warshall/results/plots/floyd_warshall_size_sweep.png)

Thread Sweep:
![Thread sweep](../../benchmarks/floyd-warshall/results/plots/thread_sweep_gflops_N_1024.png)

## Compiler Automation
