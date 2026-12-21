import numpy as np
from swiftpack import swiftpack
from scipy.sparse.csgraph import floyd_warshall

from swiftpack.scheduler import VectorizationPrepPass, Scheduler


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


if __name__ == "__main__":
    N = 256
    in_mtx = make_complete_graph(N)
    out_mtx = np.zeros((N, N), dtype=np.float64)

    # Function decorated with custom scheduling strategy
    @swiftpack(scheduler=VectorizationPrepPass(), fastmath=True)
    def floyd_warshall_swiftpack(adj_mtx, shortest_paths):
        n = adj_mtx.shape[0]
        shortest_paths[...] = adj_mtx.copy()
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    shortest_paths[i, j] = min(
                        shortest_paths[i, k] + shortest_paths[k, j],
                        shortest_paths[i, j],
                    )

    # Run transformed JIT function
    floyd_warshall_swiftpack(in_mtx, out_mtx)

    # Correctness check against standard Floyd-Warshall
    assert np.allclose(out_mtx, floyd_warshall(in_mtx)), "Verification Failed!"
    print("\nResult verified successfully against the SciPy implementation!")
