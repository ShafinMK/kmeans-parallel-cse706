import numpy as np
import time
from multiprocessing import Pool


def _worker_static(args):
    """Worker function: process one chunk, return local sums and counts"""
    X_chunk, centroids = args
    k = centroids.shape[0]
    d = X_chunk.shape[1]

    # Distance calculation (same vectorized formula as sequential)
    diff = X_chunk[:, np.newaxis, :] - centroids[np.newaxis, :, :]
    sq_dist = np.sum(diff ** 2, axis=2)
    labels = np.argmin(sq_dist, axis=1)

    # Local aggregation
    local_sums = np.zeros((k, d), dtype=np.float64)
    local_counts = np.zeros(k, dtype=np.int64)

    for j in range(k):
        mask = labels == j
        cnt = mask.sum()
        if cnt > 0:
            local_sums[j] = X_chunk[mask].sum(axis=0)
            local_counts[j] = cnt

    # Also return sum of squared distances for inertia
    min_sq_dist = sq_dist[np.arange(X_chunk.shape[0]), labels]
    local_inertia = float(min_sq_dist.sum())

    return local_sums, local_counts, local_inertia


def init_centroids_random(X, k, seed=42):
    rng = np.random.default_rng(seed)
    indices = rng.choice(X.shape[0], size=k, replace=False)
    return X[indices].copy()


def kmeans_static_parallel(X, k, n_workers, max_iter=100, tol=1e-4, seed=42, init_centroids=None):
    """Static data-parallel K-Means"""
    start = time.perf_counter()

    if init_centroids is not None:
        centroids = init_centroids.copy()
    else:
        centroids = init_centroids_random(X, k, seed)
        
    chunks = np.array_split(X, n_workers)
    n = X.shape[0]

    # Create pool once, reuse across iterations (avoids repeated process creation)
    with Pool(processes=n_workers) as pool:
        for it in range(max_iter):
            # Each iteration: send chunks + current centroids to workers
            results = pool.map(
                _worker_static,
                [(chunk, centroids) for chunk in chunks]
            )

            # Aggregate
            total_sums = np.zeros((k, X.shape[1]), dtype=np.float64)
            total_counts = np.zeros(k, dtype=np.int64)
            total_inertia = 0.0

            for local_sums, local_counts, local_inertia in results:
                total_sums += local_sums
                total_counts += local_counts
                total_inertia += local_inertia

            # Compute new centroids
            new_centroids = centroids.copy()
            for j in range(k):
                if total_counts[j] > 0:
                    new_centroids[j] = total_sums[j] / total_counts[j]

            shift = np.linalg.norm(new_centroids - centroids)
            centroids = new_centroids

            if shift < tol:
                break

    elapsed = time.perf_counter() - start
    inertia = total_inertia / n  # mean squared distance; compare with sequential's sum
    return centroids, inertia, it + 1, elapsed


if __name__ == "__main__":
    X = np.load("../data/covertype_25k.npy")
    k = 5

    for p in [1, 2, 4]:
        print(f"--- Static parallel, workers={p} ---")
        c, inertia, iters, t = kmeans_static_parallel(X, k, n_workers=p)
        print(f"  time={t:.3f}s, iterations={iters}, inertia_sum={inertia * X.shape[0]:.2f}")