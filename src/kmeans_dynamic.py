import numpy as np
import time
from multiprocessing import Pool


def _worker_dynamic(args):
    """Same worker logic as static: process a chunk, return local sums/counts/inertia"""
    X_chunk, centroids = args
    k = centroids.shape[0]
    d = X_chunk.shape[1]

    diff = X_chunk[:, np.newaxis, :] - centroids[np.newaxis, :, :]
    sq_dist = np.sum(diff ** 2, axis=2)
    labels = np.argmin(sq_dist, axis=1)

    local_sums = np.zeros((k, d), dtype=np.float64)
    local_counts = np.zeros(k, dtype=np.int64)

    for j in range(k):
        mask = labels == j
        cnt = mask.sum()
        if cnt > 0:
            local_sums[j] = X_chunk[mask].sum(axis=0)
            local_counts[j] = cnt

    min_sq_dist = sq_dist[np.arange(X_chunk.shape[0]), labels]
    local_inertia = float(min_sq_dist.sum())

    return local_sums, local_counts, local_inertia


def init_centroids_random(X, k, seed=42):
    rng = np.random.default_rng(seed)
    indices = rng.choice(X.shape[0], size=k, replace=False)
    return X[indices].copy()


def kmeans_dynamic_parallel(X, k, n_workers, chunk_size=5000,
                            max_iter=100, tol=1e-4, seed=42,
                            init_centroids=None):
    """Dynamic task-parallel K-Means using imap_unordered"""
    start = time.perf_counter()

    if init_centroids is not None:
        centroids = init_centroids.copy()
    else:
        centroids = init_centroids_random(X, k, seed)

    n = X.shape[0]
    # Pre-split into small chunks once (same chunks every iteration)
    chunks = [X[i:i + chunk_size] for i in range(0, n, chunk_size)]

    with Pool(processes=n_workers) as pool:
        for it in range(max_iter):
            # imap_unordered: tasks are pulled dynamically as workers free up
            # Results arrive in completion order, which doesn't matter for summation
            results = pool.imap_unordered(
                _worker_dynamic,
                ((chunk, centroids) for chunk in chunks),
                chunksize=1   # each task sent individually -> true dynamic scheduling
            )

            total_sums = np.zeros((k, X.shape[1]), dtype=np.float64)
            total_counts = np.zeros(k, dtype=np.int64)
            total_inertia = 0.0

            for local_sums, local_counts, local_inertia in results:
                total_sums += local_sums
                total_counts += local_counts
                total_inertia += local_inertia

            new_centroids = centroids.copy()
            for j in range(k):
                if total_counts[j] > 0:
                    new_centroids[j] = total_sums[j] / total_counts[j]

            shift = np.linalg.norm(new_centroids - centroids)
            centroids = new_centroids

            if shift < tol:
                break

    elapsed = time.perf_counter() - start
    inertia = total_inertia / n
    return centroids, inertia, it + 1, elapsed