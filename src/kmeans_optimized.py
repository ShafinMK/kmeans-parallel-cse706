import numpy as np
import time
from multiprocessing import Pool


def _worker_optimized(args):
    """Worker returns a flat 1D array: [sums_flat, counts_flat, inertia]"""
    X_chunk, centroids = args
    k = centroids.shape[0]
    d = X_chunk.shape[1]

    diff = X_chunk[:, np.newaxis, :] - centroids[np.newaxis, :, :]
    sq_dist = np.sum(diff ** 2, axis=2)
    labels = np.argmin(sq_dist, axis=1)

    local_sums = np.zeros((k, d), dtype=np.float64)
    local_counts = np.zeros(k, dtype=np.float64)  # float64 so everything stacks cleanly

    for j in range(k):
        mask = labels == j
        cnt = mask.sum()
        if cnt > 0:
            local_sums[j] = X_chunk[mask].sum(axis=0)
            local_counts[j] = cnt

    min_sq_dist = sq_dist[np.arange(X_chunk.shape[0]), labels]
    local_inertia = float(min_sq_dist.sum())

    # Flatten everything into one 1D array of length k*d + k + 1
    flat = np.concatenate([
        local_sums.ravel(),
        local_counts.ravel(),
        np.array([local_inertia], dtype=np.float64),
    ])
    return flat


def init_centroids_random(X, k, seed=42):
    rng = np.random.default_rng(seed)
    indices = rng.choice(X.shape[0], size=k, replace=False)
    return X[indices].copy()


def kmeans_optimized_parallel(X, k, n_workers, chunk_size=None,
                              max_iter=100, tol=1e-4, seed=42,
                              init_centroids=None):
    """
    Parallel K-Means with vectorized reduction.
    If chunk_size is None: static chunks (one per worker).
    If chunk_size is given: dynamic chunks of that size.
    """
    start = time.perf_counter()

    if init_centroids is not None:
        centroids = init_centroids.copy()
    else:
        centroids = init_centroids_random(X, k, seed)

    n = X.shape[0]
    d = X.shape[1]
    n_flat = k * d + k + 1  # length of each worker's flat output

    if chunk_size is None:
        chunks = np.array_split(X, n_workers)
    else:
        chunks = [X[i:i + chunk_size] for i in range(0, n, chunk_size)]

    with Pool(processes=n_workers) as pool:
        for it in range(max_iter):
            if chunk_size is None:
                results = pool.map(
                    _worker_optimized,
                    [(chunk, centroids) for chunk in chunks]
                )
            else:
                results = pool.imap_unordered(
                    _worker_optimized,
                    ((chunk, centroids) for chunk in chunks),
                    chunksize=1
                )

            # Vectorized reduction: stack all worker outputs, sum along axis=0
            stacked = np.vstack(list(results))          # shape (num_tasks, n_flat)
            reduced = stacked.sum(axis=0)               # single vectorized sum

            total_sums = reduced[:k * d].reshape(k, d)
            total_counts = reduced[k * d:k * d + k]
            total_inertia = reduced[-1]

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