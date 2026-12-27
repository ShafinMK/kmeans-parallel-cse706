import numpy as np


def init_centroids_random(X, k, seed=42):
    """Randomly pick k data points as initial centroids"""
    rng = np.random.default_rng(seed)
    indices = rng.choice(X.shape[0], size=k, replace=False)
    return X[indices].copy()


def assign_labels(X, centroids):
    """Assign each point to the nearest centroid; return labels and squared distances"""
    # X: (n, d), centroids: (k, d)
    # Compute squared Euclidean distance using vectorized operations to avoid loops
    # ||x - c||^2 = ||x||^2 - 2 x·c + ||c||^2
    # For each row of X, the ||x||^2 term is the same for all centroids, so it can be omitted when taking argmin
    # But here we need the actual distances, so compute normally
    diff = X[:, np.newaxis, :] - centroids[np.newaxis, :, :]  # (n, k, d)
    sq_dist = np.sum(diff ** 2, axis=2)                       # (n, k)
    labels = np.argmin(sq_dist, axis=1)                       # (n,)
    min_sq_dist = sq_dist[np.arange(X.shape[0]), labels]      # (n,)
    return labels, min_sq_dist


def update_centroids(X, labels, k):
    """Compute new centroids from labels; handle empty clusters"""
    new_centroids = np.zeros((k, X.shape[1]), dtype=X.dtype)
    for j in range(k):
        mask = labels == j
        if mask.any():
            new_centroids[j] = X[mask].mean(axis=0)
        else:
            # Empty cluster: keep the old centroid (or reinitialize randomly)
            # Here we use the old centroid strategy; will be mentioned in the report
            new_centroids[j] = np.nan
    return new_centroids


def kmeans_sequential(X, k, max_iter=100, tol=1e-4, seed=42):
    """Sequential K-Means; returns centroids, labels, inertia, actual_iterations, time"""
    import time
    start = time.perf_counter()

    centroids = init_centroids_random(X, k, seed)
    labels = None
    inertia = None

    for it in range(max_iter):
        labels, sq_dist = assign_labels(X, centroids)
        inertia = sq_dist.sum()

        new_centroids = update_centroids(X, labels, k)
        # If an empty cluster occurs, keep the old centroid for that cluster
        nan_rows = np.isnan(new_centroids[:, 0])
        new_centroids[nan_rows] = centroids[nan_rows]

        # Convergence check: if centroid movement is smaller than tol, stop
        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids

        if shift < tol:
            break

    elapsed = time.perf_counter() - start
    return centroids, labels, inertia, it + 1, elapsed


if __name__ == "__main__":
    # Quick self-test: compare against sklearn on 25k data
    from sklearn.cluster import KMeans
    import time

    X = np.load("../data/covertype_25k.npy")
    k = 5

    print("Running sequential K-Means (own implementation)...")
    c1, l1, inertia1, iters1, t1 = kmeans_sequential(X, k)
    print(f"  time={t1:.3f}s, iterations={iters1}, inertia={inertia1:.2f}")

    print("Running sklearn K-Means (same init, random, n_init=1)...")
    start = time.perf_counter()
    km = KMeans(n_clusters=k, init="random", n_init=1, max_iter=100, random_state=42)
    km.fit(X)
    t2 = time.perf_counter() - start
    print(f"  time={t2:.3f}s, iterations={km.n_iter_}, inertia={km.inertia_:.2f}")