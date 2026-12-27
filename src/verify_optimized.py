import numpy as np
from kmeans_sequential import assign_labels, update_centroids, init_centroids_random
from kmeans_optimized import kmeans_optimized_parallel


def kmeans_sequential_fixed_init(X, init, max_iter=100, tol=1e-4):
    centroids = init.copy()
    for it in range(max_iter):
        labels, sq_dist = assign_labels(X, centroids)
        new_centroids = update_centroids(X, labels, centroids.shape[0])
        nan_rows = np.isnan(new_centroids[:, 0])
        new_centroids[nan_rows] = centroids[nan_rows]
        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        if shift < tol:
            break
    return centroids, sq_dist.sum()


if __name__ == "__main__":
    X = np.load("../data/covertype_25k.npy")
    k = 5
    init = init_centroids_random(X, k, seed=123)

    _, inertia_seq = kmeans_sequential_fixed_init(X, init)
    print(f"Sequential inertia: {inertia_seq:.4f}")

    # Static-mode optimized reduction
    for p in [1, 2, 4]:
        _, inertia_mean, iters, t = kmeans_optimized_parallel(
            X, k, n_workers=p, chunk_size=None, init_centroids=init
        )
        inertia_par = inertia_mean * X.shape[0]
        rel = abs(inertia_par - inertia_seq) / inertia_seq * 100
        print(f"[static-mode] p={p}: inertia={inertia_par:.4f}, "
              f"rel_diff={rel:.6f}%, iters={iters}, time={t:.3f}s")

    # Dynamic-mode optimized reduction
    for p in [2, 4]:
        for cs in [5000, 10000]:
            _, inertia_mean, iters, t = kmeans_optimized_parallel(
                X, k, n_workers=p, chunk_size=cs, init_centroids=init
            )
            inertia_par = inertia_mean * X.shape[0]
            rel = abs(inertia_par - inertia_seq) / inertia_seq * 100
            print(f"[dynamic-mode] p={p}, cs={cs}: inertia={inertia_par:.4f}, "
                  f"rel_diff={rel:.6f}%, iters={iters}, time={t:.3f}s")