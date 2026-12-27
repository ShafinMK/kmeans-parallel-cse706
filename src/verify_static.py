import numpy as np
from kmeans_sequential import assign_labels, update_centroids, init_centroids_random
from kmeans_static import kmeans_static_parallel


def kmeans_sequential_fixed_init(X, init, max_iter=100, tol=1e-4):
    """Run sequential K-Means starting from a given initial centroids array"""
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

    # Sequential with fixed init
    c_seq, inertia_seq = kmeans_sequential_fixed_init(X, init)
    print(f"Sequential inertia (fixed init): {inertia_seq:.2f}")

    # Parallel with the SAME init, for p=2 and p=4
    for p in [1, 2, 4]:
        c_par, inertia_mean, iters, t_par = kmeans_static_parallel(
            X, k, n_workers=p, init_centroids=init
        )
        inertia_par = inertia_mean * X.shape[0]  # convert mean back to sum for comparison

        diff = abs(inertia_par - inertia_seq)
        rel = diff / inertia_seq * 100
        print(f"p={p}: parallel inertia={inertia_par:.2f}, diff={diff:.4f} ({rel:.4f}%), "
              f"iters={iters}, time={t_par:.3f}s")