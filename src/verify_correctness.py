import numpy as np
from kmeans_sequential import assign_labels, update_centroids, init_centroids_random


def kmeans_with_fixed_init(X, init_centroids, max_iter=100, tol=1e-4):
    centroids = init_centroids.copy()
    for it in range(max_iter):
        labels, sq_dist = assign_labels(X, centroids)
        new_centroids = update_centroids(X, labels, centroids.shape[0])
        nan_rows = np.isnan(new_centroids[:, 0])
        new_centroids[nan_rows] = centroids[nan_rows]
        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        if shift < tol:
            break
    return centroids, labels, sq_dist.sum()


if __name__ == "__main__":
    from sklearn.cluster import KMeans

    X = np.load("../data/covertype_25k.npy")
    k = 5
    init = init_centroids_random(X, k, seed=123)

    c_own, l_own, inertia_own = kmeans_with_fixed_init(X, init)
    print(f"Own implementation inertia: {inertia_own:.2f}")

    km = KMeans(n_clusters=k, init=init, n_init=1, max_iter=100, tol=1e-4)
    km.fit(X)
    print(f"sklearn inertia:            {km.inertia_:.2f}")
    print(f"Difference:                 {abs(inertia_own - km.inertia_):.2f}")
    print(f"Relative difference:        {abs(inertia_own - km.inertia_) / km.inertia_ * 100:.4f}%")