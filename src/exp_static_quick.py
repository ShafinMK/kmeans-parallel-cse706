import numpy as np
from kmeans_sequential import kmeans_sequential
from kmeans_static import kmeans_static_parallel


def main():
    for size in [25, 50, 100, 250]:
        X = np.load(f"../data/covertype_{size}k.npy")
        k = 5
        _, _, _, _, t_seq = kmeans_sequential(X, k)
        print(f"\n=== {size}k (sequential: {t_seq:.3f}s) ===")
        for p in [1, 2, 4]:
            _, _, _, t_par = kmeans_static_parallel(X, k, n_workers=p)
            speedup = t_seq / t_par
            print(f"  p={p}: time={t_par:.3f}s, speedup={speedup:.2f}x")


if __name__ == "__main__":
    main()