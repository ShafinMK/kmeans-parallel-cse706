import csv
import numpy as np
from kmeans_sequential import kmeans_sequential
from kmeans_optimized import kmeans_optimized_parallel


def main():
    rows = []

    for size in [25, 50, 100, 250]:
        X = np.load(f"../data/covertype_{size}k.npy")
        k = 5
        _, _, _, _, t_seq = kmeans_sequential(X, k)
        print(f"\n=== {size}k (sequential: {t_seq:.3f}s) ===")

        # Static-mode optimized
        for p in [1, 2, 4]:
            _, inertia_mean, iters, t_par = kmeans_optimized_parallel(
                X, k, n_workers=p, chunk_size=None
            )
            rows.append({
                "size": size, "k": k, "p": p, "mode": "static",
                "chunk_size": 0, "t_seq": round(t_seq, 4),
                "t_par": round(t_par, 4),
                "speedup": round(t_seq / t_par, 4),
                "inertia": round(inertia_mean * X.shape[0], 4),
                "iters": iters,
            })
            print(f"  [static] p={p}: time={t_par:.3f}s")

        # Dynamic-mode optimized
        for cs in [1000, 5000, 10000]:
            for p in [1, 2, 4]:
                _, inertia_mean, iters, t_par = kmeans_optimized_parallel(
                    X, k, n_workers=p, chunk_size=cs
                )
                rows.append({
                    "size": size, "k": k, "p": p, "mode": "dynamic",
                    "chunk_size": cs, "t_seq": round(t_seq, 4),
                    "t_par": round(t_par, 4),
                    "speedup": round(t_seq / t_par, 4),
                    "inertia": round(inertia_mean * X.shape[0], 4),
                    "iters": iters,
                })
                print(f"  [dynamic cs={cs}] p={p}: time={t_par:.3f}s")

    with open("../results/optimized_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} rows to ../results/optimized_results.csv")


if __name__ == "__main__":
    main()