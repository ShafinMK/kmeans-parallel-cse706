import csv
import numpy as np
from kmeans_sequential import kmeans_sequential
from kmeans_dynamic import kmeans_dynamic_parallel


def main():
    rows = []

    for size in [25, 50, 100, 250]:
        X = np.load(f"../data/covertype_{size}k.npy")
        k = 5
        _, _, _, _, t_seq = kmeans_sequential(X, k)
        print(f"\n=== {size}k (sequential: {t_seq:.3f}s) ===")

        for cs in [1000, 5000, 10000]:
            print(f"  --- chunk_size={cs} ---")
            for p in [1, 2, 4]:
                _, inertia_mean, iters, t_par = kmeans_dynamic_parallel(
                    X, k, n_workers=p, chunk_size=cs
                )
                speedup = t_seq / t_par
                efficiency = speedup / p
                overhead = p * t_par - t_seq
                print(f"    p={p}: time={t_par:.3f}s, speedup={speedup:.2f}x")

                rows.append({
                    "size": size,
                    "k": k,
                    "p": p,
                    "chunk_size": cs,
                    "t_seq": round(t_seq, 4),
                    "t_par": round(t_par, 4),
                    "speedup": round(speedup, 4),
                    "efficiency": round(efficiency, 4),
                    "overhead": round(overhead, 4),
                    "iters": iters,
                    "inertia": round(inertia_mean * X.shape[0], 4),
                })

    with open("../results/dynamic_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} rows to ../results/dynamic_results.csv")


if __name__ == "__main__":
    main()