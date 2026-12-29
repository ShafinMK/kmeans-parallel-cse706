import csv
import numpy as np

from memory_utils import MemoryMonitor
from kmeans_sequential import kmeans_sequential
from kmeans_static import kmeans_static_parallel
from kmeans_dynamic import kmeans_dynamic_parallel
from kmeans_optimized import kmeans_optimized_parallel


# ---------------- CONFIG: change these lists for mini / medium / full ----------------
SIZES = [25, 50, 100, 250]                 # mini: [25];            full: [25, 50, 100, 250]
KS = [5, 8, 10]                     # mini: [5];             full: [5, 8, 10]
WORKERS = [1, 2, 4]          # keep as-is for all runs
CHUNK_SIZES = [1000, 5000, 10000]         # mini: [5000];          full: [1000, 5000, 10000]
REPS = 3                     # mini: 1;  medium: 2;   full: 3
OUTPUT_CSV = "../results/full_results.csv"
# ----------------------------------------------------------------------------------


def run_sequential_with_memory(X, k):
    mon = MemoryMonitor()
    mon.start()
    c, labels, inertia, iters, t = kmeans_sequential(X, k)
    peak = mon.stop()
    return inertia, iters, t, peak


def run_static_with_memory(X, k, p):
    mon = MemoryMonitor()
    mon.start()
    c, inertia_mean, iters, t = kmeans_static_parallel(X, k, n_workers=p)
    peak = mon.stop()
    return inertia_mean * X.shape[0], iters, t, peak


def run_dynamic_with_memory(X, k, p, cs):
    mon = MemoryMonitor()
    mon.start()
    c, inertia_mean, iters, t = kmeans_dynamic_parallel(
        X, k, n_workers=p, chunk_size=cs
    )
    peak = mon.stop()
    return inertia_mean * X.shape[0], iters, t, peak


def run_optimized_static_with_memory(X, k, p):
    mon = MemoryMonitor()
    mon.start()
    c, inertia_mean, iters, t = kmeans_optimized_parallel(
        X, k, n_workers=p, chunk_size=None
    )
    peak = mon.stop()
    return inertia_mean * X.shape[0], iters, t, peak


def main():
    rows = []

    for size in SIZES:
        X = np.load(f"../data/covertype_{size}k.npy")
        n = X.shape[0]
        print(f"\n{'=' * 60}\nDataset: {size}k  shape={X.shape}\n{'=' * 60}")

        for k in KS:
            print(f"\n--- K={k} ---")

            # ---------- Sequential ----------
            for rep in range(REPS):
                inertia, iters, t, peak = run_sequential_with_memory(X, k)
                rows.append({
                    "impl": "sequential",
                    "size": size, "k": k, "p": 1, "chunk_size": 0,
                    "rep": rep,
                    "time_s": round(float(t), 4),
                    "inertia": round(float(inertia), 4),
                    "iters": int(iters),
                    "peak_memory_mb": round(peak, 2),
                })
            seq_times = [r["time_s"] for r in rows
                         if r["impl"] == "sequential"
                         and r["size"] == size and r["k"] == k]
            print(f"  sequential: {seq_times}")

            # ---------- Static ----------
            for p in WORKERS:
                for rep in range(REPS):
                    inertia, iters, t, peak = run_static_with_memory(X, k, p)
                    rows.append({
                        "impl": "static",
                        "size": size, "k": k, "p": p, "chunk_size": 0,
                        "rep": rep,
                        "time_s": round(float(t), 4),
                        "inertia": round(float(inertia), 4),
                        "iters": int(iters),
                        "peak_memory_mb": round(peak, 2),
                    })
                st_times = [r["time_s"] for r in rows
                            if r["impl"] == "static"
                            and r["size"] == size and r["k"] == k and r["p"] == p]
                print(f"  static p={p}: {st_times}")

            # ---------- Dynamic ----------
            for cs in CHUNK_SIZES:
                for p in WORKERS:
                    for rep in range(REPS):
                        inertia, iters, t, peak = run_dynamic_with_memory(X, k, p, cs)
                        rows.append({
                            "impl": "dynamic",
                            "size": size, "k": k, "p": p, "chunk_size": cs,
                            "rep": rep,
                            "time_s": round(float(t), 4),
                            "inertia": round(float(inertia), 4),
                            "iters": int(iters),
                            "peak_memory_mb": round(peak, 2),
                        })
                print(f"  dynamic cs={cs}: done")

            # ---------- Optimized (static mode) ----------
            for p in WORKERS:
                for rep in range(REPS):
                    inertia, iters, t, peak = run_optimized_static_with_memory(X, k, p)
                    rows.append({
                        "impl": "optimized_static",
                        "size": size, "k": k, "p": p, "chunk_size": 0,
                        "rep": rep,
                        "time_s": round(float(t), 4),
                        "inertia": round(float(inertia), 4),
                        "iters": int(iters),
                        "peak_memory_mb": round(peak, 2),
                    })
                op_times = [r["time_s"] for r in rows
                            if r["impl"] == "optimized_static"
                            and r["size"] == size and r["k"] == k and r["p"] == p]
                print(f"  optimized_static p={p}: {op_times}")

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()