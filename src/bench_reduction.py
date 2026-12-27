import numpy as np
import time
import pickle

k = 5
d = 54
p_values = [1, 2, 4, 8, 16]  # include larger p to show the scaling trend
n_trials = 1000

rng = np.random.default_rng(0)

print("=== Reduction micro-benchmark (p = number of workers) ===")
print(f"{'p':>4} | {'basic (ms)':>12} | {'optimized (ms)':>15} | {'speedup':>8}")
print("-" * 50)

for p in p_values:
    # Simulate p worker outputs
    local_sums_list = [rng.random((k, d)) for _ in range(p)]
    local_counts_list = [rng.integers(0, 1000, size=k).astype(np.int64) for _ in range(p)]
    local_inertia_list = [float(rng.random() * 1000) for _ in range(p)]

    # Basic: Python loop over tuples (what static/dynamic do)
    t0 = time.perf_counter()
    for _ in range(n_trials):
        total_sums = np.zeros((k, d), dtype=np.float64)
        total_counts = np.zeros(k, dtype=np.int64)
        total_inertia = 0.0
        for ls, lc, li in zip(local_sums_list, local_counts_list, local_inertia_list):
            total_sums += ls
            total_counts += lc
            total_inertia += li
    basic_time = (time.perf_counter() - t0) / n_trials * 1000  # ms

    # Optimized: stack flat arrays, single vectorized sum
    flat_list = [
        np.concatenate([ls.ravel(), lc.astype(np.float64), np.array([li])])
        for ls, lc, li in zip(local_sums_list, local_counts_list, local_inertia_list)
    ]
    t0 = time.perf_counter()
    for _ in range(n_trials):
        stacked = np.vstack(flat_list)
        reduced = stacked.sum(axis=0)
        total_sums = reduced[:k * d].reshape(k, d)
        total_counts = reduced[k * d:k * d + k]
        total_inertia = reduced[-1]
    opt_time = (time.perf_counter() - t0) / n_trials * 1000  # ms

    print(f"{p:>4} | {basic_time:>12.4f} | {opt_time:>15.4f} | {basic_time / opt_time:>8.2f}x")