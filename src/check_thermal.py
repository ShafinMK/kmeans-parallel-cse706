import numpy as np
import time
from kmeans_sequential import kmeans_sequential

X = np.load("../data/covertype_250k.npy")
k = 5

times = []
for i in range(3):
    _, _, inertia, iters, t = kmeans_sequential(X, k)
    times.append(t)
    print(f"run {i+1}: t={t:.3f}s, iters={iters}, inertia={inertia:.2f}")

print(f"\nmedian time: {np.median(times):.3f}s")
print(f"min time:    {min(times):.3f}s")
print(f"max time:    {max(times):.3f}s")

# Compare with what Table 1 implied
implied_t_seq_from_table1 = 33.1324 * 1.762441  # dynamic cs=10000 p=4, size=250, k=5
print(f"\nImplied t_seq from Table 1 (250k, K=5, dynamic cs=10000): {implied_t_seq_from_table1:.3f}s")
print(f"Your fresh sequential median: {np.median(times):.3f}s")
if np.median(times) < implied_t_seq_from_table1 * 0.9:
    print("-> Fresh sequential is FASTER than implied. Thermal drift or measurement artifact CONFIRMED.")
else:
    print("-> Fresh sequential is close to implied. Speedup numbers are reliable.")