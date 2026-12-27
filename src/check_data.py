import numpy as np

for size in [25, 50, 100, 250]:
    X = np.load(f"data/covertype_{size}k.npy")
    print(f"--- {size}k ---")
    print("  shape:", X.shape)
    print("  dtype:", X.dtype)
    print("  mean (should be ~0):", X.mean().round(4))
    print("  std  (should be ~1):", X.std().round(4))
    print("  NaN count:", np.isnan(X).sum())