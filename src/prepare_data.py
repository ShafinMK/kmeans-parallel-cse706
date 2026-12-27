import numpy as np
from sklearn.preprocessing import StandardScaler

# Load raw data (already downloaded in previous step)
X_full = np.load("covertype_full.npy")
print("Full dataset shape:", X_full.shape)

# Standardize the full dataset once
# Why standardize the full dataset first then sample?
# Because K-Means is sensitive to feature scale; standardizing globally ensures
# all subsets share the same scale, making comparisons across dataset sizes fair
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_full)
print("Standardization done.")

# Use a fixed random seed so every run samples the exact same data
rng = np.random.default_rng(42)

for size in [25000, 50000, 100000, 250000]:
    indices = rng.choice(X_scaled.shape[0], size=size, replace=False)
    subset = X_scaled[indices]
    filename = f"data/covertype_{size // 1000}k.npy"
    np.save(filename, subset)
    print(f"Saved {filename}  shape={subset.shape}")