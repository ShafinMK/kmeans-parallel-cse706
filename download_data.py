from sklearn.datasets import fetch_covtype
import numpy as np

# Download and load (first run will automatically download, may take a few minutes)
covtype = fetch_covtype(as_frame=True)
X = covtype.data.values  # 54 features, numpy array
print("Data shape:", X.shape)  # Should output (581012, 54)

# Save as .npy for quick loading in subsequent experiments
np.save("covertype_full.npy", X)
print("Saved covertype_full.npy")