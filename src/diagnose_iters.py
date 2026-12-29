import pandas as pd

df = pd.read_csv("../results/full_results.csv")

print("=== Iterations per (size, k, impl) ===")
summary = df.groupby(["size", "k", "impl"])["iters"].agg(["min", "median", "max"])
print(summary.to_string())

print("\n=== Iterations per (size, k, impl, chunk_size) for dynamic ===")
dyn = df[df["impl"] == "dynamic"]
summary2 = dyn.groupby(["size", "k", "chunk_size"])["iters"].agg(["min", "median", "max"])
print(summary2.to_string())

print("\n=== For each (size, k): do all impls converge in the same number of iterations? ===")
for (size, k), g in df.groupby(["size", "k"]):
    iter_vals = g["iters"].unique()
    if len(iter_vals) == 1:
        print(f"  size={size}, k={k}: all converge in {iter_vals[0]} iterations  [consistent]")
    else:
        print(f"  size={size}, k={k}: iteration counts vary: {sorted(iter_vals)}  [CHECK]")