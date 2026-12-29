import pandas as pd

df = pd.read_csv("../results/full_results.csv")

print("Row count:", len(df))
print("\nImplementation counts:")
print(df["impl"].value_counts())

print("\nInertia spread per (size, k):")
for (size, k), g in df.groupby(["size", "k"]):
    spread = (g["inertia"].max() - g["inertia"].min()) / g["inertia"].mean() * 100
    status = "OK" if spread < 0.01 else "CHECK"
    print(f"  size={size}, k={k}: spread={spread:.6f}%  [{status}]")

print("\nMissing values per column:")
print(df.isna().sum())

print("\nPeak memory range (MB):")
print(df.groupby("impl")["peak_memory_mb"].agg(["min", "median", "max"]))