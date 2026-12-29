import pandas as pd

df = pd.read_csv("../results/full_results.csv")

# Median per configuration
agg = (
    df.groupby(["impl", "size", "k", "p", "chunk_size"], as_index=False)
      .agg(
          time_median=("time_s", "median"),
          time_std=("time_s", "std"),
          inertia_median=("inertia", "median"),
          peak_memory_median=("peak_memory_mb", "median"),
          iters_median=("iters", "median"),
      )
)

# Sequential baseline per (size, k)
seq = agg[agg["impl"] == "sequential"][["size", "k", "time_median"]].rename(
    columns={"time_median": "t_seq"}
)
agg = agg.merge(seq, on=["size", "k"], how="left")

# Derived metrics
agg["speedup"] = agg["t_seq"] / agg["time_median"]
agg["efficiency"] = agg["speedup"] / agg["p"]
agg["overhead"] = agg["p"] * agg["time_median"] - agg["t_seq"]

agg.to_csv("../results/aggregated_results.csv", index=False)
print(f"Saved {len(agg)} rows to ../results/aggregated_results.csv")
print("\nSample:")
print(agg.head(15).to_string(index=False))