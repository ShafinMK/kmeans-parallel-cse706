import pandas as pd

df = pd.read_csv("../results/aggregated_results.csv")

# ---- Table 1: Speedup at p=4, K=5, per size and impl (main results table) ----
t1 = df[(df["k"] == 5) & (df["p"] == 4)]
t1 = t1[["size", "impl", "chunk_size", "time_median", "speedup",
         "efficiency", "overhead", "peak_memory_median"]]
t1 = t1.sort_values(["size", "impl", "chunk_size"])
t1.to_csv("../results/table1_speedup_p4_K5.csv", index=False)
print("=== Table 1: p=4, K=5 ===")
print(t1.to_string(index=False))

# ---- Table 2: Speedup at p=2, K=5 ----
t2 = df[(df["k"] == 5) & (df["p"] == 2)]
t2 = t2[["size", "impl", "chunk_size", "time_median", "speedup", "efficiency"]]
t2 = t2.sort_values(["size", "impl", "chunk_size"])
t2.to_csv("../results/table2_speedup_p2_K5.csv", index=False)
print("\n=== Table 2: p=2, K=5 ===")
print(t2.to_string(index=False))

# ---- Table 3: Chunk-size sweep at p=4, K=5 ----
t3 = df[(df["impl"] == "dynamic") & (df["k"] == 5) & (df["p"] == 4)]
t3 = t3[["size", "chunk_size", "time_median", "speedup", "efficiency", "overhead"]]
t3 = t3.sort_values(["size", "chunk_size"])
t3.to_csv("../results/table3_chunksize_p4_K5.csv", index=False)
print("\n=== Table 3: dynamic chunk-size sweep at p=4, K=5 ===")
print(t3.to_string(index=False))

# ---- Table 4: Effect of K at 250k, p=4 ----
t4 = df[(df["size"] == 250) & (df["p"] == 4)]
t4 = t4[["k", "impl", "chunk_size", "time_median", "speedup", "efficiency"]]
t4 = t4.sort_values(["k", "impl", "chunk_size"])
t4.to_csv("../results/table4_K_effect_250k_p4.csv", index=False)
print("\n=== Table 4: K effect at 250k, p=4 ===")
print(t4.to_string(index=False))

print("\nAll tables saved to ../results/table*.csv")