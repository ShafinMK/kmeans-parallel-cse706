import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("../results/aggregated_results.csv")

K_FOCUS = 5
P_FOCUS = 4
sizes = sorted(df["size"].unique())

static_med = df[(df["impl"] == "static") & (df["k"] == K_FOCUS) & (df["p"] == P_FOCUS)]
opt_med = df[(df["impl"] == "optimized_static") & (df["k"] == K_FOCUS) & (df["p"] == P_FOCUS)]
dyn_med = df[(df["impl"] == "dynamic") & (df["k"] == K_FOCUS) & (df["p"] == P_FOCUS)]

# For dynamic, average across chunk sizes per size (or plot each)
fig, ax = plt.subplots(figsize=(9, 5))
x = range(len(sizes))
width = 0.2

static_times = [static_med[static_med["size"] == s]["time_median"].values[0] for s in sizes]
opt_times = [opt_med[opt_med["size"] == s]["time_median"].values[0] for s in sizes]
dyn_times_1000 = [dyn_med[(dyn_med["size"] == s) & (dyn_med["chunk_size"] == 1000)]["time_median"].values[0] for s in sizes]
dyn_times_10000 = [dyn_med[(dyn_med["size"] == s) & (dyn_med["chunk_size"] == 10000)]["time_median"].values[0] for s in sizes]

ax.bar([i - 1.5 * width for i in x], static_times, width, label="static")
ax.bar([i - 0.5 * width for i in x], opt_times, width, label="optimized_static")
ax.bar([i + 0.5 * width for i in x], dyn_times_1000, width, label="dynamic cs=1000")
ax.bar([i + 1.5 * width for i in x], dyn_times_10000, width, label="dynamic cs=10000")

ax.set_xticks(list(x))
ax.set_xticklabels([f"{s}k" for s in sizes])
ax.set_ylabel(f"median execution time (s), K={K_FOCUS}, p={P_FOCUS}")
ax.set_title(f"Static vs dynamic execution time (K={K_FOCUS}, p={P_FOCUS})")
ax.legend()
ax.grid(True, alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig("../figures/final_static_vs_dynamic.png", dpi=150)
plt.close(fig)
print("Saved figures/final_static_vs_dynamic.png")