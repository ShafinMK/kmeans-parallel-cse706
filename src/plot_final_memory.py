import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("../results/aggregated_results.csv")

K_FOCUS = 5
P_FOCUS = 4
sizes = sorted(df["size"].unique())

fig, axes = plt.subplots(1, len(sizes), figsize=(18, 4), sharey=True)

for ax, size in zip(axes, sizes):
    sub = df[(df["size"] == size) & (df["k"] == K_FOCUS) & (df["p"] == P_FOCUS)]

    for impl, marker in [("static", "o"), ("optimized_static", "s")]:
        g = sub[sub["impl"] == impl]
        if not g.empty:
            ax.bar(impl, g["peak_memory_median"].values[0], alpha=0.7)

    dyn = sub[sub["impl"] == "dynamic"]
    for cs in sorted(dyn["chunk_size"].unique()):
        g = dyn[dyn["chunk_size"] == cs]
        if not g.empty:
            ax.bar(f"dyn_{cs}", g["peak_memory_median"].values[0], alpha=0.7)

    ax.set_title(f"{size}k")
    ax.set_ylabel("peak memory median (MB)")
    ax.tick_params(axis="x", rotation=45)

fig.suptitle(f"Peak memory by implementation (K={K_FOCUS}, p={P_FOCUS})")
fig.tight_layout()
fig.savefig("../figures/final_memory.png", dpi=150)
plt.close(fig)
print("Saved figures/final_memory.png")