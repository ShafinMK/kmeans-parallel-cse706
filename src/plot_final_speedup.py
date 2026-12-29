import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("../results/aggregated_results.csv")

sizes = sorted(df["size"].unique())
ks = sorted(df["k"].unique())

# ---------- Figure A: speedup vs workers, one panel per size, K=5 ----------
K_FOCUS = 5
fig, axes = plt.subplots(1, len(sizes), figsize=(18, 4), sharey=True)

for ax, size in zip(axes, sizes):
    sub = df[(df["size"] == size) & (df["k"] == K_FOCUS)]

    # static
    s = sub[sub["impl"] == "static"].sort_values("p")
    ax.plot(s["p"], s["speedup"], marker="o", label="static")

    # optimized_static
    os_ = sub[sub["impl"] == "optimized_static"].sort_values("p")
    ax.plot(os_["p"], os_["speedup"], marker="s", label="optimized_static")

    # dynamic at chunk_size=5000 (middle chunk)
    d = sub[(sub["impl"] == "dynamic") & (sub["chunk_size"] == 5000)].sort_values("p")
    ax.plot(d["p"], d["speedup"], marker="^", label="dynamic cs=5000")

    # dynamic at chunk_size=1000 and 10000 for context
    for cs in [1000, 10000]:
        dc = sub[(sub["impl"] == "dynamic") & (sub["chunk_size"] == cs)].sort_values("p")
        ax.plot(dc["p"], dc["speedup"], marker=".", linestyle="--",
                alpha=0.6, label=f"dynamic cs={cs}")

    ax.axhline(1.0, color="gray", linestyle=":", linewidth=0.8)
    ax.set_title(f"{size}k")
    ax.set_xlabel("workers (p)")
    ax.set_xticks([1, 2, 4])
    ax.grid(True, alpha=0.3)

axes[0].set_ylabel(f"speedup (K={K_FOCUS})")
axes[-1].legend(fontsize=7, loc="best")
fig.suptitle(f"Final speedup vs workers (K={K_FOCUS})")
fig.tight_layout()
fig.savefig("../figures/final_speedup_K5.png", dpi=150)
plt.close(fig)
print("Saved figures/final_speedup_K5.png")

# ---------- Figure B: same, but K=10 ----------
K_FOCUS = 10
fig, axes = plt.subplots(1, len(sizes), figsize=(18, 4), sharey=True)
for ax, size in zip(axes, sizes):
    sub = df[(df["size"] == size) & (df["k"] == K_FOCUS)]
    for impl, marker in [("static", "o"), ("optimized_static", "s")]:
        g = sub[sub["impl"] == impl].sort_values("p")
        ax.plot(g["p"], g["speedup"], marker=marker, label=impl)
    for cs in [1000, 5000, 10000]:
        g = sub[(sub["impl"] == "dynamic") & (sub["chunk_size"] == cs)].sort_values("p")
        ax.plot(g["p"], g["speedup"], marker="^", linestyle="--",
                alpha=0.7, label=f"dynamic cs={cs}")
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=0.8)
    ax.set_title(f"{size}k")
    ax.set_xlabel("workers (p)")
    ax.set_xticks([1, 2, 4])
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel(f"speedup (K={K_FOCUS})")
axes[-1].legend(fontsize=7, loc="best")
fig.suptitle(f"Final speedup vs workers (K={K_FOCUS})")
fig.tight_layout()
fig.savefig("../figures/final_speedup_K10.png", dpi=150)
plt.close(fig)
print("Saved figures/final_speedup_K10.png")