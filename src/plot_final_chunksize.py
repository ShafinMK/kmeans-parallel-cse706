import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("../results/aggregated_results.csv")

P_FOCUS = 4
sizes = sorted(df["size"].unique())

for K_FOCUS in [5, 10]:
    fig, ax = plt.subplots(figsize=(8, 5))
    for size in sizes:
        sub = df[(df["impl"] == "dynamic")
                 & (df["k"] == K_FOCUS)
                 & (df["p"] == P_FOCUS)
                 & (df["size"] == size)].sort_values("chunk_size")
        ax.plot(sub["chunk_size"], sub["time_median"], marker="o", label=f"{size}k")
    ax.set_xscale("log")
    ax.set_xlabel("chunk_size")
    ax.set_ylabel(f"median execution time (s), p={P_FOCUS}")
    ax.set_title(f"Dynamic K-Means: time vs chunk_size (p={P_FOCUS}, K={K_FOCUS})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"../figures/final_chunksize_K{K_FOCUS}.png", dpi=150)
    plt.close(fig)
    print(f"Saved figures/final_chunksize_K{K_FOCUS}.png")