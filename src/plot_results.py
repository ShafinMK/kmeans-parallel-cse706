import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend; works without display
import matplotlib.pyplot as plt


def main():
    df = pd.read_csv("../results/dynamic_results.csv")
    print("Loaded", len(df), "rows")
    print(df.head())

    # ---------- Figure 1: Speedup vs workers, per dataset size ----------
    # For each dataset size, plot speedup vs p for each chunk_size
    sizes = sorted(df["size"].unique())
    fig, axes = plt.subplots(1, len(sizes), figsize=(16, 4), sharey=True)
    for ax, size in zip(axes, sizes):
        sub = df[df["size"] == size]
        for cs, g in sub.groupby("chunk_size"):
            g = g.sort_values("p")
            ax.plot(g["p"], g["speedup"], marker="o", label=f"chunk={cs}")
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_title(f"{size}k")
        ax.set_xlabel("workers (p)")
        ax.set_xticks([1, 2, 4])
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("speedup (T_seq / T_par)")
    axes[-1].legend(loc="best", fontsize=8)
    fig.suptitle("Dynamic K-Means: speedup vs workers (per chunk size)")
    fig.tight_layout()
    fig.savefig("../figures/dynamic_speedup_vs_workers.png", dpi=150)
    print("Saved figures/dynamic_speedup_vs_workers.png")
    plt.close(fig)

    # ---------- Figure 2: Time vs chunk_size at p=4, per dataset size ----------
    fig, ax = plt.subplots(figsize=(8, 5))
    sub = df[df["p"] == 4]
    for size, g in sub.groupby("size"):
        g = g.sort_values("chunk_size")
        ax.plot(g["chunk_size"], g["t_par"], marker="o", label=f"{size}k")
    ax.set_xscale("log")
    ax.set_xlabel("chunk_size")
    ax.set_ylabel("execution time (s)")
    ax.set_title("Dynamic K-Means: time vs chunk_size (p=4)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("../figures/dynamic_time_vs_chunksize.png", dpi=150)
    print("Saved figures/dynamic_time_vs_chunksize.png")
    plt.close(fig)

    # ---------- Figure 3: Parallel efficiency vs workers ----------
    fig, ax = plt.subplots(figsize=(8, 5))
    for size, g in df.groupby("size"):
        agg = g.groupby("p")["efficiency"].mean().reset_index()
        ax.plot(agg["p"], agg["efficiency"], marker="o", label=f"{size}k")
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("workers (p)")
    ax.set_ylabel("parallel efficiency")
    ax.set_xticks([1, 2, 4])
    ax.set_title("Dynamic K-Means: efficiency vs workers")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("../figures/dynamic_efficiency.png", dpi=150)
    print("Saved figures/dynamic_efficiency.png")
    plt.close(fig)


if __name__ == "__main__":
    main()