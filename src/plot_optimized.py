import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    basic = pd.read_csv("../results/dynamic_results.csv")
    opt = pd.read_csv("../results/optimized_results.csv")

    # Only compare dynamic-mode rows at matching (size, p, chunk_size)
    opt_dyn = opt[opt["mode"] == "dynamic"]
    merged = basic.merge(
        opt_dyn,
        on=["size", "p", "chunk_size"],
        suffixes=("_basic", "_opt")
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    for (size, cs), g in merged.groupby(["size", "chunk_size"]):
        g = g.sort_values("p")
        # plot relative difference
        rel_diff = (g["t_par_basic"] - g["t_par_opt"]) / g["t_par_basic"] * 100
        ax.plot(g["p"], rel_diff, marker="o", label=f"{size}k, cs={cs}")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("workers (p)")
    ax.set_ylabel("time saved by optimized reduction (%)")
    ax.set_title("Optimized vs basic reduction (dynamic mode)")
    ax.set_xticks([1, 2, 4])
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("../figures/optimized_vs_basic.png", dpi=150)
    print("Saved figures/optimized_vs_basic.png")


if __name__ == "__main__":
    main()