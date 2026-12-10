"""Train the stock clustering model and save models/clustering_model.pkl.

Usage (from ml-service/):  python scripts/train_clustering.py [--k 3] [--no-plots]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stock_clustering.config import FIGURES_DIR, MODEL_PATH  # noqa: E402
from stock_clustering.training import train  # noqa: E402


def save_plots(result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    scan, df = result["scan"], result["df"].copy()
    mapping = result["artifact"]["cluster_mapping"]
    df["risk_category"] = [mapping[int(l)] for l in result["labels"]]
    palette = {"Kritis": "#d62728", "Waspada": "#ff7f0e", "Aman": "#2ca02c"}
    ks = [r["k"] for r in scan]

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ks, [r["inertia"] for r in scan], "o-"); ax[0].set(title="Elbow Method", xlabel="k", ylabel="Inertia")
    ax[1].plot(ks, [r["silhouette"] for r in scan], "o-", color="tab:green"); ax[1].set(title="Silhouette Score", xlabel="k", ylabel="Silhouette")
    for a in ax: a.axvline(result["metadata"]["n_clusters"], ls="--", c="grey")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "k_selection.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=df, x="rasio_stok_minimum", y="selisih_stok", hue="risk_category", palette=palette, ax=ax, s=55)
    c = result["centroids"]
    ax.scatter(c["rasio_stok_minimum"], c["selisih_stok"], marker="X", s=220, c="black", label="Centroid")
    ax.axvline(1, ls=":", c="grey"); ax.set_title("Cluster produk (garis: stok = batas minimum)"); ax.legend()
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "clusters_scatter.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    order = ["Kritis", "Waspada", "Aman"]
    for a, col in zip(ax, ["rasio_stok_minimum", "jumlah_stok", "batas_minimum"]):
        sns.boxplot(data=df, x="risk_category", y=col, order=order, hue="risk_category", palette=palette, ax=a, legend=False)
        a.set_title(col)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "cluster_distributions.png", dpi=120); plt.close(fig)
    print(f"Plots saved to {FIGURES_DIR}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=None, help="Override number of clusters")
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args()
    res = train(n_clusters=args.k)
    if not args.no_plots:
        save_plots(res)
    print(f"Model saved to {MODEL_PATH}")
