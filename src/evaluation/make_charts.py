import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from src.config import METRICS, FIGURES, K

FIGURES.mkdir(parents=True, exist_ok=True)
NDCG = f"NDCG@{K}"


def save(name):
    plt.tight_layout()
    plt.savefig(FIGURES / name, dpi=150)
    plt.close()
    print("saved", name)


def bar(df, label_col, val, err, title, fname, ylabel):
    d = df.dropna(subset=[val])
    if d.empty:
        return
    plt.figure(figsize=(9, 4.5))
    yerr = d[err] if err in d else None
    plt.barh(d[label_col], d[val], xerr=yerr, color="#5b8cff", capsize=3)
    plt.gca().invert_yaxis()
    plt.xlabel(ylabel)
    plt.title(title)
    save(fname)


def main():
    num = pd.read_csv(METRICS / "comparison_table_numeric.csv")
    bar(num, "model", "RMSE", "RMSE_std", "Rating prediction error (lower is better)",
        "rmse_comparison.png", "RMSE (test set)")
    bar(num, "model", NDCG, f"{NDCG}_std", f"Top-{K} ranking quality (higher is better)",
        "ndcg_comparison.png", f"{NDCG} (test set)")

    p = METRICS / "sparsity_experiments.csv"
    if p.exists():
        sp = pd.read_csv(p)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, metric in zip(axes, ["RMSE", NDCG]):
            for model, g in sp.groupby("model"):
                g = g.groupby("train_fraction")[metric].mean().sort_index()
                if g.notna().any():
                    ax.plot(g.index * 100, g.values, marker="o", label=model)
            ax.set_xlabel("% of training ratings kept")
            ax.set_ylabel(metric)
            ax.set_title(f"{metric} vs data sparsity")
            ax.invert_xaxis()
        axes[1].legend(fontsize=7)
        save("sparsity_curves.png")

    p = METRICS / "cold_start_results.csv"
    if p.exists():
        cs = pd.read_csv(p)
        cs = cs[cs.seed != -1].groupby(["scenario", "model"])[[NDCG, "RMSE"]].agg(["mean", "std"])
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, scen in zip(axes, ["new_user", "new_item"]):
            if scen not in cs.index.get_level_values(0):
                continue
            d = cs.loc[scen]
            ax.barh(d.index, d[(NDCG, "mean")], xerr=d[(NDCG, "std")].fillna(0),
                    color="#5b8cff", capsize=3)
            ax.set_title(f"Cold start: {scen.replace('_', ' ')}")
            ax.set_xlabel(NDCG)
        save("cold_start.png")

    p = METRICS / "ablation_results.csv"
    if p.exists():
        ab = pd.read_csv(p)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, (m, s) in zip(axes, [("RMSE", "RMSE_std"), (NDCG, f"{NDCG}_std")]):
            ax.bar(ab.model.str.replace("fusion_", ""), ab[m], yerr=ab[s].fillna(0),
                   color="#5b8cff", capsize=3)
            ax.set_title(f"Fusion ablation: {m}")
            lo = (ab[m] - ab[s].fillna(0)).min()
            ax.set_ylim(max(0, lo * 0.97), (ab[m] + ab[s].fillna(0)).max() * 1.02)
        save("ablation.png")

    p = METRICS / "attention_by_group.csv"
    if p.exists():
        at = pd.read_csv(p)
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        for ax, (g, d) in zip(axes, at.groupby("grouped_by")):
            ax.bar(d.group.astype(str), d.alpha_cf, label="CF weight", color="#5b8cff")
            ax.bar(d.group.astype(str), d.alpha_content, bottom=d.alpha_cf,
                   label="Content weight", color="#ffb35b")
            ax.set_title(g.replace("_", " "))
        axes[0].legend()
        save("attention_weights.png")

    architecture()


def architecture():
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.axis("off")
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5)

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                    fc=color, ec="#333"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#333"))

    box(0.2, 3.4, 1.8, 0.9, "User ID\n+ Movie ID", "#e8eefc")
    box(2.5, 3.4, 2.0, 0.9, "User / item\nembeddings (32-d)", "#cfdcff")
    box(5.0, 3.4, 1.8, 0.9, "NCF MLP\n-> CF vector", "#cfdcff")
    box(0.2, 1.0, 1.8, 0.9, "Movie title\n+ genres", "#e8eefc")
    box(2.5, 1.0, 2.0, 0.9, "MiniLM encoder\n(frozen, 384-d)", "#ffe3bf")
    box(5.0, 1.0, 1.8, 0.9, "Projection\n-> content vector", "#ffe3bf")
    box(7.3, 2.2, 1.7, 0.9, "Attention\nfusion\n(alpha_cf, alpha_ct)", "#d6f2d6")
    box(9.3, 2.2, 1.5, 0.9, "FC layers\n-> rating /\nranking score", "#f2d6d6")
    for a, b in [(2.0, 2.5), (4.5, 5.0)]:
        arrow(a, 3.85, b, 3.85)
        arrow(a, 1.45, b, 1.45)
    arrow(6.8, 3.85, 7.3, 2.9)
    arrow(6.8, 1.45, 7.3, 2.4)
    arrow(9.0, 2.65, 9.3, 2.65)
    ax.text(5.5, 4.7, "Hybrid collaborative-content model with attention-based embedding fusion",
            ha="center", fontsize=11, weight="bold")
    save("architecture.png")


if __name__ == "__main__":
    main()