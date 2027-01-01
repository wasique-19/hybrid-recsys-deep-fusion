import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.config import METRICS, FIGURES, K

FIGURES.mkdir(parents=True, exist_ok=True)
N = f"NDCG@{K}"


def save(name):
    plt.tight_layout()
    plt.savefig(FIGURES / name, dpi=150)
    plt.close()
    print("saved", name)


def main():
    v2 = METRICS / "v2_results.csv"
    if v2.exists():
        r = pd.read_csv(v2)[["model", N, f"{N}_std"]]
        old = pd.read_csv(METRICS / "comparison_table_numeric.csv")
        keep = old[old.model.str.contains("Item-kNN|BPR-trained MF|Proposed, BPR", regex=True)]
        keep = keep[["model", N, f"{N}_std"]].assign(model=lambda d: "Week 1-5: " + d.model)
        d = pd.concat([keep, r], ignore_index=True)
        plt.figure(figsize=(10, 0.45 * len(d) + 1.5))
        plt.barh(d.model, d[N], xerr=d[f"{N}_std"].fillna(0), color="#5b8cff", capsize=3)
        plt.gca().invert_yaxis()
        plt.xlabel(f"{N} (test set)")
        plt.title("Top-10 ranking: earlier models vs Week 6 models")
        save("v2_ndcg.png")

    p = METRICS / "v2_cold_item.csv"
    if p.exists():
        c = pd.read_csv(p).groupby("model")[N].agg(["mean", "std"]).reset_index()
        plt.figure(figsize=(10, 0.5 * len(c) + 1.8))
        plt.barh(c.model, c["mean"], xerr=c["std"].fillna(0), color="#5b8cff", capsize=3)
        plt.gca().invert_yaxis()
        plt.axvline(0.1231, color="gray", ls="--", label="no-information reference (Week 3)")
        plt.axvline(0.1498, color="orange", ls="--", label="Content TF-IDF (Week 3)")
        plt.legend(fontsize=7)
        plt.xlabel(f"{N} among new items")
        plt.title("Cold-start (new items), BPR-trained models")
        save("v2_cold_item.png")

    p = METRICS / "v2_foldin_results.csv"
    if p.exists():
        f = pd.read_csv(p)
        plt.figure(figsize=(8, 4.5))
        for m, g in f.groupby("method"):
            g = g.sort_values("n_given")
            plt.plot(g.n_given, g[N], marker="o", label=m)
        plt.xlabel("ratings given by the new user")
        plt.ylabel(N)
        plt.title("New-user onboarding: ranking quality after a few ratings")
        plt.legend(fontsize=6)
        save("v2_foldin.png")

    p = METRICS / "v2_attention_by_group.csv"
    if p.exists():
        a = pd.read_csv(p).pivot(index="group", columns="content", values="alpha_content")
        a = a.reindex(["0", "1-5", "6-20", "21-50", "51+"]).dropna(how="all")
        a.plot(kind="bar", figsize=(7, 4), rot=0)
        plt.ylabel("mean attention weight on content")
        plt.xlabel("number of training ratings of the movie")
        plt.title("Does attention lean on content for rarely rated movies?")
        save("v2_attention.png")


if __name__ == "__main__":
    main()