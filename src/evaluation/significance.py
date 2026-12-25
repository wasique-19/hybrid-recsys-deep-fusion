import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from src.config import PROCESSED, METRICS, K
from src.baselines.cf import BiasBaseline, ItemKNNCF, tune_k

PROPOSED = "fusion_attention"
# NOTE: Windows file names are case-insensitive, so deep-model files carry a "deep_" prefix
RANKING_FILES = {"Popularity": "per_user_Popularity.csv",
                 "Content-TFIDF": "per_user_Content.csv",
                 "ItemKNN_CF": "per_user_ItemKNN_CF.csv",
                 "mf": "per_user_deep_mf.csv",
                 "ncf": "per_user_deep_ncf.csv",
                 "content-deep": "per_user_deep_content.csv"}


def wilcoxon_row(a, b, label, metric):
    """Paired Wilcoxon signed-rank test. diff = proposed - other."""
    d = np.asarray(a) - np.asarray(b)
    try:
        p = wilcoxon(a, b).pvalue
    except ValueError:               # all differences are exactly zero
        p = np.nan
    return {"comparison": label, "metric": metric, "n_pairs": len(d),
            "mean_diff(proposed-other)": float(d.mean()), "p_value": p}


def main():
    rows = []
    col = f"NDCG@{K}"
    mine = pd.read_csv(METRICS / f"per_user_deep_{PROPOSED}.csv")
    for label, fname in RANKING_FILES.items():
        df = pd.read_csv(METRICS / fname)
        m = mine.merge(df, on="userId", suffixes=("_p", "_o"))
        rows.append(wilcoxon_row(m[col + "_p"], m[col + "_o"],
                                 f"{PROPOSED} vs {label}", col + " (per user)"))

    # rating error: squared error per test rating (lower is better, so diff<0 = proposed wins)
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    test = pd.read_csv(PROCESSED / "test.csv")
    bias = BiasBaseline().fit(train)
    cf = ItemKNNCF().fit(train, k=tune_k(train, val))
    mine_e = pd.read_csv(METRICS / f"rating_errors_deep_{PROPOSED}.csv")
    for name, fn in {"Bias": bias.predict, "ItemKNN_CF": cf.predict}.items():
        sq = (np.array([fn(u, i) for u, i in zip(test.userId, test.movieId)])
              - test.rating.values) ** 2
        rows.append(wilcoxon_row(mine_e.sq_err.values, sq,
                                 f"{PROPOSED} vs {name}", "squared error (per rating)"))
    for o in ["mf", "ncf", "content"]:
        e = pd.read_csv(METRICS / f"rating_errors_deep_{o}.csv")
        rows.append(wilcoxon_row(mine_e.sq_err.values, e.sq_err.values,
                                 f"{PROPOSED} vs {o}", "squared error (per rating)"))

    out = pd.DataFrame(rows)
    out.to_csv(METRICS / "significance_tests.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(5).to_string(index=False))


if __name__ == "__main__":
    main()