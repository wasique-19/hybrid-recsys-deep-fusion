import time
import pandas as pd
from src.config import PROCESSED, METRICS, K, REL_THRESHOLD
from src.evaluation.metrics import evaluate_ranking_per_user, evaluate_rating
from src.baselines.popularity import PopularityRecommender
from src.baselines.cf import BiasBaseline, ItemKNNCF, tune_k
from src.baselines.content import ContentRecommender
from src.baselines.hybrid import WeightedHybrid, tune_alpha

RANK_COLS = [f"Precision@{K}", f"Recall@{K}", f"NDCG@{K}"]


def rank_row(name, fn, history, target):
    t = time.perf_counter()
    df = evaluate_ranking_per_user(fn, history, target, K, REL_THRESHOLD)
    ms = (time.perf_counter() - t) / len(df) * 1000
    df.to_csv(METRICS / f"per_user_{name}.csv", index=False)  # for Wilcoxon later
    row = {c: df[c].mean() for c in RANK_COLS}
    row.update({"users": len(df), "recommend_ms_per_user": ms})
    return row


def main():
    METRICS.mkdir(parents=True, exist_ok=True)
    movies = pd.read_csv(PROCESSED / "movies_clean.csv")
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    test = pd.read_csv(PROCESSED / "test.csv")
    history = pd.concat([train, val])          # what a user is allowed to have seen
    rows = []

    t = time.perf_counter()
    pop = PopularityRecommender().fit(train)
    fit_s = time.perf_counter() - t
    r = rank_row("Popularity", pop.recommend, history, test)
    rows.append({"model": "Popularity", **r, "fit_seconds": fit_s})

    t = time.perf_counter()
    bias = BiasBaseline().fit(train)
    fit_s = time.perf_counter() - t
    rows.append({"model": "Bias (mu+bu+bi)", **evaluate_rating(bias.predict, test),
                 "fit_seconds": fit_s})

    t = time.perf_counter()
    cb = ContentRecommender().fit(movies).fit_users(train, REL_THRESHOLD)
    fit_s = time.perf_counter() - t
    cb_s = fit_s
    r = rank_row("Content", cb.recommend, history, test)
    rows.append({"model": "Content-TFIDF", **r, **evaluate_rating(cb.predict, test),
                 "fit_seconds": fit_s})

    k = tune_k(train, val)
    t = time.perf_counter()
    cf = ItemKNNCF().fit(train, k=k)
    fit_s = time.perf_counter() - t
    cf_s = fit_s
    r = rank_row("ItemKNN_CF", cf.recommend, history, test)
    rows.append({"model": f"Item-kNN CF (k={k})", **r,
                 **evaluate_rating(cf.predict, test), "fit_seconds": fit_s})

    grid, a_rank, a_rate = tune_alpha(cf, cb, cb.all_ids, train, val)
    grid.to_csv(METRICS / "week2_hybrid_alpha_grid_val.csv", index=False)
    h_rank = WeightedHybrid(cf, cb, cb.all_ids, a_rank)
    h_rate = WeightedHybrid(cf, cb, cb.all_ids, a_rate)
    r = rank_row("WeightedHybrid", h_rank.recommend, history, test)
    rows.append({"model": f"Weighted Hybrid (a_rank={a_rank}, a_rate={a_rate})", **r,
                 **evaluate_rating(h_rate.predict, test),
                 "fit_seconds": cb_s + cf_s})

    out = pd.DataFrame(rows)
    out.to_csv(METRICS / "evaluation_metrics.csv", index=False)
    cols = ["model", "RMSE", "MAE"] + RANK_COLS
    out[cols].round(4).to_csv(METRICS / "comparison_table.csv", index=False)
    print(out[cols].round(4).to_string(index=False))
    print("Saved: evaluation_metrics.csv, comparison_table.csv, per_user_*.csv")


if __name__ == "__main__":
    main()