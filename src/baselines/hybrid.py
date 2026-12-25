import numpy as np
import pandas as pd
from src.config import PROCESSED, METRICS, K, REL_THRESHOLD
from src.evaluation.metrics import evaluate_ranking, evaluate_rating
from src.baselines.cf import ItemKNNCF, tune_k
from src.baselines.content import ContentRecommender


def minmax(x):
    """Scale scores to 0..1; NaN (unknown item) becomes 0."""
    ok = ~np.isnan(x)
    if ok.sum() == 0:
        return np.zeros_like(x, dtype=float)
    lo, hi = x[ok].min(), x[ok].max()
    return np.where(ok, (x - lo) / (hi - lo + 1e-9), 0.0)


class WeightedHybrid:
    """Conventional SCORE-LEVEL hybrid: alpha*CF + (1-alpha)*Content."""
    def __init__(self, cf, cb, all_items, alpha=0.5):
        self.cf, self.cb, self.all_items, self.alpha = cf, cb, all_items, alpha

    def recommend(self, user_id, seen, k=10):
        a = minmax(self.cf.score_items(user_id, self.all_items))
        b = minmax(self.cb.score_items(user_id, self.all_items))
        s = self.alpha * a + (1 - self.alpha) * b
        s[np.isin(self.all_items, list(seen))] = -np.inf
        return self.all_items[np.argsort(-s)[:k]].tolist()

    def predict(self, user_id, item_id):
        return (self.alpha * self.cf.predict(user_id, item_id)
                + (1 - self.alpha) * self.cb.predict(user_id, item_id))


def tune_alpha(cf, cb, all_items, train, val, alphas=(0, 0.25, 0.5, 0.75, 1.0)):
    """Choose alpha on VALIDATION data (one alpha for ranking, one for rating)."""
    rows = []
    for a in alphas:
        h = WeightedHybrid(cf, cb, all_items, a)
        rk = evaluate_ranking(h.recommend, train, val, K, REL_THRESHOLD)
        rt = evaluate_rating(h.predict, val)
        rows.append({"alpha": a, **rt, f"Precision@{K}": rk[f"Precision@{K}"],
                     f"Recall@{K}": rk[f"Recall@{K}"], f"NDCG@{K}": rk[f"NDCG@{K}"]})
    grid = pd.DataFrame(rows)
    a_rank = float(grid.loc[grid[f"NDCG@{K}"].idxmax(), "alpha"])
    a_rate = float(grid.loc[grid["RMSE"].idxmin(), "alpha"])
    return grid, a_rank, a_rate


def main():
    movies = pd.read_csv(PROCESSED / "movies_clean.csv")
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    cb = ContentRecommender().fit(movies).fit_users(train, REL_THRESHOLD)
    cf = ItemKNNCF().fit(train, k=tune_k(train, val))
    grid, a_rank, a_rate = tune_alpha(cf, cb, cb.all_ids, train, val)
    print(grid.round(4).to_string(index=False))
    print(f"best alpha for ranking = {a_rank}, for rating = {a_rate}")
    METRICS.mkdir(parents=True, exist_ok=True)
    grid.to_csv(METRICS / "week2_hybrid_alpha_grid_val.csv", index=False)


if __name__ == "__main__":
    main()