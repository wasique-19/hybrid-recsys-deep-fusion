import numpy as np
import pandas as pd
from src.config import PROCESSED, K, REL_THRESHOLD
from src.evaluation.metrics import evaluate_ranking, evaluate_rating


class BiasBaseline:
    """rating = global mean + item bias + user bias (rating-prediction reference)."""
    def fit(self, train, reg=10):
        self.mu = float(train.rating.mean())
        d = train.assign(res=train.rating - self.mu)
        g = d.groupby("movieId").res
        self.bi = (g.sum() / (g.count() + reg)).to_dict()
        d["res2"] = d.res - d.movieId.map(self.bi)
        g = d.groupby("userId").res2
        self.bu = (g.sum() / (g.count() + reg)).to_dict()
        return self

    def predict(self, u, i):
        return float(np.clip(self.mu + self.bu.get(u, 0.0) + self.bi.get(i, 0.0), 1, 5))


class ItemKNNCF:
    """Item-based collaborative filtering on the user-item matrix."""
    def fit(self, train, k=30, shrink=25, threshold=4.0):
        self.k, self.threshold = k, threshold
        self.users = np.sort(train.userId.unique())
        self.items = np.sort(train.movieId.unique())
        self.uidx = {u: n for n, u in enumerate(self.users)}
        self.iidx = {m: n for n, m in enumerate(self.items)}
        R = np.zeros((len(self.users), len(self.items)), dtype=np.float32)
        R[train.userId.map(self.uidx).values,
          train.movieId.map(self.iidx).values] = train.rating.values
        mask = R > 0
        self.R, self.mask = R, mask
        self.global_mean = float(train.rating.mean())
        self.user_mean = R.sum(1) / np.maximum(mask.sum(1), 1)
        Rc = (R - self.user_mean[:, None]) * mask          # mean-centred
        norms = np.linalg.norm(Rc, axis=0)
        norms[norms == 0] = 1.0
        S = (Rc.T @ Rc) / np.outer(norms, norms)           # cosine similarity
        m = mask.astype(np.float32)
        C = m.T @ m                                        # co-rating counts
        S = S * (C / (C + shrink))                         # shrink weak evidence
        np.fill_diagonal(S, 0.0)
        self.S = S
        return self

    def predict(self, u, i):
        ui, ii = self.uidx.get(u), self.iidx.get(i)
        if ui is None:
            return self.global_mean
        mu = float(self.user_mean[ui])
        if ii is None:
            return mu
        rated = np.where(self.mask[ui])[0]
        sims = self.S[ii, rated]
        top = np.argsort(-np.abs(sims))[:self.k]
        s = sims[top]
        denom = np.abs(s).sum()
        if denom == 0:
            return mu
        pred = mu + (s * (self.R[ui, rated[top]] - mu)).sum() / denom
        return float(np.clip(pred, 1, 5))

    def score_items(self, user_id, item_ids):
        out = np.full(len(item_ids), np.nan)
        ui = self.uidx.get(user_id)
        if ui is None:
            return out
        liked = (self.R[ui] >= self.threshold).astype(np.float32)
        sc = liked @ self.S
        pos = np.array([self.iidx.get(m, -1) for m in item_ids])
        ok = pos >= 0
        out[ok] = sc[pos[ok]]
        return out

    def recommend(self, user_id, seen, k=10):
        s = self.score_items(user_id, self.items)
        if np.isnan(s).all():
            return []
        s = np.nan_to_num(s, nan=-np.inf)
        s[np.isin(self.items, list(seen))] = -np.inf
        return self.items[np.argsort(-s)[:k]].tolist()


def tune_k(train, val, ks=(10, 20, 40, 80)):
    """Pick the neighbourhood size using VALIDATION RMSE only."""
    best_k, best = None, 1e9
    for k in ks:
        r = evaluate_rating(ItemKNNCF().fit(train, k=k).predict, val)["RMSE"]
        print(f"  k={k:<3} val RMSE={r:.4f}")
        if r < best:
            best_k, best = k, r
    return best_k


def main():
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")

    bias = BiasBaseline().fit(train)
    print("Bias baseline  (val):", evaluate_rating(bias.predict, val))

    print("Tuning k on validation set...")
    k = tune_k(train, val)
    cf = ItemKNNCF().fit(train, k=k)
    print("Item-kNN CF    (val):", evaluate_rating(cf.predict, val))
    print("Item-kNN CF ranking (val):",
          evaluate_ranking(cf.recommend, train, val, K, REL_THRESHOLD))


if __name__ == "__main__":
    main()