import numpy as np
import pandas as pd

def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))

def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))

def precision_at_k(recs, rel, k):
    return len(set(recs[:k]) & rel) / k

def recall_at_k(recs, rel, k):
    return len(set(recs[:k]) & rel) / len(rel) if rel else 0.0

def ndcg_at_k(recs, rel, k):
    dcg = sum(1 / np.log2(i + 2) for i, m in enumerate(recs[:k]) if m in rel)
    idcg = sum(1 / np.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / idcg if idcg > 0 else 0.0

def evaluate_ranking(recommend_fn, history, target, k=10, threshold=4.0):
    """recommend_fn(user_id, seen_set, k) -> list of movieIds.
    history = ratings the user is allowed to have seen; target = held-out set."""
    seen = history.groupby("userId").movieId.apply(set).to_dict()
    rel = (target[target.rating >= threshold]
           .groupby("userId").movieId.apply(set).to_dict())
    P, R, N = [], [], []
    for u, r in rel.items():
        recs = recommend_fn(u, seen.get(u, set()), k)
        P.append(precision_at_k(recs, r, k))
        R.append(recall_at_k(recs, r, k))
        N.append(ndcg_at_k(recs, r, k))
    return {"users": len(rel), f"Precision@{k}": np.mean(P),
            f"Recall@{k}": np.mean(R), f"NDCG@{k}": np.mean(N)}

def evaluate_ranking_per_user(recommend_fn, history, target, k=10, threshold=4.0):
    """Same protocol as evaluate_ranking but returns one row per user
    (needed later for significance tests)."""
    seen = history.groupby("userId").movieId.apply(set).to_dict()
    rel = (target[target.rating >= threshold]
           .groupby("userId").movieId.apply(set).to_dict())
    rows = []
    for u, r in rel.items():
        recs = recommend_fn(u, seen.get(u, set()), k)
        rows.append({"userId": u,
                     f"Precision@{k}": precision_at_k(recs, r, k),
                     f"Recall@{k}": recall_at_k(recs, r, k),
                     f"NDCG@{k}": ndcg_at_k(recs, r, k)})
    return pd.DataFrame(rows)


def evaluate_rating(predict_fn, target):
    """predict_fn(user_id, movie_id) -> predicted rating."""
    preds = [predict_fn(u, i) for u, i in zip(target.userId, target.movieId)]
    return {"RMSE": rmse(target.rating, preds), "MAE": mae(target.rating, preds)}