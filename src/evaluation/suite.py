import numpy as np
import pandas as pd
import torch
from torch import nn
from src.config import K, REL_THRESHOLD
from src.evaluation.metrics import rmse, mae, evaluate_ranking_per_user
from src.evaluation.neural_eval import predict_df, NeuralRanker
from src.baselines.popularity import PopularityRecommender
from src.baselines.cf import ItemKNNCF
from src.baselines.content import ContentRecommender
from src.baselines.hybrid import WeightedHybrid

RANK = [f"Precision@{K}", f"Recall@{K}", f"NDCG@{K}"]
ALPHA = 0.5      # fixed weight for the score-level hybrid in the stress tests
KNN_K = 40       # neighbourhood size chosen on validation data on Day 8-10


def fit_classical(train, movies):
    """Fit the non-neural models on `train`. Returns {name: (recommend_fn, predict_fn)}."""
    cb = ContentRecommender().fit(movies).fit_users(train, REL_THRESHOLD)
    cf = ItemKNNCF().fit(train, k=KNN_K)
    pop = PopularityRecommender().fit(train)
    hy = WeightedHybrid(cf, cb, cb.all_ids, ALPHA)
    return {"Popularity": (pop.recommend, None),
            "Content-TFIDF": (cb.recommend, cb.predict),
            "Item-kNN CF": (cf.recommend, cf.predict),
            f"Weighted Hybrid (alpha={ALPHA})": (hy.recommend, hy.predict)}


def rank_metrics(rec_fn, history, target):
    pu = evaluate_ranking_per_user(rec_fn, history, target, K, REL_THRESHOLD)
    out = {c: (pu[c].mean() if len(pu) else np.nan) for c in RANK}
    out["eval_users"] = len(pu)
    return out


def score(rec_fn, pred_fn, history, target):
    out = {"RMSE": np.nan, "MAE": np.nan}
    if pred_fn is not None:
        p = [pred_fn(u, i) for u, i in zip(target.userId, target.movieId)]
        out = {"RMSE": rmse(target.rating, p), "MAE": mae(target.rating, p)}
    return {**out, **rank_metrics(rec_fn, history, target)}


def score_neural(model, u2i, i2i, history, target, wrap=None):
    model.eval()
    p = predict_df(model, target, u2i, i2i)
    out = {"RMSE": rmse(target.rating, p), "MAE": mae(target.rating, p)}
    rec = NeuralRanker(model, u2i, i2i).recommend
    return {**out, **rank_metrics(wrap(rec) if wrap else rec, history, target)}


@torch.no_grad()
def apply_average_fallback(model, u2i, i2i, cold_users=(), cold_items=()):
    """Cold users/items never got trained embeddings. Give them the AVERAGE embedding
    (and bias) of the warm users/items - a standard, documented fallback."""
    cu = torch.tensor([u2i[u] for u in cold_users], dtype=torch.long)
    ci = torch.tensor([i2i[m] for m in cold_items], dtype=torch.long)
    wu = torch.tensor([ix for u, ix in u2i.items() if u not in set(cold_users)])
    wi = torch.tensor([ix for m, ix in i2i.items() if m not in set(cold_items)])
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Embedding):
            continue
        if name.endswith(("user_emb", "user_bias")) and len(cu):
            mod.weight[cu] = mod.weight[wu].mean(0, keepdim=True)
        if name.endswith(("item_emb", "item_bias")) and len(ci):
            mod.weight[ci] = mod.weight[wi].mean(0, keepdim=True)


def save_merge(path, new_df, keys):
    """Write new_df to CSV, replacing older rows with the same keys (lets you run in parts)."""
    if path.exists():
        old = pd.read_csv(path)
        new_df = pd.concat([old, new_df], ignore_index=True)
        new_df = new_df.drop_duplicates(subset=keys, keep="last")
    new_df.to_csv(path, index=False)
    return new_df