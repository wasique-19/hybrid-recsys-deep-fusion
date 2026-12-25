import argparse
import numpy as np
import pandas as pd
from src.config import PROCESSED, METRICS, SEED
from src.evaluation.metrics import rmse, mae
from src.evaluation.suite import (fit_classical, score, score_neural,
                                  apply_average_fallback, save_merge)
from src.training.data import get_loaders, load_splits, build_index, load_content_matrix
from src.training.registry import train_model

KEYS = ["scenario", "model", "seed"]


def only_cold(rec_fn, warm_items, cold_items):
    """Rank ONLY cold items: pretend every warm item is already 'seen'."""
    return lambda u, seen, k: [r for r in rec_fn(u, warm_items, k) if r in cold_items]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=["new_user", "new_item"])
    ap.add_argument("--models", nargs="+",
                    default=["mf", "ncf", "content", "fusion_attention"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--frac", type=float, default=0.10)
    args = ap.parse_args()

    movies = pd.read_csv(PROCESSED / "movies_clean.csv")
    parts = {s: pd.read_csv(PROCESSED / f"{s}.csv") for s in ["train", "val", "test"]}
    everything = pd.concat(parts.values(), ignore_index=True)
    u2i, i2i = build_index()
    content = load_content_matrix()

    # fixed random choice of cold users / cold items (items need >= 10 ratings to be testable)
    rng = np.random.default_rng(SEED)
    users = np.array(sorted(everything.userId.unique()))
    cold_users = set(rng.choice(users, int(args.frac * len(users)), replace=False).tolist())
    cnt = everything.groupby("movieId").size()
    eligible = cnt[cnt >= 10].index.values
    cold_items = set(rng.choice(eligible, int(args.frac * len(eligible)),
                                replace=False).tolist())
    warm_items = set(movies.movieId) - cold_items
    print(f"cold users: {len(cold_users)} | cold items: {len(cold_items)}")

    rows = []
    for scen in args.scenarios:
        if scen == "new_user":
            kw = dict(drop_users=cold_users)
            tr = parts["train"][~parts["train"].userId.isin(cold_users)]
            target = everything[everything.userId.isin(cold_users)]
            history = pd.DataFrame({"userId": [], "movieId": [], "rating": []})
            wrap, fb = None, dict(cold_users=cold_users)
        else:
            kw = dict(drop_items=cold_items)
            tr = parts["train"][~parts["train"].movieId.isin(cold_items)]
            target = everything[everything.movieId.isin(cold_items)]
            history = tr
            wrap = lambda fn: only_cold(fn, warm_items, cold_items)
            fb = dict(cold_items=cold_items)
        print(f"\n=== {scen}: {len(target)} ratings to predict, "
              f"{len(tr)} training ratings ===")
        base = {"scenario": scen, "n_target_ratings": len(target)}

        p = np.full(len(target), tr.rating.mean())
        rows.append({**base, "model": "Global mean (reference)", "seed": -1,
                     "RMSE": rmse(target.rating, p), "MAE": mae(target.rating, p)})
        for name, (rf, pf) in fit_classical(tr, movies).items():
            rows.append({**base, "model": name, "seed": -1,
                         **score(wrap(rf) if wrap else rf, pf, history, target)})
            print(" ", name, "done")

        loaders, _, _, mu = get_loaders(**kw)      # cold entities never reach training/val
        for name in args.models:
            for seed in args.seeds:
                model, info = train_model(name, seed, loaders, len(u2i), len(i2i),
                                          content, mu)
                apply_average_fallback(model, u2i, i2i, **fb)
                rows.append({**base, "model": name, "seed": seed,
                             **score_neural(model, u2i, i2i, history, target, wrap)})
                print(f"  {name} seed {seed} done")
        allr = save_merge(METRICS / "cold_start_results.csv", pd.DataFrame(rows), KEYS)
        rows = []

    pd.set_option("display.width", 200)
    cols = ["scenario", "model", "RMSE", "MAE", "Precision@10", "Recall@10",
            "NDCG@10", "eval_users"]
    print(allr[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()