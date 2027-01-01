import argparse
import numpy as np
import pandas as pd
import torch
from src.config import METRICS, MODELS, K
from src.evaluation.metrics import precision_at_k, recall_at_k, ndcg_at_k
from src.evaluation.suite import save_merge
from src.training.data import set_seed
from src.v2.experiment import load_data, load_best, build_from_cfg, cold_sets
from src.v2.foldin import fold_in
from src.v2.models import load_content
from src.v2.trainer import fit_v2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="auto", choices=["auto", "mf", "lightgcn"])
    ap.add_argument("--n-given", nargs="+", type=int, default=[3, 5, 10])
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    movies, train, val, test, u2i, i2i = load_data()
    everything, cold_users, _ = cold_sets(train, val, test)
    ids = movies.movieId.values
    pos = {m: i for i, m in enumerate(ids)}

    if args.backbone == "auto":
        best = max((load_best(k) | {"kind": k} for k in ["mf", "lightgcn"]),
                   key=lambda b: b["val_ndcg"])
    else:
        best = load_best(args.backbone) | {"kind": args.backbone}
    kind, fit_kw = best["kind"], dict(best["fit"])
    if args.quick:
        fit_kw["epochs"] = 2

    # the 94 cold users are completely unknown to the models
    tr = train[~train.userId.isin(cold_users)]
    va = val[~val.userId.isin(cold_users)]
    versions = ["v1"] + (["v2"] if (MODELS / "content_embeddings_v2.npy").exists() else [])
    cfgs = {f"Fold-in {kind} (CF only)": dict(best["cfg"])}
    for v in versions:
        cfgs[f"Fold-in hybrid[{kind}] attention content-{v}"] = dict(
            best["cfg"], fusion="attention", content=v, dropout=0.2)
    vecs = {}
    for name, cfg in cfgs.items():
        set_seed(42)
        model = build_from_cfg(cfg, tr, u2i, i2i)
        fit_v2(model, tr, va, u2i, i2i, 42, **fit_kw)
        model.eval()
        with torch.no_grad():
            _, I, b = model.embeddings()
        vecs[name] = (I.detach(), b.detach())
        print("trained", name)

    stats = tr.groupby("movieId").rating.agg(["mean", "count"])
    w = stats["count"] / (stats["count"] + 20)
    sc = w * stats["mean"] + (1 - w) * tr.rating.mean()
    popularity = np.array([sc.get(m, -np.inf) for m in ids], dtype=float)
    cnorm = {}
    for v in versions:
        c = load_content(v)
        cnorm[v] = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-9)

    def content_scorer(v):
        return lambda liked, rated: (None if not liked else cnorm[v] @ cnorm[v][liked].mean(0))

    methods = {"Popularity": lambda liked, rated: popularity.copy()}
    for v in versions:
        methods[f"Content profile ({v})"] = content_scorer(v)
    for name, (I, b) in vecs.items():
        methods[name] = (lambda I, b: lambda liked, rated: fold_in(I, b, liked, rated))(I, b)

    by_user = {u: g for u, g in everything[everything.userId.isin(cold_users)].groupby("userId")}
    rows = []
    for n in args.n_given:
        for draw in range(1 if args.quick else args.draws):
            rng = np.random.default_rng(1000 + draw)
            for u, g in by_user.items():
                g = g.sample(frac=1, random_state=int(rng.integers(1_000_000_000)))
                given, rest = g.iloc[:n], g.iloc[n:]
                rel = set(rest[rest.rating >= 4].movieId)
                if not rel:
                    continue
                rated = [pos[m] for m in given.movieId]
                liked = [pos[m] for m, r in zip(given.movieId, given.rating) if r >= 4]
                for mname, fn in methods.items():
                    s = fn(liked, rated)
                    fell_back = s is None
                    if fell_back:
                        s = popularity.copy()
                    s = np.array(s, dtype=float)
                    s[rated] = -np.inf
                    recs = ids[np.argsort(-s)[:K]].tolist()
                    rows.append({"method": mname, "n_given": n, "draw": draw, "userId": u,
                                 "fell_back_to_popularity": fell_back,
                                 f"Precision@{K}": precision_at_k(recs, rel, K),
                                 f"Recall@{K}": recall_at_k(recs, rel, K),
                                 f"NDCG@{K}": ndcg_at_k(recs, rel, K)})
    df = pd.DataFrame(rows)
    out = (df.groupby(["method", "n_given"])
           .agg(users_x_draws=("userId", "size"),
                no_liked_share=("fell_back_to_popularity", "mean"),
                **{f"Precision@{K}": (f"Precision@{K}", "mean"),
                   f"Recall@{K}": (f"Recall@{K}", "mean"),
                   f"NDCG@{K}": (f"NDCG@{K}", "mean")}).reset_index())
    out.to_csv(METRICS / "v2_foldin_results.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"\nNDCG@{K} for brand-new users who gave n ratings (mean over users and draws):")
    print(out.pivot(index="method", columns="n_given", values=f"NDCG@{K}").round(4).to_string())
    print("\nShare of cases where the user liked nothing yet (fallback to popularity):")
    print(out.pivot(index="method", columns="n_given", values="no_liked_share").round(2).to_string())


if __name__ == "__main__":
    main()