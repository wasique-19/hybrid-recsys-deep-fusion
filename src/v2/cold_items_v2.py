import argparse
import numpy as np
import pandas as pd
import torch
from src.config import METRICS, K, REL_THRESHOLD
from src.evaluation.cold_start import only_cold
from src.evaluation.metrics import evaluate_ranking_per_user
from src.evaluation.suite import save_merge
from src.training.data import set_seed
from src.v2.experiment import load_data, load_best, build_from_cfg, cold_sets, RANK
from src.v2.trainer import fit_v2, V2Ranker
from src.v2.models import load_content
from src.config import MODELS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="auto", choices=["auto", "mf", "lightgcn"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    movies, train, val, test, u2i, i2i = load_data()
    everything, _, cold_items = cold_sets(train, val, test)
    print("cold items:", len(cold_items))

    if args.backbone == "auto":
        best = max((load_best(k) | {"kind": k} for k in ["mf", "lightgcn"]),
                   key=lambda b: b["val_ndcg"])
    else:
        best = load_best(args.backbone) | {"kind": args.backbone}
    kind, fit_kw = best["kind"], dict(best["fit"])
    if args.quick:
        fit_kw["epochs"] = 2
    seeds = [42] if args.quick else args.seeds

    # models trained WITHOUT any rating of the cold items; they are never sampled as negatives
    tr = train[~train.movieId.isin(cold_items)]
    va = val[~val.movieId.isin(cold_items)]
    target = everything[everything.movieId.isin(cold_items)]
    cold_idx = torch.tensor([i2i[m] for m in cold_items], dtype=torch.long)
    warm_idx = torch.tensor([ix for m, ix in i2i.items() if m not in cold_items], dtype=torch.long)
    warm_ids = set(movies.movieId) - cold_items

    versions = ["v1"] + (["v2"] if (MODELS / "content_embeddings_v2.npy").exists() else [])
    configs = {f"CF only ({kind}, BPR)": dict(best["cfg"])}
    for v in versions:
        for fusion in ["content", "attention"]:
            configs[f"Hybrid[{kind}] {fusion} content-{v}"] = dict(
                best["cfg"], fusion=fusion, content=v, dropout=0.2)

    rows = []
    for name, cfg in configs.items():
        for seed in seeds:
            set_seed(seed)
            model = build_from_cfg(cfg, tr, u2i, i2i)
            fit_v2(model, tr, va, u2i, i2i, seed, exclude_items=cold_idx.tolist(), **fit_kw)
            model.fallback_items(cold_idx, warm_idx)       # average embedding for cold items
            rec = only_cold(V2Ranker(model, u2i, i2i).recommend, warm_ids, cold_items)
            pu = evaluate_ranking_per_user(rec, tr, target, K, REL_THRESHOLD)
            row = {"scenario": "new_item", "model": name, "seed": seed,
                   "eval_users": len(pu), **{c: pu[c].mean() for c in RANK}}
            rows.append(row)
            print(f"  {name} seed {seed}: NDCG@{K} {row[f'NDCG@{K}']:.4f}")
    new = pd.DataFrame(rows)
    save_merge(METRICS / "v2_cold_item.csv", new, ["scenario", "model", "seed"])
    g = new.groupby("model")[RANK].agg(["mean", "std"]).round(4)
    print("\nNew-item ranking, mean/std over seeds (Week 3 reference: TF-IDF 0.1498, "
          "MSE fusion 0.188, no-information 0.1231):")
    print(g.to_string())


if __name__ == "__main__":
    main()