import argparse
import pandas as pd
import torch
from src.config import MODELS, METRICS
from src.v2.experiment import (load_data, load_best, run_warm, build_from_cfg, RESULTS)
from src.v2.models import load_content


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="auto", choices=["auto", "mf", "lightgcn"])
    ap.add_argument("--contents", nargs="+", default=None, help="v1 and/or v2")
    ap.add_argument("--fusions", nargs="+", default=["average", "attention"],
                    help="any of: content average attention gated")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--quick", action="store_true", help="smoke test: 2 epochs, 1 seed")
    args = ap.parse_args()
    data = load_data()
    movies, train, val, test, u2i, i2i = data

    if args.backbone == "auto":     # pick the backbone with the better VALIDATION NDCG
        best = max((load_best(k) | {"kind": k} for k in ["mf", "lightgcn"]),
                   key=lambda b: b["val_ndcg"])
    else:
        best = load_best(args.backbone) | {"kind": args.backbone}
    kind = best["kind"]
    print(f"Backbone: {kind}  (validation NDCG@10 {best['val_ndcg']:.4f})")
    fit_kw = dict(best["fit"])
    if args.quick:
        fit_kw["epochs"] = 2
    seeds = [42] if args.quick else args.seeds

    contents = args.contents
    if contents is None:
        contents = ["v1"] + (["v2"] if (MODELS / "content_embeddings_v2.npy").exists() else [])
    for v in contents:
        load_content(v)             # fail early with a clear message if a file is missing

    rows = []
    for v in contents:
        for fusion in args.fusions:
            cfg = dict(best["cfg"], fusion=fusion, content=v, dropout=0.2)
            name = f"v2 Hybrid[{kind}] {fusion} content-{v}"
            tag = f"hybrid_{kind}_{fusion}_{v}"
            print(f"\n=== {name} ===")
            rows.append(run_warm(name, tag, cfg, fit_kw, seeds, data))

    # how does attention weigh content vs collaborative, by how often a movie was rated?
    att = []
    for v in contents:
        if "attention" not in args.fusions:
            break
        tag = f"hybrid_{kind}_attention_{v}"
        cfg = dict(best["cfg"], fusion="attention", content=v, dropout=0.2)
        model = build_from_cfg(cfg, train, u2i, i2i)
        model.load_state_dict(torch.load(MODELS / f"v2_{tag}_seed{seeds[0]}.pt"))
        a = model.item_weights().numpy()
        cnt = train.groupby("movieId").size()
        n = pd.Series([cnt.get(m, 0) for m in i2i], name="n")
        grp = pd.cut(n, [-1, 0, 5, 20, 50, 1e9], labels=["0", "1-5", "6-20", "21-50", "51+"])
        d = pd.DataFrame({"content": v, "group": grp, "alpha_cf": a[:, 0], "alpha_content": a[:, 1]})
        att.append(d.groupby(["content", "group"], observed=True).mean().reset_index())
    if att:
        out = pd.concat(att)
        out.to_csv(METRICS / "v2_attention_by_group.csv", index=False)
        print("\nAttention weights by number of training ratings of the movie:")
        print(out.round(3).to_string(index=False))

    show = pd.read_csv(RESULTS)
    show = show[show.model.str.startswith("v2 ")][["model", "NDCG@10", "NDCG@10_std", "Recall@10", "n_seeds"]]
    print("\n", show.round(4).to_string(index=False))


if __name__ == "__main__":
    main()