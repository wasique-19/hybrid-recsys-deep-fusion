import json
import pandas as pd
import torch
from src.config import MODELS, METRICS
from src.v2.experiment import load_data, build_from_cfg, load_best


def main(seeds=(42, 43, 44)):
    movies, train, val, test, u2i, i2i = load_data()
    best = load_best("mf")                     # the backbone used by run_hybrid
    cnt = train.groupby("movieId").size()
    n = pd.Series([cnt.get(m, 0) for m in i2i])
    grp = pd.cut(n, [-1, 0, 5, 20, 50, 1e9], labels=["0", "1-5", "6-20", "21-50", "51+"])
    rows = []
    for v in ["v1", "v2"]:
        for s in seeds:
            f = MODELS / f"v2_hybrid_mf_attention_{v}_seed{s}.pt"
            if not f.exists():
                print("missing", f.name)
                continue
            cfg = dict(best["cfg"], fusion="attention", content=v, dropout=0.2)
            model = build_from_cfg(cfg, train, u2i, i2i)
            model.load_state_dict(torch.load(f))
            a = model.item_weights().numpy()
            d = pd.DataFrame({"content": v, "seed": s, "group": grp, "alpha_content": a[:, 1]})
            rows.append(d.groupby(["content", "seed", "group"], observed=True).mean().reset_index())
    out = pd.concat(rows)
    out.to_csv(METRICS / "v2_attention_by_group_seeds.csv", index=False)
    t = out.pivot_table(index=["content", "group"], columns="seed", values="alpha_content")
    print("Mean attention weight on CONTENT, by number of training ratings of the movie:")
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()