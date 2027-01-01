import json
import numpy as np
import pandas as pd
import torch
from src.config import PROCESSED, MODELS, METRICS, SEED, K, REL_THRESHOLD
from src.evaluation.metrics import evaluate_ranking_per_user
from src.evaluation.suite import save_merge
from src.training.data import build_index, set_seed
from src.training.train_bpr import make_pairs
from src.v2.models import MFBPR, LightGCN, Hybrid, build_adjacency, load_content
from src.v2.trainer import fit_v2, V2Ranker

RANK = [f"Precision@{K}", f"Recall@{K}", f"NDCG@{K}"]
RESULTS = METRICS / "v2_results.csv"


def load_data():
    movies = pd.read_csv(PROCESSED / "movies_clean.csv")
    train, val, test = [pd.read_csv(PROCESSED / f"{s}.csv") for s in ["train", "val", "test"]]
    u2i, i2i = build_index()
    return movies, train, val, test, u2i, i2i


def build_from_cfg(cfg, train, u2i, i2i):
    """cfg: backbone 'mf'|'lightgcn', dim, layers, and (optional) fusion + content version."""
    nu, ni = len(u2i), len(i2i)
    if cfg["backbone"] == "mf":
        base = MFBPR(nu, ni, cfg.get("dim", 64))
    else:
        pu, pi, _ = make_pairs(train, u2i, i2i)
        base = LightGCN(nu, ni, build_adjacency(pu, pi, nu, ni),
                        cfg.get("dim", 64), cfg.get("layers", 3))
    if cfg.get("fusion") in (None, "none"):
        return base
    return Hybrid(base, load_content(cfg["content"]), cfg["fusion"], cfg.get("dropout", 0.2))


def run_warm(name, tag, cfg, fit_kw, seeds, data):
    """Train with several seeds, evaluate on the TEST set, save models and a results row."""
    movies, train, val, test, u2i, i2i = data
    history = pd.concat([train, val])
    per_seed = []
    for seed in seeds:
        set_seed(seed)
        model = build_from_cfg(cfg, train, u2i, i2i)
        info = fit_v2(model, train, val, u2i, i2i, seed, **fit_kw)
        pu = evaluate_ranking_per_user(V2Ranker(model, u2i, i2i).recommend,
                                       history, test, K, REL_THRESHOLD)
        res = {c: pu[c].mean() for c in RANK}
        res.update(info)
        per_seed.append(res)
        torch.save(model.state_dict(), MODELS / f"v2_{tag}_seed{seed}.pt")
        (MODELS / f"v2_{tag}_seed{seed}.json").write_text(json.dumps({"cfg": cfg, "fit": fit_kw}))
        print(f"  {name} seed {seed}: test NDCG@{K} {res[f'NDCG@{K}']:.4f} "
              f"(val {info['best_val_ndcg']:.4f}, {info['epochs_run']} epochs)")
        if seed == seeds[0]:
            pu.to_csv(METRICS / f"per_user_v2_{tag}.csv", index=False)
    df = pd.DataFrame(per_seed)
    row = {"model": name, "tag": tag, "n_seeds": len(df)}
    for c in RANK + ["train_seconds", "epochs_run", "best_val_ndcg"]:
        row[c], row[c + "_std"] = df[c].mean(), df[c].std()
    row["params"] = int(df.params.iloc[0])
    METRICS.mkdir(parents=True, exist_ok=True)
    save_merge(RESULTS, pd.DataFrame([row]), ["model"])
    return row


def cold_sets(train, val, test, frac=0.10):
    """Same random cold users / cold items as the Week 3 experiments (same seed and order)."""
    everything = pd.concat([train, val, test], ignore_index=True)
    rng = np.random.default_rng(SEED)
    users = np.array(sorted(everything.userId.unique()))
    cold_users = set(rng.choice(users, int(frac * len(users)), replace=False).tolist())
    cnt = everything.groupby("movieId").size()
    eligible = cnt[cnt >= 10].index.values
    cold_items = set(rng.choice(eligible, int(frac * len(eligible)), replace=False).tolist())
    return everything, cold_users, cold_items


def load_best(kind):
    p = MODELS / f"v2_best_{kind}.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Run the tuning script for '{kind}' first.")
    return json.loads(p.read_text())