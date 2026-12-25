import argparse
import copy
import time
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from src.config import PROCESSED, MODELS, METRICS, K, REL_THRESHOLD
from src.evaluation.metrics import evaluate_ranking, evaluate_ranking_per_user
from src.evaluation.neural_eval import NeuralRanker
from src.training.data import build_index, load_content_matrix, set_seed
from src.training.registry import build_model


def make_pairs(train, u2i, i2i):
    """Positives = training ratings >= 4. `seen` marks everything the user rated."""
    pos = train[train.rating >= REL_THRESHOLD]
    u = torch.tensor(pos.userId.map(u2i).values, dtype=torch.long)
    i = torch.tensor(pos.movieId.map(i2i).values, dtype=torch.long)
    seen = torch.zeros(len(u2i), len(i2i), dtype=torch.bool)
    seen[torch.tensor(train.userId.map(u2i).values),
         torch.tensor(train.movieId.map(i2i).values)] = True
    return u, i, seen


def sample_negatives(u, seen):
    """One random movie per positive that the user has NOT rated in train."""
    n_items = seen.shape[1]
    neg = torch.randint(0, n_items, u.shape)
    for _ in range(10):
        bad = seen[u, neg]
        if not bad.any():
            break
        neg[bad] = torch.randint(0, n_items, (int(bad.sum()),))
    return neg


def fit_bpr(model, pairs, val_ndcg, epochs=30, lr=1e-3, wd=1e-5, batch=512, patience=4):
    """BPR loss: -log sigmoid( score(user, liked) - score(user, random unseen) ).
    Early stopping on VALIDATION NDCG@10."""
    u_all, i_all, seen = pairs
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state, bad, ep = -1.0, None, 0, 0
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(u_all))
        total = 0.0
        for s in range(0, len(perm), batch):
            idx = perm[s:s + batch]
            u, ip = u_all[idx], i_all[idx]
            ineg = sample_negatives(u, seen)
            loss = -F.logsigmoid(model(u, ip) - model(u, ineg)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        nd = val_ndcg(model)
        print(f"   epoch {ep:02d} | BPR loss {total / len(perm):.4f} | val NDCG@{K} {nd:.4f}")
        if nd > best + 1e-4:
            best, best_state, bad = nd, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return {"best_val_ndcg": best, "epochs_run": ep,
            "train_seconds": time.perf_counter() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["mf", "ncf", "content", "fusion_attention"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = ap.parse_args()

    u2i, i2i = build_index()
    content = load_content_matrix()
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    test = pd.read_csv(PROCESSED / "test.csv")
    mu = float(train.rating.mean())
    pairs = make_pairs(train, u2i, i2i)
    print("positive pairs:", len(pairs[0]))

    def val_ndcg(model):   # validation: user history = train only
        r = NeuralRanker(model, u2i, i2i).recommend
        return evaluate_ranking(r, train, val, K, REL_THRESHOLD)[f"NDCG@{K}"]

    rows = []
    for name in args.models:
        per_seed = []
        for seed in args.seeds:
            set_seed(seed)
            model = build_model(name, len(u2i), len(i2i), content, mu)
            info = fit_bpr(model, pairs, val_ndcg)
            torch.save(model.state_dict(), MODELS / f"bpr_{name}_seed{seed}.pt")
            pu = evaluate_ranking_per_user(NeuralRanker(model, u2i, i2i).recommend,
                                           pd.concat([train, val]), test, K, REL_THRESHOLD)
            res = {c: pu[c].mean() for c in
                   [f"Precision@{K}", f"Recall@{K}", f"NDCG@{K}"]}
            res.update(info)
            per_seed.append(res)
            print(f"{name} seed {seed}: test NDCG@{K} = {res[f'NDCG@{K}']:.4f}")
            if seed == args.seeds[0]:
                pu.to_csv(METRICS / f"per_user_bpr_{name}.csv", index=False)
        df = pd.DataFrame(per_seed)
        row = {"model": f"BPR-{name}", "n_seeds": len(df)}
        for c in [f"Precision@{K}", f"Recall@{K}", f"NDCG@{K}", "train_seconds", "epochs_run"]:
            row[c], row[c + "_std"] = df[c].mean(), df[c].std()
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(METRICS / "ranking_loss_results.csv", index=False)
    show = ["model", f"Precision@{K}", f"Recall@{K}", f"NDCG@{K}", f"NDCG@{K}_std"]
    print(out[show].round(4).to_string(index=False))


if __name__ == "__main__":
    main()