import copy
import time
import numpy as np
import torch
from torch.nn import functional as F
from src.config import K, REL_THRESHOLD
from src.evaluation.metrics import evaluate_ranking
from src.training.data import set_seed
from src.training.train_bpr import make_pairs, sample_negatives


class V2Ranker:
    """Scores every movie for every user once (U @ I.T + b), then answers recommend()."""
    def __init__(self, model, u2i, i2i):
        model.eval()
        with torch.no_grad():
            U, I, b = model.embeddings()
            self.S = (U @ I.T + b).numpy()
        self.u2i = u2i
        self.item_ids = np.array(list(i2i.keys()))

    def recommend(self, user_id, seen, k=10):
        if user_id not in self.u2i:
            return []
        s = self.S[self.u2i[user_id]].copy()
        s[np.isin(self.item_ids, list(seen))] = -np.inf
        return self.item_ids[np.argsort(-s)[:k]].tolist()


def fit_v2(model, train, val, u2i, i2i, seed=42, epochs=60, lr=1e-3, reg=1e-4,
           batch=1024, n_neg=1, patience=6, exclude_items=None, verbose=False):
    """BPR training. Early stopping on VALIDATION NDCG@10 (history = train).
    exclude_items: item indices that must never be sampled as negatives (cold-start tests)."""
    set_seed(seed)
    u_all, i_all, seen = make_pairs(train, u2i, i2i)
    if exclude_items is not None and len(exclude_items):
        seen[:, torch.as_tensor(list(exclude_items), dtype=torch.long)] = True
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    def val_ndcg():
        r = V2Ranker(model, u2i, i2i).recommend
        return evaluate_ranking(r, train, val, K, REL_THRESHOLD)[f"NDCG@{K}"]

    best, best_state, bad, ep = -1.0, None, 0, 0
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(u_all))
        total = 0.0
        for s in range(0, len(perm), batch):
            idx = perm[s:s + batch]
            u, ip = u_all[idx], i_all[idx]
            ineg = torch.stack([sample_negatives(u, seen) for _ in range(n_neg)], dim=1)
            U, I, b = model.embeddings()
            pos = (U[u] * I[ip]).sum(-1) + b[ip]
            neg = (U[u].unsqueeze(1) * I[ineg]).sum(-1) + b[ineg]
            loss = (-F.logsigmoid(pos.unsqueeze(1) - neg).mean()
                    + reg * model.reg_loss(u, ip, ineg) / (2 * len(u)))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        nd = val_ndcg()
        if verbose:
            print(f"   epoch {ep:02d} | loss {total / len(perm):.4f} | val NDCG@{K} {nd:.4f}")
        if nd > best + 1e-4:
            best, best_state, bad = nd, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return {"best_val_ndcg": best, "epochs_run": ep,
            "train_seconds": time.perf_counter() - t0,
            "params": sum(p.numel() for p in model.parameters())}