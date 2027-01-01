import numpy as np
import torch
from torch.nn import functional as F


def fold_in(I, b, liked_rows, rated_rows, steps=100, lr=0.05, reg=1e-2, n_neg=5, seed=0):
    """Learn a vector for a NEW user from the few movies they liked, with the item vectors
    frozen. Start from the average of the liked items' vectors, then refine with the same
    BPR idea used in training. Returns a score for every movie (rated ones = -inf),
    or None when the user liked nothing (caller must use a fallback)."""
    if len(liked_rows) == 0:
        return None
    g = torch.Generator().manual_seed(seed)
    liked = torch.as_tensor(liked_rows, dtype=torch.long)
    mask = torch.zeros(I.shape[0], dtype=torch.bool)
    mask[torch.as_tensor(rated_rows, dtype=torch.long)] = True
    cand = (~mask).nonzero().squeeze(1)
    u = I[liked].mean(0).clone().requires_grad_(True)
    opt = torch.optim.Adam([u], lr=lr)
    for _ in range(steps):
        neg = cand[torch.randint(len(cand), (len(liked), n_neg), generator=g)]
        pos_s = I[liked] @ u + b[liked]
        neg_s = I[neg] @ u + b[neg]
        loss = -F.logsigmoid(pos_s.unsqueeze(1) - neg_s).mean() + reg * u.pow(2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    scores = (I @ u + b).detach().clone()
    scores[mask] = -float("inf")
    return scores.numpy()