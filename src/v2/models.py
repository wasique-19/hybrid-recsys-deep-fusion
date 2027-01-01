import numpy as np
import torch
from torch import nn
from src.config import MODELS
from src.fusion.attention import make_fusion


def load_content(version):
    f = MODELS / ("content_embeddings.npy" if version == "v1"
                  else f"content_embeddings_{version}.npy")
    if not f.exists():
        raise FileNotFoundError(f"{f} not found. Create it first (Day 31 for v2).")
    return np.load(f)


def build_adjacency(pos_u, pos_i, n_users, n_items):
    """Symmetric-normalised bipartite graph  D^-1/2 A D^-1/2  as a sparse tensor."""
    n = n_users + n_items
    r = torch.cat([pos_u, pos_i + n_users])
    c = torch.cat([pos_i + n_users, pos_u])
    deg = torch.zeros(n).index_add_(0, r, torch.ones(len(r)))
    inv = deg.pow(-0.5)
    inv[torch.isinf(inv)] = 0.0
    return torch.sparse_coo_tensor(torch.stack([r, c]), inv[r] * inv[c], (n, n)).coalesce()


class MFBPR(nn.Module):
    """Matrix factorisation scored by a dot product (+ item bias)."""
    def __init__(self, n_users, n_items, dim=64):
        super().__init__()
        self.dim = dim
        self.P = nn.Embedding(n_users, dim)
        self.Q = nn.Embedding(n_items, dim)
        self.bias = nn.Embedding(n_items, 1)
        nn.init.normal_(self.P.weight, std=0.1)
        nn.init.normal_(self.Q.weight, std=0.1)
        nn.init.zeros_(self.bias.weight)

    def embeddings(self):
        return self.P.weight, self.Q.weight, self.bias.weight.squeeze(-1)

    def reg_loss(self, u, ip, ineg):
        return self.P(u).pow(2).sum() + self.Q(ip).pow(2).sum() + self.Q(ineg).pow(2).sum()

    @torch.no_grad()
    def fallback_items(self, cold, warm):
        self.Q.weight[cold] = self.Q.weight[warm].mean(0, keepdim=True)
        self.bias.weight[cold] = self.bias.weight[warm].mean(0, keepdim=True)


class LightGCN(nn.Module):
    """Graph collaborative filtering: embeddings are smoothed over the user-item graph
    (no weights, no non-linearity) and averaged over layers."""
    def __init__(self, n_users, n_items, adj, dim=64, layers=3):
        super().__init__()
        self.dim, self.nu, self.ni, self.layers, self.adj = dim, n_users, n_items, layers, adj
        self.E = nn.Embedding(n_users + n_items, dim)
        nn.init.normal_(self.E.weight, std=0.1)

    def embeddings(self):
        x = self.E.weight
        out = [x]
        for _ in range(self.layers):
            x = torch.sparse.mm(self.adj, x)
            out.append(x)
        final = torch.stack(out).mean(0)
        return final[:self.nu], final[self.nu:], torch.zeros(self.ni)

    def reg_loss(self, u, ip, ineg):
        return (self.E(u).pow(2).sum() + self.E(ip + self.nu).pow(2).sum()
                + self.E(ineg + self.nu).pow(2).sum())

    @torch.no_grad()
    def fallback_items(self, cold, warm):
        self.E.weight[self.nu + cold] = self.E.weight[self.nu + warm].mean(0, keepdim=True)


class Hybrid(nn.Module):
    """Two-tower hybrid: the ITEM vector fuses the collaborative vector (from a backbone)
    with a projected MiniLM content vector; score = user . item (+ bias).
    fusion: 'cf' (no content) | 'content' (content only) | 'average' | 'attention' | 'gated'"""
    def __init__(self, backbone, content_matrix, fusion="attention", dropout=0.2):
        super().__init__()
        self.backbone, self.kind, d = backbone, fusion, backbone.dim
        self.register_buffer("table", torch.as_tensor(content_matrix, dtype=torch.float32))
        self.proj = nn.Sequential(nn.Linear(self.table.shape[1], 128), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(128, d))
        self.fuse = make_fusion(fusion, d) if fusion in ("attention", "average", "gated") else None

    def embeddings(self):
        U, I_cf, b = self.backbone.embeddings()
        if self.kind == "cf":
            return U, I_cf, b
        I_ct = self.proj(self.table)
        if self.kind == "content":
            return U, I_ct, b
        I, _ = self.fuse(I_cf, I_ct)
        return U, I, b

    @torch.no_grad()
    def item_weights(self):
        """(n_items, 2) = [collaborative, content] weights (attention / gated only)."""
        self.eval()
        _, I_cf, _ = self.backbone.embeddings()
        return self.fuse(I_cf, self.proj(self.table))[1]

    def reg_loss(self, u, ip, ineg):
        return self.backbone.reg_loss(u, ip, ineg)

    def fallback_items(self, cold, warm):
        self.backbone.fallback_items(cold, warm)