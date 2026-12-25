import torch
from torch import nn


class AttentionFusion(nn.Module):
    """Learns, for every user-item pair, how much to trust each branch.
        e_k   = v^T tanh(W h_k + b)          k in {cf, content}
        alpha = softmax(e_1, e_2)
        z     = alpha_1 * h_cf + alpha_2 * h_content"""
    def __init__(self, dim, attn_dim=16):
        super().__init__()
        self.W = nn.Linear(dim, attn_dim)
        self.v = nn.Linear(attn_dim, 1, bias=False)
        self.out_dim = dim

    def forward(self, h_cf, h_ct):
        H = torch.stack([h_cf, h_ct], dim=1)              # (B, 2, d)
        e = self.v(torch.tanh(self.W(H))).squeeze(-1)     # (B, 2)
        alpha = torch.softmax(e, dim=1)
        z = (alpha.unsqueeze(-1) * H).sum(dim=1)          # (B, d)
        return z, alpha


class ConcatFusion(nn.Module):
    """z = [h_cf ; h_content]   (no weighting at all)"""
    def __init__(self, dim):
        super().__init__()
        self.out_dim = 2 * dim

    def forward(self, h_cf, h_ct):
        return torch.cat([h_cf, h_ct], dim=-1), None


class AverageFusion(nn.Module):
    """z = 0.5*h_cf + 0.5*h_content   (fixed, manually chosen weights)"""
    def __init__(self, dim):
        super().__init__()
        self.out_dim = dim

    def forward(self, h_cf, h_ct):
        return 0.5 * h_cf + 0.5 * h_ct, None


class GatedFusion(nn.Module):
    """g = sigmoid(W [h_cf ; h_content]);  z = g*h_cf + (1-g)*h_content"""
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Linear(2 * dim, dim)
        self.out_dim = dim

    def forward(self, h_cf, h_ct):
        g = torch.sigmoid(self.gate(torch.cat([h_cf, h_ct], dim=-1)))
        z = g * h_cf + (1 - g) * h_ct
        a = g.mean(dim=1)
        return z, torch.stack([a, 1 - a], dim=1)


def make_fusion(kind, dim):
    kinds = {"attention": AttentionFusion, "concat": ConcatFusion,
             "average": AverageFusion, "gated": GatedFusion}
    if kind not in kinds:
        raise ValueError(f"Unknown fusion '{kind}'. Choose from {list(kinds)}")
    return kinds[kind](dim)