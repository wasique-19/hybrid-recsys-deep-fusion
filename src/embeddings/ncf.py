import torch
from torch import nn


class NCFBranch(nn.Module):
    """(user_idx, item_idx) -> CF vector of size out_dim."""
    def __init__(self, n_users, n_items, emb_dim=32, hidden=(64,),
                 out_dim=32, dropout=0.2):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)
        nn.init.normal_(self.user_emb.weight, std=0.05)
        nn.init.normal_(self.item_emb.weight, std=0.05)
        layers, d = [], 2 * emb_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers += [nn.Linear(d, out_dim), nn.ReLU()]
        self.mlp = nn.Sequential(*layers)
        self.out_dim = out_dim

    def forward(self, u, i):
        return self.mlp(torch.cat([self.user_emb(u), self.item_emb(i)], dim=-1))


class NCFRegressor(nn.Module):
    """NCF branch + a linear head that predicts the rating (standalone CF model)."""
    def __init__(self, n_users, n_items, global_mean=3.5, **kw):
        super().__init__()
        self.branch = NCFBranch(n_users, n_items, **kw)
        self.head = nn.Linear(self.branch.out_dim, 1)
        self.register_buffer("mu", torch.tensor(float(global_mean)))

    def forward(self, u, i):
        return self.mu + self.head(self.branch(u, i)).squeeze(-1)