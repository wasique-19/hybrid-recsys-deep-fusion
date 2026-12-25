import torch
from torch import nn


class ContentBranch(nn.Module):
    """item_idx -> content vector (frozen MiniLM embedding + trainable projection)."""
    def __init__(self, content_matrix, out_dim=32, dropout=0.2):
        super().__init__()
        self.register_buffer("table", torch.as_tensor(content_matrix, dtype=torch.float32))
        self.proj = nn.Sequential(
            nn.Linear(self.table.shape[1], 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, out_dim), nn.ReLU())
        self.out_dim = out_dim

    def forward(self, item_idx):
        return self.proj(self.table[item_idx])


class ContentOnlyRegressor(nn.Module):
    """Sanity-check model: user embedding + content vector -> rating."""
    def __init__(self, n_users, content_matrix, dim=32, global_mean=3.5):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, dim)
        nn.init.normal_(self.user_emb.weight, std=0.05)
        self.content = ContentBranch(content_matrix, out_dim=dim)
        self.head = nn.Sequential(nn.Linear(2 * dim, 32), nn.ReLU(), nn.Linear(32, 1))
        self.register_buffer("mu", torch.tensor(float(global_mean)))

    def forward(self, u, i):
        x = torch.cat([self.user_emb(u), self.content(i)], dim=-1)
        return self.mu + self.head(x).squeeze(-1)