import torch
from torch import nn
from src.embeddings.ncf import NCFBranch
from src.embeddings.content_branch import ContentBranch
from src.fusion.attention import make_fusion


class FusionRecommender(nn.Module):
    """CF branch (NCF) + content branch (MiniLM) -> fusion -> FC layers -> rating."""
    def __init__(self, n_users, n_items, content_matrix, global_mean=3.5,
                 fusion="attention", emb_dim=32, dim=32, dropout=0.2):
        super().__init__()
        self.cf = NCFBranch(n_users, n_items, emb_dim=emb_dim, hidden=(64,),
                            out_dim=dim, dropout=dropout)
        self.ct = ContentBranch(content_matrix, out_dim=dim, dropout=dropout)
        self.fusion = make_fusion(fusion, dim)
        self.head = nn.Sequential(nn.Linear(self.fusion.out_dim, 32), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(32, 1))
        self.register_buffer("mu", torch.tensor(float(global_mean)))

    def encode(self, u, i):
        return self.fusion(self.cf(u, i), self.ct(i))      # (fused vector, alpha)

    def forward(self, u, i):
        z, _ = self.encode(u, i)
        return self.mu + self.head(z).squeeze(-1)

    @torch.no_grad()
    def attention_weights(self, u, i):
        self.eval()
        return self.encode(u, i)[1]                         # (B, 2) = [cf, content]