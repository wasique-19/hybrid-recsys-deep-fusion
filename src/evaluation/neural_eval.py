import numpy as np
import torch


@torch.no_grad()
def predict_df(model, df, u2i, i2i, batch=4096):
    """Predicted ratings (clipped to 1..5) for every row of df."""
    model.eval()
    u = torch.tensor(df.userId.map(u2i).values, dtype=torch.long)
    i = torch.tensor(df.movieId.map(i2i).values, dtype=torch.long)
    out = [model(u[s:s + batch], i[s:s + batch]) for s in range(0, len(u), batch)]
    return np.clip(torch.cat(out).numpy(), 1, 5)


class NeuralRanker:
    """Ranks ALL movies for a user by predicted rating, hides already-seen ones."""
    def __init__(self, model, u2i, i2i):
        self.model = model.eval()
        self.u2i = u2i
        self.item_ids = np.array(list(i2i.keys()))
        self.item_idx = torch.tensor(list(i2i.values()), dtype=torch.long)

    @torch.no_grad()
    def recommend(self, user_id, seen, k=10):
        if user_id not in self.u2i:
            return []
        u = torch.full_like(self.item_idx, self.u2i[user_id])
        s = self.model(u, self.item_idx).numpy().copy()
        s[np.isin(self.item_ids, list(seen))] = -np.inf
        return self.item_ids[np.argsort(-s)[:k]].tolist()