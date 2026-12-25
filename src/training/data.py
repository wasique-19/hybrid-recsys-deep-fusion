import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from src.config import PROCESSED, MODELS, SEED


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_index():
    movies = pd.read_csv(PROCESSED / "movies_clean.csv")
    users = pd.read_csv(PROCESSED / "users_clean.csv")
    user2idx = {u: n for n, u in enumerate(sorted(users.userId.unique()))}
    item2idx = {m: n for n, m in enumerate(movies.movieId.tolist())}  # movies_clean order
    return user2idx, item2idx


def load_content_matrix():
    """MiniLM embeddings, one row per movie, in movies_clean.csv order."""
    return np.load(MODELS / "content_embeddings.npy")


class RatingsDataset(Dataset):
    def __init__(self, df, user2idx, item2idx):
        self.u = torch.tensor(df.userId.map(user2idx).values, dtype=torch.long)
        self.i = torch.tensor(df.movieId.map(item2idx).values, dtype=torch.long)
        self.y = torch.tensor(df.rating.values, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, k):
        return self.u[k], self.i[k], self.y[k]


def load_splits(train_fraction=1.0, data_seed=SEED, drop_users=None, drop_items=None):
    """Read train/val/test. Optionally (for experiments):
    - drop_users / drop_items: remove ALL their ratings from train and val
    - train_fraction: randomly keep only this share of the training ratings"""
    dfs = {s: pd.read_csv(PROCESSED / f"{s}.csv") for s in ["train", "val", "test"]}
    for s in ("train", "val"):
        if drop_users:
            dfs[s] = dfs[s][~dfs[s].userId.isin(drop_users)]
        if drop_items:
            dfs[s] = dfs[s][~dfs[s].movieId.isin(drop_items)]
    if train_fraction < 1.0:
        dfs["train"] = dfs["train"].sample(frac=train_fraction, random_state=data_seed)
    return dfs


def get_loaders(batch_size=256, train_fraction=1.0, data_seed=SEED,
                drop_users=None, drop_items=None):
    user2idx, item2idx = build_index()
    dfs = load_splits(train_fraction, data_seed, drop_users, drop_items)
    for s, df in dfs.items():
        ok = df.userId.isin(user2idx).all() and df.movieId.isin(item2idx).all()
        assert ok, f"Unknown user/movie id found in {s}.csv"
    loaders = {s: DataLoader(RatingsDataset(df, user2idx, item2idx),
                             batch_size=batch_size, shuffle=(s == "train"),
                             num_workers=0)       # num_workers=0 is safest on Windows
               for s, df in dfs.items()}
    return loaders, user2idx, item2idx, float(dfs["train"].rating.mean())