import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from src.config import PROCESSED, SEED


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


class RatingsDataset(Dataset):
    def __init__(self, df, user2idx, item2idx):
        self.u = torch.tensor(df.userId.map(user2idx).values, dtype=torch.long)
        self.i = torch.tensor(df.movieId.map(item2idx).values, dtype=torch.long)
        self.y = torch.tensor(df.rating.values, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, k):
        return self.u[k], self.i[k], self.y[k]


def get_loaders(batch_size=256):
    user2idx, item2idx = build_index()
    dfs = {s: pd.read_csv(PROCESSED / f"{s}.csv") for s in ["train", "val", "test"]}
    for s, df in dfs.items():
        ok = df.userId.isin(user2idx).all() and df.movieId.isin(item2idx).all()
        assert ok, f"Unknown user/movie id found in {s}.csv"
    loaders = {s: DataLoader(RatingsDataset(df, user2idx, item2idx),
                             batch_size=batch_size, shuffle=(s == "train"),
                             num_workers=0)       # num_workers=0 is safest on Windows
               for s, df in dfs.items()}
    return loaders, user2idx, item2idx, float(dfs["train"].rating.mean())