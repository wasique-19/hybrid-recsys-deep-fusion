import numpy as np
import torch
from src.config import MODELS
from src.training.data import get_loaders, set_seed
from src.training.trainer import fit
from src.embeddings.content_branch import ContentOnlyRegressor


def main():
    set_seed()
    loaders, u2i, i2i, mu = get_loaders()
    emb = np.load(MODELS / "content_embeddings.npy")
    assert emb.shape[0] == len(i2i), "content_embeddings rows must match item index"
    model = ContentOnlyRegressor(len(u2i), emb, global_mean=mu)
    print(fit(model, loaders))
    torch.save(model.state_dict(), MODELS / "content_only.pt")


if __name__ == "__main__":
    main()