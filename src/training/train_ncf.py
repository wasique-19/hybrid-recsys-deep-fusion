import torch
from src.config import MODELS
from src.training.data import get_loaders, set_seed
from src.training.trainer import fit, run_epoch
from src.embeddings.ncf import NCFRegressor


def main():
    set_seed()
    loaders, u2i, i2i, mu = get_loaders()
    kw = dict(emb_dim=32, hidden=(64,), out_dim=32, dropout=0.2)
    model = NCFRegressor(len(u2i), len(i2i), global_mean=mu, **kw)
    res = fit(model, loaders, lr=1e-3, weight_decay=1e-5)
    print(res)

    MODELS.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODELS / "ncf.pt")
    m2 = NCFRegressor(len(u2i), len(i2i), global_mean=mu, **kw)
    m2.load_state_dict(torch.load(MODELS / "ncf.pt"))
    print("reloaded val RMSE:", round(run_epoch(m2, loaders["val"]), 4))


if __name__ == "__main__":
    main()