import torch
from src.config import MODELS
from src.training.data import get_loaders, set_seed
from src.training.trainer import fit, run_epoch
from src.embeddings.mf import MFModel


def main():
    set_seed()
    loaders, u2i, i2i, mu = get_loaders()
    model = MFModel(len(u2i), len(i2i), dim=32, global_mean=mu)
    res = fit(model, loaders)
    print(res)

    MODELS.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODELS / "mf.pt")

    # reload check: the saved model must give the same val RMSE
    m2 = MFModel(len(u2i), len(i2i), dim=32, global_mean=mu)
    m2.load_state_dict(torch.load(MODELS / "mf.pt"))
    print("reloaded val RMSE:", round(run_epoch(m2, loaders["val"]), 4))


if __name__ == "__main__":
    main()