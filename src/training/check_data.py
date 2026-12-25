from src.training.data import get_loaders, set_seed

set_seed()
loaders, u2i, i2i, mu = get_loaders(256)
print("users:", len(u2i), "| items:", len(i2i), "| train mean rating:", round(mu, 4))
for name, dl in loaders.items():
    print(name, "rows:", len(dl.dataset), "| batches:", len(dl))
u, i, y = next(iter(loaders["train"]))
print(u.shape, i.shape, y.shape)
print(u[:5], i[:5], y[:5])