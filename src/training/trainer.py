import copy
import time
import torch
from torch import nn


def run_epoch(model, loader, device="cpu", opt=None):
    """One pass over the data. Returns RMSE. Trains if an optimizer is given."""
    training = opt is not None
    model.train(training)
    total, n = 0.0, 0
    with torch.set_grad_enabled(training):
        for u, i, y in loader:
            u, i, y = u.to(device), i.to(device), y.to(device)
            pred = model(u, i)
            loss = nn.functional.mse_loss(pred, y)
            if training:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total += loss.item() * len(y)
            n += len(y)
    return (total / n) ** 0.5


def fit(model, loaders, epochs=40, lr=1e-3, weight_decay=1e-5,
        patience=4, device="cpu", verbose=True):
    """Train with early stopping on VALIDATION RMSE; restores the best weights."""
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, bad, ep = 1e9, None, 0, 0
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        tr = run_epoch(model, loaders["train"], device, opt)
        va = run_epoch(model, loaders["val"], device)
        if verbose:
            print(f"epoch {ep:02d} | train RMSE {tr:.4f} | val RMSE {va:.4f}")
        if va < best - 1e-4:
            best, best_state, bad = va, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                print("early stopping")
                break
    model.load_state_dict(best_state)
    return {"best_val_rmse": best, "epochs_run": ep,
            "train_seconds": time.perf_counter() - t0}