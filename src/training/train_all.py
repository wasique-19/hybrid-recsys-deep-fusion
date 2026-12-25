import argparse
import os
import pandas as pd
import torch
from src.config import MODELS, METRICS
from src.training.data import get_loaders, load_content_matrix
from src.training.registry import train_model, model_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["mf", "ncf", "content", "fusion_attention"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = ap.parse_args()

    MODELS.mkdir(exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    loaders, u2i, i2i, mu = get_loaders()
    content = load_content_matrix()
    assert content.shape[0] == len(i2i), "content_embeddings rows != number of items"

    rows = []
    for name in args.models:
        for seed in args.seeds:
            model, info = train_model(name, seed, loaders, len(u2i), len(i2i), content, mu)
            path = model_path(name, seed)
            torch.save(model.state_dict(), path)
            row = {"model": name, "seed": seed, **info,
                   "model_size_kb": os.path.getsize(path) / 1024}
            rows.append(row)
            print(f"{name:<17} seed {seed}: val RMSE {info['best_val_rmse']:.4f} | "
                  f"{info['epochs_run']} epochs | {info['train_seconds']:.0f}s | "
                  f"{info['params']:,} params")

    log_path = METRICS / "training_log.csv"
    new = pd.DataFrame(rows)
    if log_path.exists():
        old = pd.read_csv(log_path)
        keep = old.merge(new[["model", "seed"]], on=["model", "seed"],
                         how="left", indicator=True)
        old = old[(keep["_merge"] == "left_only").values]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(log_path, index=False)
    print("Saved", log_path)


if __name__ == "__main__":
    main()