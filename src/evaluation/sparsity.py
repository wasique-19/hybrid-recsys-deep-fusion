import argparse
import numpy as np
import pandas as pd
from src.config import PROCESSED, METRICS, K
from src.evaluation.suite import fit_classical, score, score_neural, save_merge
from src.training.data import get_loaders, load_splits, build_index, load_content_matrix
from src.training.registry import train_model

LEVELS = [1.0, 0.75, 0.5, 0.25, 0.1]
KEYS = ["train_fraction", "model", "seed"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", nargs="+", type=float, default=LEVELS)
    ap.add_argument("--models", nargs="+",
                    default=["mf", "ncf", "content", "fusion_attention"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--skip-classical", action="store_true")
    args = ap.parse_args()

    movies = pd.read_csv(PROCESSED / "movies_clean.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    test = pd.read_csv(PROCESSED / "test.csv")
    u2i, i2i = build_index()
    content = load_content_matrix()
    path = METRICS / "sparsity_experiments.csv"
    METRICS.mkdir(parents=True, exist_ok=True)

    for frac in args.levels:
        print(f"\n=== keeping {frac:.0%} of training ratings ===")
        tr = load_splits(train_fraction=frac)["train"]
        history = pd.concat([tr, val])          # items a user is known to have seen
        base = {"train_fraction": frac, "train_ratings": len(tr),
                "matrix_sparsity": 1 - len(tr) / (len(u2i) * len(i2i))}
        rows = []
        if not args.skip_classical:
            for name, (rf, pf) in fit_classical(tr, movies).items():
                rows.append({**base, "model": name, "seed": -1,
                             **score(rf, pf, history, test)})
                print(" ", name, "done")
        loaders, _, _, mu = get_loaders(train_fraction=frac)
        for name in args.models:
            for seed in args.seeds:
                model, info = train_model(name, seed, loaders, len(u2i), len(i2i),
                                          content, mu)
                rows.append({**base, "model": name, "seed": seed,
                             "train_seconds": info["train_seconds"],
                             **score_neural(model, u2i, i2i, history, test)})
                print(f"  {name} seed {seed} done")
        allr = save_merge(path, pd.DataFrame(rows), KEYS)   # saved after every level

    for metric in ["RMSE", f"NDCG@{K}"]:
        print(f"\n{metric} by model and training fraction (test set)")
        print(allr.pivot_table(index="model", columns="train_fraction",
                               values=metric, aggfunc="mean").round(4).to_string())
    print("\nSaved", path)


if __name__ == "__main__":
    main()