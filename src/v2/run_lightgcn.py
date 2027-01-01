import argparse
import json
import pandas as pd
from src.config import MODELS, METRICS
from src.training.data import set_seed
from src.v2.experiment import load_data, build_from_cfg, run_warm
from src.v2.trainer import fit_v2

# layers in {1,2,3}, regularisation and number of negatives are chosen on validation NDCG@10
GRID = [(2, 1e-4, 1), (2, 1e-4, 4), (2, 1e-3, 4), (2, 1e-2, 4), (1, 1e-3, 4), (3, 1e-3, 4)]   # (layers, reg, negatives)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 config, 2 epochs")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = ap.parse_args()
    data = load_data()
    movies, train, val, test, u2i, i2i = data
    grid = GRID[:1] if args.quick else GRID
    epochs = 2 if args.quick else 200
    METRICS.mkdir(parents=True, exist_ok=True)

    rows = []
    for layers, reg, n_neg in grid:
        cfg = {"backbone": "lightgcn", "dim": 64, "layers": layers}
        set_seed(42)
        model = build_from_cfg(cfg, train, u2i, i2i)
        info = fit_v2(model, train, val, u2i, i2i, 42, epochs=epochs, reg=reg,
                      batch=2048, n_neg=n_neg)
        rows.append({"layers": layers, "reg": reg, "n_neg": n_neg,
                     "val_ndcg": info["best_val_ndcg"], "epochs_run": info["epochs_run"],
                     "train_seconds": info["train_seconds"]})
        print(rows[-1])
    df = pd.DataFrame(rows).sort_values("val_ndcg", ascending=False)
    df.to_csv(METRICS / "v2_tuning_lightgcn.csv", index=False)
    b = df.iloc[0]
    best = {"cfg": {"backbone": "lightgcn", "dim": 64, "layers": int(b.layers)},
            "fit": {"epochs": epochs, "reg": float(b.reg), "batch": 2048,
                    "n_neg": int(b.n_neg)},
            "val_ndcg": float(b.val_ndcg)}
    (MODELS / "v2_best_lightgcn.json").write_text(json.dumps(best, indent=2))
    print("\nBest LightGCN config (by validation NDCG@10):", best)

    row = run_warm("v2 LightGCN (BPR)", "lightgcn", best["cfg"], best["fit"],
                   [42] if args.quick else args.seeds, data)
    print({k: round(v, 4) for k, v in row.items() if k.startswith("NDCG")})


if __name__ == "__main__":
    main()