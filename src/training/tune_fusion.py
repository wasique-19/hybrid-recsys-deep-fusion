import json
import pandas as pd
from src.config import MODELS, METRICS
from src.training.data import get_loaders, load_content_matrix
from src.training.registry import train_model, DEFAULT_FUSION_CFG, CFG_PATH

GRID = [  # (learning rate, weight decay, dropout) - all judged on VALIDATION RMSE
    (1e-3, 1e-5, 0.2), (1e-3, 1e-4, 0.2), (5e-4, 1e-5, 0.2),
    (1e-3, 1e-5, 0.3), (5e-4, 1e-4, 0.3), (1e-3, 1e-4, 0.3),
]


def main():
    METRICS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    loaders, u2i, i2i, mu = get_loaders()
    content = load_content_matrix()
    rows = []
    for lr, wd, dr in GRID:
        cfg = {**DEFAULT_FUSION_CFG, "lr": lr, "weight_decay": wd, "dropout": dr}
        _, info = train_model("fusion_attention", 42, loaders, len(u2i), len(i2i),
                              content, mu, cfg=cfg)
        rows.append({"lr": lr, "weight_decay": wd, "dropout": dr,
                     "best_val_rmse": info["best_val_rmse"],
                     "epochs_run": info["epochs_run"],
                     "train_seconds": info["train_seconds"]})
        print(rows[-1])
    df = pd.DataFrame(rows).sort_values("best_val_rmse")
    df.to_csv(METRICS / "fusion_tuning.csv", index=False)
    b = df.iloc[0]
    best = {**DEFAULT_FUSION_CFG, "lr": float(b.lr), "weight_decay": float(b.weight_decay),
            "dropout": float(b.dropout)}
    CFG_PATH.write_text(json.dumps(best, indent=2))
    print("\nBest config saved to", CFG_PATH, "\n", best)


if __name__ == "__main__":
    main()