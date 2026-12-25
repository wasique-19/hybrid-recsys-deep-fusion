import argparse
import time
import numpy as np
import pandas as pd
import torch
from src.config import PROCESSED, METRICS, K, REL_THRESHOLD
from src.evaluation.metrics import rmse, mae, evaluate_ranking_per_user
from src.evaluation.neural_eval import predict_df, NeuralRanker
from src.training.data import build_index, load_content_matrix
from src.training.registry import build_model, model_path

RANK = [f"Precision@{K}", f"Recall@{K}", f"NDCG@{K}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["mf", "ncf", "content", "fusion_attention"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--out", default="evaluation_metrics_deep.csv")
    args = ap.parse_args()

    u2i, i2i = build_index()
    content = load_content_matrix()
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    test = pd.read_csv(PROCESSED / "test.csv")
    mu = float(train.rating.mean())
    history = pd.concat([train, val])
    log = pd.read_csv(METRICS / "training_log.csv")

    rows = []
    for name in args.models:
        per_seed = []
        for seed in args.seeds:
            model = build_model(name, len(u2i), len(i2i), content, mu)
            model.load_state_dict(torch.load(model_path(name, seed)))
            model.eval()
            preds = predict_df(model, test, u2i, i2i)
            res = {"RMSE": rmse(test.rating, preds), "MAE": mae(test.rating, preds)}
            t = time.perf_counter()
            pu = evaluate_ranking_per_user(NeuralRanker(model, u2i, i2i).recommend,
                                           history, test, K, REL_THRESHOLD)
            res["recommend_ms_per_user"] = (time.perf_counter() - t) / len(pu) * 1000
            for c in RANK:
                res[c] = pu[c].mean()
            per_seed.append(res)
            if seed == args.seeds[0]:      # per-user files are used for significance tests
                pu.to_csv(METRICS / f"per_user_deep_{name}.csv", index=False)
                e = preds - test.rating.values
                err = test[["userId", "movieId"]].copy()
                err["sq_err"], err["abs_err"] = e ** 2, np.abs(e)
                err.to_csv(METRICS / f"rating_errors_deep_{name}.csv", index=False)
        df = pd.DataFrame(per_seed)
        row = {"model": name, "n_seeds": len(df)}
        for c in ["RMSE", "MAE"] + RANK + ["recommend_ms_per_user"]:
            row[c], row[c + "_std"] = df[c].mean(), df[c].std()
        lg = log[log.model == name]
        row.update({"fit_seconds": lg.train_seconds.mean(),
                    "params": int(lg.params.iloc[0]),
                    "model_size_kb": lg.model_size_kb.mean()})
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(METRICS / args.out, index=False)
    show = ["model", "RMSE", "RMSE_std", "MAE", f"NDCG@{K}", f"NDCG@{K}_std"]
    print(out[show].round(4).to_string(index=False))
    print("Saved evaluation_metrics_deep.csv (+ per_user_*.csv, rating_errors_*.csv)")


if __name__ == "__main__":
    main()