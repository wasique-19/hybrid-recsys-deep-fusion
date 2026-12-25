import pandas as pd
from src.config import METRICS

COLS = ["RMSE", "MAE", "Precision@10", "Recall@10", "NDCG@10"]


def main():
    df = pd.read_csv(METRICS / "cold_start_results.csv")
    g = df.groupby(["scenario", "model"], sort=False)
    mean, std, n = g[COLS].mean(), g[COLS].std(), g.size().rename("n_seeds")
    out = mean.join(std, rsuffix="_std").join(n).reset_index()
    out.to_csv(METRICS / "cold_start_summary.csv", index=False)
    show = pd.DataFrame({"scenario": out.scenario, "model": out.model,
                         "n_seeds": out.n_seeds})
    for c in COLS:
        show[c] = [("-" if pd.isna(m) else f"{m:.4f}" if pd.isna(s) else f"{m:.4f}±{s:.4f}")
                   for m, s in zip(out[c], out[c + "_std"])]
    pd.set_option("display.width", 220)
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()