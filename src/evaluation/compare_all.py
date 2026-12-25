import pandas as pd
from src.config import METRICS, K

COLS = ["RMSE", "MAE", f"Precision@{K}", f"Recall@{K}", f"NDCG@{K}"]
LABELS = {"mf": "MF (deep embeddings)", "ncf": "NCF (CF branch)",
          "content": "Content-only deep (MiniLM)",
          "fusion_attention": "Proposed: NCF + MiniLM + attention"}


def fmt(row, c):
    v = row.get(c)
    if pd.isna(v):
        return "-"
    s = row.get(c + "_std")
    return f"{v:.4f}" if pd.isna(s) else f"{v:.4f} ± {s:.4f}"


def main():
    base = pd.read_csv(METRICS / "evaluation_metrics.csv")
    deep = pd.read_csv(METRICS / "evaluation_metrics_deep.csv")
    deep["model"] = deep.model.map(lambda m: LABELS.get(m, m))
    allm = pd.concat([base, deep], ignore_index=True)
    allm.to_csv(METRICS / "comparison_table_numeric.csv", index=False)
    table = pd.DataFrame({"model": allm.model,
                          **{c: [fmt(r, c) for _, r in allm.iterrows()] for c in COLS}})
    table.to_csv(METRICS / "comparison_table.csv", index=False)
    print(table.to_string(index=False))
    print("\nBaselines: single deterministic run. Deep models: mean ± std over seeds.")


if __name__ == "__main__":
    main()