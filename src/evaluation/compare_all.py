import pandas as pd
from src.config import METRICS, K

COLS = ["RMSE", "MAE", f"Precision@{K}", f"Recall@{K}", f"NDCG@{K}"]
LABELS = {"mf": "MF (deep embeddings)", "ncf": "NCF (CF branch)",
          "content": "Content-only deep (MiniLM)",
          "fusion_attention": "Proposed: NCF + MiniLM + attention",
          "BPR-mf": "BPR-trained MF",
          "BPR-ncf": "BPR-trained NCF",
          "BPR-content": "BPR-trained content-only deep",
          "BPR-fusion_attention": "Proposed, BPR-trained: NCF + MiniLM + attention"}


def fmt(row, c):
    v = row.get(c)
    if pd.isna(v):
        return "-"
    s = row.get(c + "_std")
    return f"{v:.4f}" if pd.isna(s) else f"{v:.4f} ± {s:.4f}"


def main():
    parts = [pd.read_csv(METRICS / "evaluation_metrics.csv"),
             pd.read_csv(METRICS / "evaluation_metrics_deep.csv")]
    bpr_path = METRICS / "ranking_loss_results.csv"
    if bpr_path.exists():
        parts.append(pd.read_csv(bpr_path))        # ranking-loss models (no RMSE/MAE)
    allm = pd.concat(parts, ignore_index=True)
    allm["model"] = allm.model.map(lambda m: LABELS.get(m, m))
    allm.to_csv(METRICS / "comparison_table_numeric.csv", index=False)
    table = pd.DataFrame({"model": allm.model,
                          **{c: [fmt(r, c) for _, r in allm.iterrows()] for c in COLS}})
    table.to_csv(METRICS / "comparison_table.csv", index=False)
    print(table.to_string(index=False))
    print("\nBaselines: single deterministic run. Deep models: mean ± std over seeds.")
    print("BPR rows have no RMSE/MAE because BPR learns a ranking score, not a rating.")


if __name__ == "__main__":
    main()