import pandas as pd
from src.config import METRICS, K
from src.evaluation.significance import wilcoxon_row

PAIRS = [  # (proposed file, other file, label)
    ("per_user_bpr_fusion_attention.csv", "per_user_ItemKNN_CF.csv", "BPR-fusion vs Item-kNN"),
    ("per_user_bpr_fusion_attention.csv", "per_user_Popularity.csv", "BPR-fusion vs Popularity"),
    ("per_user_bpr_fusion_attention.csv", "per_user_bpr_mf.csv", "BPR-fusion vs BPR-MF"),
    ("per_user_bpr_fusion_attention.csv", "per_user_deep_fusion_attention.csv",
     "BPR-fusion vs MSE-fusion"),
    ("per_user_bpr_mf.csv", "per_user_ItemKNN_CF.csv", "BPR-MF vs Item-kNN"),
]


def main():
    col, rows = f"NDCG@{K}", []
    for a, b, label in PAIRS:
        m = pd.read_csv(METRICS / a).merge(pd.read_csv(METRICS / b), on="userId",
                                           suffixes=("_a", "_b"))
        rows.append(wilcoxon_row(m[col + "_a"], m[col + "_b"], label, col + " (per user)"))
    out = pd.DataFrame(rows)
    out.to_csv(METRICS / "significance_bpr.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(5).to_string(index=False))


if __name__ == "__main__":
    main()