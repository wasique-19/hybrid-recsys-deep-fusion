import pandas as pd
import torch
from src.config import PROCESSED, METRICS
from src.training.data import build_index, load_content_matrix
from src.training.registry import build_model, model_path


def main(seed=42):
    u2i, i2i = build_index()
    train = pd.read_csv(PROCESSED / "train.csv")
    test = pd.read_csv(PROCESSED / "test.csv")
    model = build_model("fusion_attention", len(u2i), len(i2i), load_content_matrix(),
                        float(train.rating.mean()))
    model.load_state_dict(torch.load(model_path("fusion_attention", seed)))
    u = torch.tensor(test.userId.map(u2i).values, dtype=torch.long)
    i = torch.tensor(test.movieId.map(i2i).values, dtype=torch.long)
    a = model.attention_weights(u, i).numpy()

    df = test.copy()
    df["alpha_cf"], df["alpha_content"] = a[:, 0], a[:, 1]
    ic = train.groupby("movieId").size()
    uc = train.groupby("userId").size()
    df["item_train_ratings"] = pd.cut(df.movieId.map(ic).fillna(0),
                                      [-1, 0, 5, 20, 50, 1e9],
                                      labels=["0", "1-5", "6-20", "21-50", "51+"])
    df["user_train_ratings"] = pd.cut(df.userId.map(uc).fillna(0),
                                      [-1, 20, 50, 100, 1e9],
                                      labels=["<=20", "21-50", "51-100", "101+"])
    rows = []
    for g in ["item_train_ratings", "user_train_ratings"]:
        s = (df.groupby(g, observed=True)
             .agg(n=("alpha_cf", "size"), alpha_cf=("alpha_cf", "mean"),
                  alpha_content=("alpha_content", "mean")).reset_index())
        s.insert(0, "grouped_by", g)
        s = s.rename(columns={g: "group"})
        rows.append(s)
    out = pd.concat(rows)
    out.to_csv(METRICS / "attention_by_group.csv", index=False)
    print("overall mean alpha_cf = %.3f | alpha_content = %.3f"
          % (df.alpha_cf.mean(), df.alpha_content.mean()))
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()