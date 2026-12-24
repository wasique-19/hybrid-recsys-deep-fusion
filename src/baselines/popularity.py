import pandas as pd
from src.config import PROCESSED, METRICS, K, REL_THRESHOLD
from src.evaluation.metrics import evaluate_ranking

class PopularityRecommender:
    def fit(self, train, m=20):
        s = train.groupby("movieId").rating.agg(["mean", "count"])
        C = train.rating.mean()
        w = s["count"] / (s["count"] + m)
        s["score"] = w * s["mean"] + (1 - w) * C   # Bayesian weighted rating
        self.ranked = s.sort_values("score", ascending=False).index.tolist()
        return self

    def recommend(self, user_id, seen, k=10):
        return [i for i in self.ranked if i not in seen][:k]

def main():
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    test = pd.read_csv(PROCESSED / "test.csv")
    model = PopularityRecommender().fit(train)
    history = pd.concat([train, val])
    res = evaluate_ranking(model.recommend, history, test, K, REL_THRESHOLD)
    print(res)
    METRICS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"model": "Popularity", **res}]).to_csv(
        METRICS / "week1_popularity.csv", index=False)

if __name__ == "__main__":
    main()