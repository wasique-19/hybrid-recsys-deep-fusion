import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.config import PROCESSED, METRICS, K, REL_THRESHOLD
from src.evaluation.metrics import evaluate_ranking, evaluate_rating


class ContentRecommender:
    def fit(self, movies):
        self.movies = movies.reset_index(drop=True).copy()
        # empty cells come back from CSV as NaN, so convert them to ""
        for c in ["clean_title", "genres", "tags"]:
            self.movies[c] = self.movies[c].astype("string").fillna("").astype(str)
        text = (self.movies.genres.str.replace("|", " ", regex=False)
                .str.replace("-", "", regex=False)
                + " " + self.movies.tags)
        self.X = TfidfVectorizer(stop_words="english").fit_transform(text)
        self.S = cosine_similarity(self.X)          # item-item similarity
        self.all_ids = self.movies.movieId.values
        self.id2row = {m: i for i, m in enumerate(self.all_ids)}
        return self

    def fit_users(self, train, threshold=4.0):
        """Build user profiles from TRAIN ratings only."""
        self.global_mean = float(train.rating.mean())
        self.user_mean = train.groupby("userId").rating.mean().to_dict()
        self.liked_rows, self.hist = {}, {}
        for u, g in train.groupby("userId"):
            g = g[g.movieId.isin(self.id2row)]
            rows = np.array([self.id2row[m] for m in g.movieId])
            self.hist[u] = (rows, g.rating.values.astype(float))
            self.liked_rows[u] = rows[g.rating.values >= threshold]
        return self

    def similar(self, movie_id, k=10):
        row = self.id2row[movie_id]
        sims = self.S[row].copy()
        sims[row] = -1
        top = np.argsort(-sims)[:k]
        out = self.movies.iloc[top][["movieId", "clean_title", "genres"]].copy()
        out["similarity"] = sims[top]
        return out

    def score_items(self, user_id, item_ids):
        """Profile-similarity score for each id in item_ids (NaN if unknown)."""
        out = np.full(len(item_ids), np.nan)
        rows = self.liked_rows.get(user_id)
        if rows is None or len(rows) == 0:
            return out
        profile = np.asarray(self.X[rows].mean(axis=0))
        all_scores = cosine_similarity(profile, self.X).ravel()
        idx = np.array([self.id2row.get(m, -1) for m in item_ids])
        ok = idx >= 0
        out[ok] = all_scores[idx[ok]]
        return out

    def recommend(self, user_id, seen, k=10):
        s = self.score_items(user_id, self.all_ids)
        if np.isnan(s).all():
            return []
        s = np.nan_to_num(s, nan=-np.inf)
        s[np.isin(self.all_ids, list(seen))] = -np.inf
        return self.all_ids[np.argsort(-s)[:k]].tolist()

    def predict(self, user_id, item_id, k=20):
        mu = self.user_mean.get(user_id, self.global_mean)
        r = self.id2row.get(item_id)
        h = self.hist.get(user_id)
        if r is None or h is None:
            return float(mu)
        rows, rats = h
        sims = self.S[r, rows]
        top = np.argsort(-sims)[:k]
        s = sims[top]
        if s.sum() <= 0:
            return float(mu)
        return float(np.clip(mu + (s * (rats[top] - mu)).sum() / s.sum(), 1, 5))


def main():
    movies = pd.read_csv(PROCESSED / "movies_clean.csv")
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    model = ContentRecommender().fit(movies).fit_users(train, REL_THRESHOLD)

    toy = movies[movies.clean_title.str.contains("Toy Story", na=False)].movieId.iloc[0]
    print(model.similar(toy, 5))

    # development uses the VALIDATION set; test is only used on Day 10
    print(evaluate_ranking(model.recommend, train, val, K, REL_THRESHOLD))
    print(evaluate_rating(model.predict, val))


if __name__ == "__main__":
    main()