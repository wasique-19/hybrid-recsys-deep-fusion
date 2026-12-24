import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.config import PROCESSED, METRICS, K, REL_THRESHOLD
from src.evaluation.metrics import evaluate_ranking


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
        self.id2row = {m: i for i, m in enumerate(self.movies.movieId)}
        return self

    def similar(self, movie_id, k=10):
        row = self.id2row[movie_id]
        sims = cosine_similarity(self.X[row], self.X).ravel()
        sims[row] = -1
        top = np.argsort(-sims)[:k]
        out = self.movies.iloc[top][["movieId", "clean_title", "genres"]].copy()
        out["similarity"] = sims[top]
        return out

    def make_user_recommender(self, train, threshold=4.0):
        liked = (train[train.rating >= threshold]
                 .groupby("userId").movieId.apply(list).to_dict())

        def recommend(user_id, seen, k=10):
            rows = [self.id2row[m] for m in liked.get(user_id, [])
                    if m in self.id2row]
            if not rows:
                return []
            profile = np.asarray(self.X[rows].mean(axis=0))
            scores = cosine_similarity(profile, self.X).ravel()
            for m in seen:
                if m in self.id2row:
                    scores[self.id2row[m]] = -np.inf
            top = np.argsort(-scores)[:k]
            return self.movies.movieId.iloc[top].tolist()

        return recommend


def main():
    movies = pd.read_csv(PROCESSED / "movies_clean.csv")
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    test = pd.read_csv(PROCESSED / "test.csv")
    model = ContentRecommender().fit(movies)

    toy = movies[movies.clean_title.str.contains("Toy Story", na=False)].movieId.iloc[0]
    print(model.similar(toy, 5))

    fn = model.make_user_recommender(train, REL_THRESHOLD)
    res = evaluate_ranking(fn, pd.concat([train, val]), test, K, REL_THRESHOLD)
    print(res)
    METRICS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"model": "Content-TFIDF", **res}]).to_csv(
        METRICS / "week1_content.csv", index=False)


if __name__ == "__main__":
    main()