import json
import re
import numpy as np
import pandas as pd
import torch
from src.config import PROCESSED, MODELS
from src.training.data import build_index, load_content_matrix
from src.training.registry import build_model
from src.v2.foldin import fold_in

CONFIG_PATH = MODELS / "app_config.json"
DEFAULT_CONFIG = {
    "ranking_arch": "fusion_attention", "ranking_model": "fusion_attention_seed42.pt",
    "rating_arch": "fusion_attention", "rating_model": "fusion_attention_seed42.pt",
}
_ARTICLE = re.compile(r"^(.*), (The|A|An)$")
POSTER_BASE = "https://image.tmdb.org/t/p/w342"


def display_title(title):
    """MovieLens stores 'Usual Suspects, The'; show it as 'The Usual Suspects'."""
    m = _ARTICLE.match(title)
    return f"{m.group(2)} {m.group(1)}" if m else title


class Recommender:
    """Loads the SAVED models once and answers all app requests (no training here)."""

    def __init__(self):
        cfg = dict(DEFAULT_CONFIG)
        if CONFIG_PATH.exists():
            cfg.update(json.loads(CONFIG_PATH.read_text()))
        self.cfg = cfg

        movies = pd.read_csv(PROCESSED / "movies_clean.csv")
        for c in ["clean_title", "genres"]:
            movies[c] = movies[c].astype("string").fillna("").astype(str)
        self.movies = movies
        self.ids = movies.movieId.values
        self.row = {m: i for i, m in enumerate(self.ids)}

        # optional TMDB metadata (plots and posters), created on Day 31
        self.meta = {}
        meta_path = PROCESSED / "movies_meta.csv"
        if meta_path.exists():
            meta = pd.read_csv(meta_path)
            for c in ["overview", "poster_path"]:
                meta[c] = meta[c].astype("string").fillna("").astype(str)
            self.meta = {int(r.movieId): (r.poster_path, r.overview) for r in meta.itertuples()}
        self.has_posters = any(p for p, _ in self.meta.values())

        parts = [pd.read_csv(PROCESSED / f"{s}.csv") for s in ["train", "val", "test"]]
        train = parts[0]
        self.seen = (pd.concat(parts).groupby("userId").movieId
                     .apply(set).to_dict())           # everything a known user has rated
        self.mu = float(train.rating.mean())
        stats = train.groupby("movieId").rating.agg(["mean", "count"])
        w = stats["count"] / (stats["count"] + 20)
        stats["score"] = w * stats["mean"] + (1 - w) * self.mu
        self.pop_count = stats["count"].to_dict()
        self.pop_order = stats.sort_values("score", ascending=False).index.tolist()

        self.u2i, self.i2i = build_index()
        self.content = load_content_matrix()
        self.cnorm = self.content / np.maximum(
            np.linalg.norm(self.content, axis=1, keepdims=True), 1e-9)
        self.item_idx = torch.tensor([self.i2i[m] for m in self.ids], dtype=torch.long)

        self.rank_model = self._load(cfg["ranking_arch"], cfg["ranking_model"])
        same = (cfg["ranking_arch"], cfg["ranking_model"]) == (cfg["rating_arch"], cfg["rating_model"])
        self.rate_model = self.rank_model if same else self._load(cfg["rating_arch"], cfg["rating_model"])
        self.ranking_is_rating = not cfg["ranking_model"].startswith("bpr_")

        # optional week-6 model: exported user/item vectors of the v2 hybrid (BPR-trained)
        self.v2 = None
        export = cfg.get("v2_export")
        if export and (MODELS / export).exists():
            z = np.load(MODELS / export)
            U, I, b = (torch.tensor(z[k]) for k in ("U", "I", "b"))
            self.v2 = {"I": I, "b": b, "scores": (U @ I.T + b).numpy()}
            tag = cfg.get("v2_model_tag", "")
            self.v2_label = ("hybrid collaborative + content model" if tag.startswith("hybrid")
                             else "LightGCN model" if tag.startswith("lightgcn")
                             else "matrix-factorisation model (BPR)")

    def _load(self, arch, fname):
        path = MODELS / fname
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}. Train it first.")
        model = build_model(arch, len(self.u2i), len(self.i2i), self.content, self.mu)
        model.load_state_dict(torch.load(path))
        return model.eval()

    # ---------- helpers ----------
    def card(self, movie_id, score=None, reason=""):
        r = self.movies.iloc[self.row[movie_id]]
        year = None if pd.isna(r.year) else int(r.year)
        poster, overview = self.meta.get(int(movie_id), ("", ""))
        return {"movieId": int(movie_id), "title": display_title(r.clean_title), "year": year,
                "genres": [g for g in r.genres.split("|") if g],
                "score": None if score is None else round(float(score), 3),
                "reason": reason,
                "poster_url": f"{POSTER_BASE}{poster}" if poster else None,
                "overview": (overview[:240] + "...") if len(overview) > 240 else overview}

    def has_user(self, user_id):
        return user_id in self.u2i

    def has_movie(self, movie_id):
        return movie_id in self.row

    # ---------- features ----------
    def search(self, q, limit=10):
        q = q.strip().lower()
        if not q:
            return []
        t = self.movies.clean_title.str.lower()
        hit = self.movies[t.str.contains(q, regex=False)].copy()
        hit["starts"] = t[hit.index].str.startswith(q)
        hit["pop"] = hit.movieId.map(self.pop_count).fillna(0)
        hit = hit.sort_values(["starts", "pop"], ascending=False).head(limit)
        return [self.card(m) for m in hit.movieId]

    def popular(self, k=10):
        return [self.card(m, reason="Popular with MovieLens users (not personalized)")
                for m in self.pop_order[:k]]

    def similar_movies(self, movie_id, k=10):
        """ITEM SIMILARITY (not personalized): cosine similarity of MiniLM content vectors."""
        row = self.row[movie_id]
        sims = self.cnorm @ self.cnorm[row]
        sims[row] = -1
        top = np.argsort(-sims)[:k]
        return [self.card(self.ids[j], sims[j],
                          "Similar title and genres (content similarity)") for j in top]

    @torch.no_grad()
    def _scores(self, model, user_id):
        u = torch.full_like(self.item_idx, self.u2i[user_id])
        return model(u, self.item_idx).numpy()

    def recommend_user(self, user_id, k=10):
        """PERSONALIZED: ranks unseen movies for a known MovieLens user with the trained model."""
        if self.v2 is not None:
            s = self.v2["scores"][self.u2i[user_id]].copy()
            what, show_score = f"{self.v2_label}, ranking score", False
        else:
            s = self._scores(self.rank_model, user_id).copy()
            what = "predicted rating" if self.ranking_is_rating else "ranking score"
            show_score = self.ranking_is_rating
        s[np.isin(self.ids, list(self.seen.get(user_id, ())))] = -np.inf
        top = np.argsort(-s)[:k]
        return [self.card(self.ids[j], np.clip(s[j], 1, 5) if show_score else None,
                          f"Personalized for user {user_id} ({what} from the trained model)")
                for j in top]

    def predict_rating(self, user_id, movie_id):
        s = self._scores(self.rate_model, user_id)
        return float(np.clip(s[self.row[movie_id]], 1, 5))

    def recommend_new_user(self, liked_ids, k=10):
        """COLD-START (no history): average the content vectors of movies the visitor picked.
        This is content similarity to the picks - NOT learned from the visitor's ratings."""
        rows = [self.row[m] for m in liked_ids]
        profile = self.cnorm[rows].mean(axis=0)
        sims = self.cnorm @ profile
        sims[rows] = -np.inf
        top = np.argsort(-sims)[:k]
        return [self.card(self.ids[j], sims[j],
                          "Matches the movies you picked (content-based cold-start)")
                for j in top]

    def recommend_new_rated(self, ratings, k=10):
        """NEW USER WITH A FEW RATINGS [(movieId, stars), ...]. If the v2 model is exported,
        learn a vector for this visitor from the movies they liked (fold-in); otherwise fall
        back to content similarity. Needs at least one rating of 4 or 5."""
        rated = [self.row[m] for m, _ in ratings]
        liked = [self.row[m] for m, r in ratings if r >= 4]
        if self.v2 is not None:
            s = fold_in(self.v2["I"], self.v2["b"], liked, rated)
            top = np.argsort(-s)[:k]
            return "fold-in", [self.card(self.ids[j], None,
                                         f"Learned from your ratings (fold-in on the {self.v2_label})")
                               for j in top]
        return "cold-start", self.recommend_new_user([m for m, r in ratings if r >= 4], k)