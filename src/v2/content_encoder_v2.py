import sys
import numpy as np
import pandas as pd
from src.config import PROCESSED, MODELS
from src.v2.fetch_tmdb import META


def main():
    force = "--force" in sys.argv
    movies = pd.read_csv(PROCESSED / "movies_clean.csv")
    for c in ["clean_title", "genres"]:
        movies[c] = movies[c].astype("string").fillna("").astype(str)
    if not META.exists():
        raise SystemExit("movies_meta.csv not found. Run  python -m src.v2.fetch_tmdb  first.")
    meta = pd.read_csv(META)
    if "fetched" in meta.columns and meta.fetched.mean() < 0.98 and not force:
        raise SystemExit(f"TMDB download is incomplete ({int(meta.fetched.sum())}/{len(meta)} "
                         "movies). Run  python -m src.v2.fetch_tmdb  again until it says "
                         "fetched 1682/1682, then run this script.")
    meta["overview"] = meta.overview.astype("string").fillna("").astype(str)
    movies = movies.merge(meta[["movieId", "overview"]], on="movieId", how="left")
    movies["overview"] = movies.overview.fillna("")

    texts = [f"{t}. Genres: {g.replace('|', ', ') if g else 'unknown'}. {o[:600]}".strip()
             for t, g, o in zip(movies.clean_title, movies.genres, movies.overview)]
    from sentence_transformers import SentenceTransformer
    print("movies with a plot:", int((movies.overview.str.len() > 0).sum()), "of", len(movies))

    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    emb = enc.encode(texts, batch_size=64, show_progress_bar=True,
                     normalize_embeddings=True).astype("float32")
    MODELS.mkdir(exist_ok=True)
    np.save(MODELS / "content_embeddings_v2.npy", emb)
    print("saved:", emb.shape)

    old = np.load(MODELS / "content_embeddings.npy")
    row = movies.index[movies.clean_title.str.contains("Toy Story", na=False)][0]
    for label, e in [("v1 (title+genres)", old), ("v2 (title+genres+plot)", emb)]:
        s = e @ e[row]
        s[row] = -1
        print(f"\nNearest to Toy Story with {label}:")
        for j in np.argsort(-s)[:5]:
            print(f"  {movies.clean_title[j]:<40} {s[j]:.3f}")


if __name__ == "__main__":
    main()