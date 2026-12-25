import numpy as np
import pandas as pd
from src.config import PROCESSED, MODELS


def main():
    from sentence_transformers import SentenceTransformer
    movies = pd.read_csv(PROCESSED / "movies_clean.csv")
    for c in ["clean_title", "genres"]:
        movies[c] = movies[c].astype("string").fillna("").astype(str)
    texts = [f"{t}. Genres: {g.replace('|', ', ') if g else 'unknown'}."
             for t, g in zip(movies.clean_title, movies.genres)]

    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    emb = enc.encode(texts, batch_size=64, show_progress_bar=True,
                     normalize_embeddings=True).astype("float32")
    MODELS.mkdir(exist_ok=True)
    np.save(MODELS / "content_embeddings.npy", emb)
    print("saved:", emb.shape)            # expected (1682, 384)

    # sanity check: nearest neighbours of Toy Story
    row = movies.index[movies.clean_title.str.contains("Toy Story", na=False)][0]
    sims = emb @ emb[row]
    sims[row] = -1
    for j in np.argsort(-sims)[:5]:
        print(f"{movies.clean_title[j]:<40} {movies.genres[j]:<30} {sims[j]:.3f}")


if __name__ == "__main__":
    main()