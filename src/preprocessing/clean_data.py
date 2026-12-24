import pandas as pd
from src.config import PROCESSED, SEED
from src.preprocessing.load_ml100k import load_raw, GENRES

def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    ratings, users, movies = load_raw()

    n0 = len(ratings)
    ratings = ratings.dropna(subset=["rating"])
    ratings = ratings.drop_duplicates(["userId", "movieId"], keep="last")
    ratings = ratings[ratings.movieId.isin(movies.movieId)]
    print(f"ratings: {n0} -> {len(ratings)}")

    movies["year"] = movies.title.str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
    movies["clean_title"] = movies.title.str.replace(
        r"\s*\(\d{4}\)\s*$", "", regex=True)
    movies["genres"] = movies.apply(
        lambda r: "|".join(g for g in GENRES[1:] if r[g] == 1), axis=1)
    movies["tags"] = ""   # ml-100k has no tags file
    movies = movies[["movieId", "title", "clean_title", "year", "genres", "tags"]]

    # per-user 80/10/10 split
    r = ratings.sample(frac=1, random_state=SEED)
    pos = r.groupby("userId").cumcount()
    n = r.groupby("userId").userId.transform("size")
    frac = pos / n
    train = r[frac < 0.8]
    val = r[(frac >= 0.8) & (frac < 0.9)]
    test = r[frac >= 0.9]

    movies.to_csv(PROCESSED / "movies_clean.csv", index=False)
    users.to_csv(PROCESSED / "users_clean.csv", index=False)
    train.to_csv(PROCESSED / "train.csv", index=False)
    val.to_csv(PROCESSED / "val.csv", index=False)
    test.to_csv(PROCESSED / "test.csv", index=False)
    print("train/val/test:", len(train), len(val), len(test))

if __name__ == "__main__":
    main()