import pandas as pd
from src.config import RAW

GENRES = ["unknown", "Action", "Adventure", "Animation", "Children's",
          "Comedy", "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir",
          "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller",
          "War", "Western"]

def load_raw():
    ratings = pd.read_csv(RAW / "u.data", sep="\t",
                          names=["userId", "movieId", "rating", "timestamp"])
    users = pd.read_csv(RAW / "u.user", sep="|",
                        names=["userId", "age", "gender", "occupation", "zip"])
    movies = pd.read_csv(
        RAW / "u.item", sep="|", encoding="latin-1", header=None,
        names=["movieId", "title", "release_date", "video_release_date",
               "imdb_url"] + GENRES)
    return ratings, users, movies