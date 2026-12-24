import pandas as pd
import matplotlib.pyplot as plt
from src.config import PROCESSED, FIGURES

FIGURES.mkdir(parents=True, exist_ok=True)
tr = pd.read_csv(PROCESSED / "train.csv")
movies = pd.read_csv(PROCESSED / "movies_clean.csv")

n_u, n_i = tr.userId.nunique(), tr.movieId.nunique()
sparsity = 1 - len(tr) / (n_u * n_i)
print(f"users={n_u} items={n_i} ratings={len(tr)} sparsity={sparsity:.4f}")

def save(name):
    plt.tight_layout(); plt.savefig(FIGURES / name, dpi=150); plt.close()

tr.rating.value_counts().sort_index().plot(kind="bar")
plt.title("Rating distribution"); save("rating_dist.png")

tr.groupby("userId").size().plot(kind="hist", bins=50, logy=True)
plt.title("Ratings per user"); save("user_activity.png")

tr.groupby("movieId").size().plot(kind="hist", bins=50, logy=True)
plt.title("Ratings per movie (long tail)"); save("item_popularity.png")

movies.genres.str.split("|").explode().value_counts().head(15).plot(kind="barh")
plt.title("Top genres"); save("genres.png")
print("Figures saved in reports/figures")