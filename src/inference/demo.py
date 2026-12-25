import time
from src.inference.recommender import Recommender

t = time.perf_counter()
rec = Recommender()
print(f"models loaded in {time.perf_counter() - t:.1f}s | ranking model: {rec.cfg['ranking_model']}")

first = rec.movies.clean_title.iloc[0][:5]
print("\nsearch", repr(first), "->", [c["title"] for c in rec.search(first, 3)])

t = time.perf_counter()
top = rec.recommend_user(1, 10)
print(f"\nTop-10 for user 1 ({(time.perf_counter() - t) * 1000:.0f} ms)")
for c in top:
    print(f"  {c['title']} ({c['year']}) {c['genres']} score={c['score']}")

liked = [int(m) for m in rec.movies.movieId.iloc[:3]]
print("\nNew user who picked", [rec.card(m)["title"] for m in liked])
for c in rec.recommend_new_user(liked, 5):
    print("  ", c["title"], c["score"])
print("\npredicted rating user 1, first movie:", round(rec.predict_rating(1, int(rec.ids[0])), 2))