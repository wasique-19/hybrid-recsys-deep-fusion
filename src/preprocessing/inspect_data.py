from src.preprocessing.load_ml100k import load_raw

ratings, users, movies = load_raw()
print("ratings:", ratings.shape, "| users:", users.shape, "| movies:", movies.shape)
print(ratings.head(3))
print(users.head(3))
print(movies[["movieId", "title"]].head(3))
print("users in ratings:", ratings.userId.nunique(),
      "| movies in ratings:", ratings.movieId.nunique())