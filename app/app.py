from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException
from src.inference.recommender import Recommender

app = Flask(__name__)
_REC = None


def get_rec():
    """Load the saved models once (first request), never retrain."""
    global _REC
    if _REC is None:
        _REC = Recommender()
    return _REC


def err(message, code):
    return jsonify({"error": message}), code


def get_k(default=10):
    try:
        k = int(request.args.get("k", default))
    except ValueError:
        return None
    return k if 1 <= k <= 20 else None


@app.errorhandler(Exception)
def handle_error(e):
    if isinstance(e, HTTPException):
        return err(e.description, e.code)
    app.logger.exception("Unhandled error")
    if isinstance(e, FileNotFoundError):
        return err(str(e), 503)
    return err("Something went wrong on the server.", 500)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    rec = get_rec()
    return jsonify({"status": "ok", "users": len(rec.u2i), "movies": len(rec.ids),
                    "ranking_model": rec.cfg["ranking_model"],
                    "rating_model": rec.cfg["rating_model"]})


@app.get("/api/search")
def search():
    q = request.args.get("q", "").strip()
    if len(q) < 2:
        return err("Type at least 2 characters to search.", 400)
    return jsonify({"results": get_rec().search(q, 10)})


@app.get("/api/popular")
def popular():
    return jsonify({"mode": "popular", "results": get_rec().popular(10)})


@app.get("/api/movie/<int:movie_id>")
def movie(movie_id):
    rec = get_rec()
    if not rec.has_movie(movie_id):
        return err(f"Movie {movie_id} not found.", 404)
    return jsonify({"movie": rec.card(movie_id), "mode": "item-similarity",
                    "note": "Similar movies by content. Not personalized.",
                    "similar": rec.similar_movies(movie_id, 10)})


@app.get("/api/recommend/user/<int:user_id>")
def recommend_user(user_id):
    rec = get_rec()
    k = get_k()
    if k is None:
        return err("k must be a whole number between 1 and 20.", 400)
    if not rec.has_user(user_id):
        return err(f"User {user_id} not found. Valid MovieLens users are 1 to {len(rec.u2i)}.", 404)
    return jsonify({"mode": "personalized",
                    "note": f"Personalized Top-{k} for MovieLens user {user_id} from the trained fusion model.",
                    "results": rec.recommend_user(user_id, k)})


@app.post("/api/recommend/new")
def recommend_new():
    rec = get_rec()
    body = request.get_json(silent=True) or {}
    liked = body.get("liked")
    if not isinstance(liked, list) or not all(isinstance(m, int) for m in liked):
        return err("Send JSON like {\"liked\": [movieId, ...]}.", 400)
    liked = list(dict.fromkeys(liked))
    if not 3 <= len(liked) <= 20:
        return err("Pick between 3 and 20 movies you like.", 400)
    bad = [m for m in liked if not rec.has_movie(m)]
    if bad:
        return err(f"Unknown movie ids: {bad}", 404)
    return jsonify({"mode": "cold-start",
                    "note": "New-user cold start: matched to the content of the movies you picked. "
                            "The model has no rating history for you, so this is not personalized by it.",
                    "results": rec.recommend_new_user(liked, 10)})


@app.get("/api/predict")
def predict():
    rec = get_rec()
    try:
        user_id = int(request.args["user_id"])
        movie_id = int(request.args["movie_id"])
    except (KeyError, ValueError):
        return err("Give whole numbers user_id and movie_id.", 400)
    if not rec.has_user(user_id):
        return err(f"User {user_id} not found.", 404)
    if not rec.has_movie(movie_id):
        return err(f"Movie {movie_id} not found.", 404)
    return jsonify({"user_id": user_id, "movie": rec.card(movie_id),
                    "predicted_rating": round(rec.predict_rating(user_id, movie_id), 2)})


if __name__ == "__main__":
    app.run(debug=False, port=5000)