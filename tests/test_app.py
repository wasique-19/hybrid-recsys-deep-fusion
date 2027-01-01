import pytest
from app.app import app, get_rec


@pytest.fixture(scope="module")
def client():
    app.config["TESTING"] = True
    return app.test_client()


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json["status"] == "ok"


def test_search_finds_a_known_movie(client):
    title = get_rec().movies.clean_title.iloc[0]
    r = client.get("/api/search", query_string={"q": title[:5]})
    assert r.status_code == 200 and len(r.json["results"]) > 0


def test_search_too_short(client):
    assert client.get("/api/search?q=a").status_code == 400


def test_user_recommendations_are_unseen_and_unique(client):
    r = client.get("/api/recommend/user/1")
    assert r.status_code == 200
    ids = [m["movieId"] for m in r.json["results"]]
    assert len(ids) == 10 and len(set(ids)) == 10
    assert not set(ids) & get_rec().seen[1]


def test_user_recommendations_are_deterministic(client):
    a = client.get("/api/recommend/user/5").json["results"]
    b = client.get("/api/recommend/user/5").json["results"]
    assert [m["movieId"] for m in a] == [m["movieId"] for m in b]


def test_unknown_user_and_bad_k(client):
    assert client.get("/api/recommend/user/999999").status_code == 404
    assert client.get("/api/recommend/user/1?k=0").status_code == 400
    assert client.get("/api/recommend/user/1?k=abc").status_code == 400


def test_new_user_cold_start(client):
    liked = [int(m) for m in get_rec().ids[:3]]
    r = client.post("/api/recommend/new", json={"liked": liked})
    assert r.status_code == 200 and r.json["mode"] == "cold-start"
    ids = [m["movieId"] for m in r.json["results"]]
    assert len(ids) == 10 and not set(ids) & set(liked)


def test_new_user_validation(client):
    assert client.post("/api/recommend/new", json={"liked": [1, 2]}).status_code == 400
    assert client.post("/api/recommend/new", json={"liked": "x"}).status_code == 400
    assert client.post("/api/recommend/new", json={"liked": [1, 2, 99999]}).status_code == 404
    assert client.post("/api/recommend/new", data="not json").status_code == 400


def test_similar_movies_exclude_itself(client):
    mid = int(get_rec().ids[0])
    r = client.get(f"/api/movie/{mid}")
    assert r.status_code == 200
    assert mid not in [m["movieId"] for m in r.json["similar"]]
    assert client.get("/api/movie/999999").status_code == 404


def test_predict_rating_range(client):
    mid = int(get_rec().ids[0])
    r = client.get(f"/api/predict?user_id=1&movie_id={mid}")
    assert r.status_code == 200 and 1 <= r.json["predicted_rating"] <= 5
    assert client.get("/api/predict?user_id=1").status_code == 400
    assert client.get("/api/predict?user_id=999999&movie_id=1").status_code == 404


def test_new_user_rated(client):
    ids = [int(m) for m in get_rec().ids[:3]]
    body = {"ratings": [{"movieId": ids[0], "rating": 5}, {"movieId": ids[1], "rating": 4},
                        {"movieId": ids[2], "rating": 2}]}
    r = client.post("/api/recommend/new-rated", json=body)
    assert r.status_code == 200 and r.json["mode"] in ("fold-in", "cold-start")
    got = [m["movieId"] for m in r.json["results"]]
    assert len(got) == 10 and not set(got) & set(ids)


def test_new_user_rated_validation(client):
    ids = [int(m) for m in get_rec().ids[:3]]
    low = {"ratings": [{"movieId": m, "rating": 2} for m in ids]}
    assert client.post("/api/recommend/new-rated", json=low).status_code == 400
    assert client.post("/api/recommend/new-rated",
                       json={"ratings": [{"movieId": ids[0], "rating": 5}]}).status_code == 400
    bad_star = {"ratings": [{"movieId": m, "rating": 9} for m in ids]}
    assert client.post("/api/recommend/new-rated", json=bad_star).status_code == 400
    unknown = {"ratings": [{"movieId": ids[0], "rating": 5}, {"movieId": ids[1], "rating": 5},
                           {"movieId": 99999, "rating": 5}]}
    assert client.post("/api/recommend/new-rated", json=unknown).status_code == 404


def test_cards_have_poster_fields(client):
    first = client.get("/api/popular").json["results"][0]
    assert "poster_url" in first and "overview" in first