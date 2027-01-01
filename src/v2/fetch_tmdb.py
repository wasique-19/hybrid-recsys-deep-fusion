import difflib
import json
import os
import re
import sys
import time
import urllib.parse
import pandas as pd
import requests
from src.config import PROCESSED, METRICS

API = "https://api.themoviedb.org/3/search/movie"
CACHE = PROCESSED / "tmdb_cache.json"
META = PROCESSED / "movies_meta.csv"
_ARTICLE = re.compile(r"^(.*), (The|A|An|La|Le|Les|Il|Lo|El|Das|Der|Die|L')$")
MAX_IN_A_ROW = 8          # stop after this many network failures in a row
DELAY = 0.25              # seconds between requests (gentle on your network and on TMDB)
_SESSION = None


def scrub(text):
    """Never print the API key (requests error messages contain the full URL)."""
    return re.sub(r"api_key=[^&\s\']+", "api_key=***", str(text))


def fix_article(t):
    """'Usual Suspects, The' -> 'The Usual Suspects'"""
    m = _ARTICLE.match(t)
    if not m:
        return t
    art = m.group(2)
    return f"{art}{m.group(1)}" if art.endswith("'") else f"{art} {m.group(1)}"


def title_variants(clean_title):
    """Main title first, then any alternative titles written in parentheses,
    e.g. 'Seven (Se7en)' -> ['Seven', 'Se7en']."""
    main = fix_article(re.sub(r"\s*\(.*?\)", "", clean_title).strip())
    alts = [fix_article(a.strip()) for a in re.findall(r"\((.*?)\)", clean_title) if a.strip()]
    return [main] + [a for a in alts if a.lower() != main.lower()]


def search_title(clean_title):
    return title_variants(clean_title)[0]


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def pick_result(results, query, year):
    """Best TMDB hit: release year within 1 of the MovieLens year and a similar title."""
    best, best_score, q = None, 0.0, norm(query)
    for r in results:
        rd = (r.get("release_date") or "")[:4]
        if year and not (rd.isdigit() and abs(int(rd) - year) <= 1):
            continue
        sim = max(difflib.SequenceMatcher(None, q, norm(r.get(k) or "")).ratio()
                  for k in ("title", "original_title"))
        score = sim + 0.001 * min(r.get("popularity", 0) or 0, 100)
        if sim >= 0.5 and score > best_score:
            best, best_score = r, score
    return best


def fetch_json(url, retries=6):
    """GET with ONE reused connection (keep-alive). Retries on network errors and rate limits."""
    global _SESSION
    for attempt in range(retries):
        try:
            if _SESSION is None:
                _SESSION = requests.Session()
                _SESSION.headers.update({"User-Agent": "recsys-student-project"})
            r = _SESSION.get(url, timeout=20)
            if r.status_code == 401:
                sys.exit("TMDB rejected the API key (401). Check TMDB_API_KEY.")
            if r.status_code == 429 or r.status_code >= 500:   # busy: wait and retry
                time.sleep(2 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            _SESSION = None                      # drop the broken connection, open a new one
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("TMDB kept answering 'busy' (429/5xx); try again later")


def search(key, query, year=None):
    url = f"{API}?api_key={key}&query={urllib.parse.quote(query)}&include_adult=false"
    if year:
        url += f"&year={year}"
    out = fetch_json(url).get("results", [])
    time.sleep(DELAY)
    return out


def find_match(key, variants, year):
    """Try every title variant, first without and then with the release year."""
    for q in variants:
        hit = pick_result(search(key, q), q, year)
        if hit:
            return hit
        if year:
            hit = pick_result(search(key, q, year), q, year)
            if hit:
                return hit
    return None


def main():
    key = os.environ.get("TMDB_API_KEY")
    if not key:
        sys.exit("Set your key first (PowerShell):  $env:TMDB_API_KEY='your_key_here'")
    movies = pd.read_csv(PROCESSED / "movies_clean.csv")
    movies["clean_title"] = movies.clean_title.astype("string").fillna("").astype(str)
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo = [r for r in movies.itertuples() if str(r.movieId) not in cache]
    print(f"{len(movies)} movies | {len(cache)} already cached | {len(todo)} to fetch")

    in_a_row = 0
    for n, r in enumerate(todo, 1):
        variants = title_variants(r.clean_title)
        year = None if pd.isna(r.year) else int(r.year)
        try:
            hit = find_match(key, variants, year)
        except Exception as e:                      # network problem: skip, do not cache
            in_a_row += 1
            print(f"  skipped movie {r.movieId} ({variants[0]}): {type(e).__name__}: {scrub(e)[:300]}")
            if in_a_row >= MAX_IN_A_ROW:
                print(f"\n{MAX_IN_A_ROW} failures in a row: your internet looks unstable. "
                      "Fix it (try a mobile hotspot) and run again: finished movies are cached.")
                break
            time.sleep(3)
            continue
        in_a_row = 0
        cache[str(r.movieId)] = (
            {"matched": True, "tmdb_id": hit["id"], "tmdb_title": hit.get("title", ""),
             "overview": hit.get("overview") or "", "poster_path": hit.get("poster_path") or ""}
            if hit else {"matched": False})
        if n % 100 == 0:
            CACHE.write_text(json.dumps(cache))
            print(f"  {n}/{len(todo)} done")
        time.sleep(DELAY)
    CACHE.write_text(json.dumps(cache))

    rows = []
    for m in movies.movieId:
        c = cache.get(str(m))
        c = c if c is not None else {}
        rows.append({"movieId": m, "fetched": str(m) in cache,
                     "matched": c.get("matched", False),
                     "tmdb_id": c.get("tmdb_id", ""), "tmdb_title": c.get("tmdb_title", ""),
                     "overview": c.get("overview", ""), "poster_path": c.get("poster_path", "")})
    meta = pd.DataFrame(rows)
    meta.to_csv(META, index=False)
    fetched, ok = int(meta.fetched.sum()), int(meta.matched.sum())
    print(f"\nfetched {fetched}/{len(meta)} | matched {ok} ({ok / max(fetched, 1):.1%} of fetched) | "
          f"with plot {(meta.overview.astype(str).str.len() > 0).sum()} | "
          f"with poster {(meta.poster_path.astype(str).str.len() > 0).sum()}")
    if fetched < len(meta):
        print(f"NOT DONE: {len(meta) - fetched} movies were never fetched. Run this script again.")
    METRICS.mkdir(parents=True, exist_ok=True)
    un = movies[movies.movieId.isin(meta[meta.fetched & ~meta.matched].movieId)][["movieId", "title"]]
    un.to_csv(METRICS / "tmdb_unmatched.csv", index=False)
    print(f"{len(un)} fetched movies had no TMDB match (reports/metrics/tmdb_unmatched.csv). First 10:")
    print(un.head(10).to_string(index=False))


if __name__ == "__main__":
    main()