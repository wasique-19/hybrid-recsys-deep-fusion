# Hybrid Collaborative-Content Recommender with Deep Embedding Fusion

**B.Tech final-year project** (KCC Institute of Technology and Management, Greater Noida; Dr A P J Abdul Kalam Technical University, session 2026-27), extended after submission with a second version (`v2`).

> *A Hybrid Collaborative-Content Filtering Framework for Personalized Recommendation Systems Using Deep Embedding Fusion*

**Team:** Wasique Khan, Nitish Kumar, Nitin Singh, Suraj Yadav  **Guide:** Dr. K P Singh

The project asks a simple question: *does fusing a collaborative embedding and a text (content) embedding inside one network, with a learned attention layer, beat the usual score-level hybrids and simpler models?* We built the framework, compared it fairly against many baselines on MovieLens 100K, and report the results as they came out, including the ones that did not go our way.

| Version | Where | What it is |
|---|---|---|
| Submitted project | tag `v1.0-college-submission` (branch `main`) | Weeks 1-5: baselines, NCF + MiniLM + attention fusion, ablation, sparsity, cold start, Flask app |
| Extension | branch `v2`, tag `v2.0` | Week 6: tuned BPR-MF, LightGCN, two-tower hybrid, TMDB plots and posters, new-user fold-in, upgraded app |

---

## Main findings

All numbers are on the **test set** of MovieLens 100K. Deep models are mean ± std over 3 seeds (42, 43, 44). Ranking uses NDCG@10 with K = 10 and relevant = rating >= 4.

**1. Rating prediction (RMSE, lower is better)**

| Model | RMSE |
|---|---|
| Bias baseline | 0.9478 |
| Item-kNN CF | 0.9411 |
| MF | 0.9319 ± 0.0040 |
| NCF | 0.9263 ± 0.0029 |
| Content-only deep (MiniLM) | 0.9212 ± 0.0096 |
| NCF + MiniLM + attention fusion | 0.9307 ± 0.0009 |

Neural models beat the classical baselines, but attention fusion did not beat its own branches. A paired test of squared errors shows no significant difference to item-kNN (p = 0.32) or MF (p = 0.28).

**2. Fusion layer ablation** (same branches, hyperparameters and seeds): attention 0.9307, concatenation 0.9288, fixed average 0.9304, gated 0.9298 RMSE. All four are within 0.002, so the fusion layer made no measurable accuracy difference. Attention cost about 23% more training time than a fixed average.

**3. Top-10 ranking (NDCG@10, higher is better)**

| Model | NDCG@10 |
|---|---|
| Popularity | 0.0601 |
| Item-kNN CF | 0.1912 |
| Fusion trained with MSE (rating loss) | 0.0282 ± 0.0098 |
| Fusion trained with BPR (ranking loss) | 0.1221 ± 0.0016 |
| BPR-MF, untuned (Week 4) | 0.2352 ± 0.0026 |
| **BPR-MF, tuned (v2)** | **0.2863 ± 0.0087** |
| LightGCN, tuned (v2) | 0.2839 ± 0.0046 |
| v2 hybrid (MF + content), average fusion, title+genres | 0.2513 ± 0.0039 |
| v2 hybrid, attention fusion, title+genres | 0.2367 ± 0.0035 |
| v2 hybrid, average fusion, with plot summaries | 0.2409 ± 0.0079 |
| v2 hybrid, attention fusion, with plot summaries | 0.2283 ± 0.0076 |

A ranking loss (BPR) improved fusion about 4 times over MSE training. With proper tuning, plain BPR-MF and LightGCN are the best and roughly equal (about 50% above item-kNN). Adding content made warm-user ranking worse, and TMDB plot summaries did not help.

**4. Sparsity** (keeping 100% down to 10% of training ratings; one seed for neural models): from 100% to 10% data, RMSE rose by 0.284 for item-kNN, 0.142 for MF, 0.127 for the content-only network, 0.102 for fusion and 0.098 for NCF. Neural embedding models are more robust than item-kNN and MF; fusion is not more robust than its own branches.

**5. New items (cold start, ranked among 115 unseen movies)**

| Model | NDCG@10 |
|---|---|
| ID-embedding model only (no information, all scores tie) | 0.1231 |
| Content TF-IDF | 0.1498 |
| Week 3 fusion (MSE) | 0.188 |
| **Content tower, title + genres (v2)** | **0.2160 ± 0.0073** |
| Content tower, with plot summaries | 0.1842 ± 0.0074 |
| Attention fusion, title + genres / with plots | 0.1514 ± 0.0279 / 0.1913 ± 0.0059 |

Content helps for new items, but a simple title+genre tower did best; plot summaries and attention did not help.

**6. New users** (94 users the models never saw, NDCG@10 after giving n ratings)

| Method | 3 ratings | 5 ratings | 10 ratings |
|---|---|---|---|
| Popularity | 0.211 | 0.210 | 0.196 |
| Content profile | 0.072 | 0.059 | 0.042 |
| **Fold-in with tuned MF** | **0.366** | **0.409** | **0.441** |

Learning a taste vector from a few ratings (fold-in) roughly doubles popularity at 5 ratings. Compare methods within a column only, because the evaluation set changes with n.

**7. Attention weights** were reproducible across seeds for a given content encoding, but their direction flipped with the content (content weight rose with item popularity for title+genre text and fell with it for plot text). They are not a reliable explanation of "trust".

**Honest summary:** learned embeddings improve rating accuracy and sparsity robustness; a ranking loss and tuning matter more than the fusion design; content is valuable for new items; attention fusion gave no measurable benefit over simpler choices on this small dataset. Full tables are in `reports/metrics/`.

---

## Quick start (demo)

Windows PowerShell, from the project root:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Download **MovieLens 100K** from https://grouplens.org/datasets/movielens/100k/ and extract it to `data/raw/ml-100k/` (the folder must contain `u.data`). The dataset is not in this repository. If the download fails with a certificate error, try another network.

Weights (`models/*.pt`), data and the TMDB cache are not stored in the repo. Create them with the commands in "Reproduce the experiments", then start the app:

```
python -m app.app
```

Open http://127.0.0.1:5000. Run the tests with `python -m pytest -q tests` (13 tests).

## The web app

| Tab | What it does | Honest label |
|---|---|---|
| Existing user | Top-10 for a MovieLens user (1-943) from the trained model; already-rated movies are hidden | Personalized |
| New user | Rate 3-20 movies (at least one 4-5 stars); the model learns a taste vector for you (fold-in) | Learned from your ratings |
| Explore a movie | Similar movies by MiniLM content similarity, and a predicted rating for a chosen user | Similar movies are not personalized |

Without the optional `v2` export the New-user tab falls back to content similarity to the movies you liked, and says so. Posters and plots come from TMDB (see below); if a poster cannot load, a colored tile is shown.

API: `GET /api/health`, `/api/search?q=`, `/api/popular`, `/api/movie/<id>`, `/api/recommend/user/<id>`, `/api/predict?user_id=&movie_id=`, `POST /api/recommend/new`, `POST /api/recommend/new-rated`. Inputs are validated and errors return clear JSON messages.

`models/app_config.json` chooses the models the app loads. For the v2 app:

```
python -m src.v2.export_app_model --tag mf
```

---

## Method in short

- **Collaborative branch:** user and item embeddings -> small MLP (Neural Collaborative Filtering) -> 32-d vector.
- **Content branch:** `all-MiniLM-L6-v2` (frozen, 384-d, runs on CPU) on "title + genres" (v2 also tried plot summaries) -> trained projection -> 32-d vector.
- **Attention fusion:** `e_k = v^T tanh(W h_k + b)`, `alpha = softmax(e)`, `z = alpha_cf h_cf + alpha_ct h_ct`, then fully connected layers. Alternatives compared: concatenation, fixed average, gated.
- **Losses:** MSE for ratings; BPR (liked movie vs random unseen movie) for ranking.
- **v2 models:** tuned BPR-MF, LightGCN (graph collaborative filtering), and a two-tower hybrid whose item vector fuses a collaborative vector with a content vector. New users are handled by fold-in (fit a user vector with item vectors frozen).

## Evaluation protocol

- MovieLens 100K: 100,000 ratings, 943 users, 1,682 movies. Per-user random split 80/10/10 (seed 42): train 80,367, validation 10,037, test 9,596.
- Relevant = rating >= 4; K = 10; candidates = movies not rated in train or validation; 891 test users with at least one relevant movie.
- **No leakage:** everything is fitted on the training split. Hyperparameters and early stopping use the validation split only. The test split gives the reported numbers.
- 3 seeds (42, 43, 44) for the main results; paired Wilcoxon tests on per-user NDCG and per-rating squared error.
- Cold start: 10% of users (94) or 10% of items with at least 10 ratings (115) are removed from training and validation; neural models give cold entities the average embedding. Cold items are never sampled as BPR negatives.
- Also measured: training time, parameters, model size, inference time.

---

## Reproduce the experiments

**Main project (v1)**

```
python -m src.preprocessing.clean_data
python -m src.preprocessing.eda
python -m src.evaluation.run_baselines
python -m src.embeddings.content_encoder
python -m src.training.tune_fusion
python -m src.training.train_all
python -m src.evaluation.evaluate_deep
python -m src.training.train_all --models fusion_concat fusion_average fusion_gated
python -m src.evaluation.evaluate_deep --models fusion_attention fusion_concat fusion_average fusion_gated --out ablation_results.csv
python -m src.training.train_bpr
python -m src.evaluation.sparsity
python -m src.evaluation.cold_start
python -m src.evaluation.significance
python -m src.evaluation.significance_bpr
python -m src.evaluation.attention_analysis
python -m src.evaluation.compare_all
python -m src.evaluation.make_charts
```

**Extension (v2)**

```
$env:TMDB_API_KEY="your_key"        # PowerShell; never commit your key
python -m src.v2.fetch_tmdb          # plots and posters; run until it says "fetched 1682/1682"
python -m src.v2.content_encoder_v2
python -m src.v2.tune_mf
python -m src.v2.run_lightgcn
python -m src.v2.run_hybrid
python -m src.v2.attention_seeds
python -m src.v2.cold_items_v2
python -m src.v2.eval_foldin
python -m src.v2.export_app_model --tag mf
python -m src.v2.charts_v2
```

`tune_mf`, `run_lightgcn`, `run_hybrid`, `cold_items_v2` and `eval_foldin` accept `--quick` (2 epochs, one seed) for a fast smoke test. The full v2 run takes a few hours on a CPU.

Seeds are fixed, metrics are written as CSV files to `reports/metrics/` and figures to `reports/figures/`. Main outputs: `comparison_table.csv`, `ablation_results.csv`, `sparsity_experiments.csv`, `cold_start_results.csv`, `significance_tests.csv`, `ranking_loss_results.csv`, and the `v2_*.csv` files.

## Project structure

```
app/                  Flask app (app.py, templates/, static/)
data/                 raw/ and processed/ (not in the repo)
models/               saved weights and configs (weights not in the repo)
reports/              figures/ and metrics/ (CSV results)
src/
  preprocessing/      loading, cleaning, split, EDA
  baselines/          popularity, content TF-IDF, item-kNN, score-level hybrid
  embeddings/         MF, NCF, content branch, MiniLM encoder
  fusion/             attention / concat / average / gated fusion, full model
  training/           data loaders, trainers, BPR, tuning, model registry
  evaluation/         metrics, experiments, significance tests, charts
  inference/          Recommender class used by the app
  v2/                 week-6 extension (TMDB, tuned MF, LightGCN, hybrid, fold-in)
tests/                13 automated tests for the API
```

## Limitations

- One small dataset (MovieLens 100K); content is limited to title and 18 genres (plus plot summaries in v2).
- Main results use 3 seeds; sparsity and new-user experiments use one trained model per setting, so small differences are not reliable.
- The number of tuning configurations differed between models (16 for MF, 6 for LightGCN, 6 for fusion).
- Offline evaluation only; no user study and no popularity-bias or fairness audit.
- Some TMDB matches are missing (30 of 1,682 movies had no match), and posters need internet access.

## Data and credits

- **MovieLens 100K:** GroupLens Research. Cite: F. Maxwell Harper and Joseph A. Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS 5(4), 2015 (check the citation requested on the GroupLens page). The dataset is not redistributed here.
- **TMDB:** movie plots and posters come from TMDB. *This product uses the TMDB API but is not endorsed or certified by TMDB.* Check TMDB's terms before publishing the app publicly.
- **Sentence encoder:** `sentence-transformers/all-MiniLM-L6-v2`.
- Libraries: PyTorch, scikit-learn, pandas, NumPy, Flask, matplotlib.