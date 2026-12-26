# Hybrid Collaborative-Content Recommender with Deep Embedding Fusion

B.Tech final-year project, KCC Institute of Technology and Management (AKTU, 2026-27).
Fuses a collaborative (NCF) embedding and a MiniLM content embedding with an attention
layer, and compares it with classical and neural baselines on MovieLens 100K.

## Main findings (test set, 3 seeds)
- Neural models beat classical baselines in RMSE (0.921-0.932 vs 0.941-0.948).
- Attention fusion (RMSE 0.9307 +/- 0.0009) did not beat its branches or simpler fusion layers.
- A ranking (BPR) loss raised fusion NDCG@10 from 0.028 to 0.122; BPR-MF (0.235) and
  item-kNN (0.191) stayed stronger.
- Neural models degrade less than item-kNN as data is removed; content helps rank new items.
Full details are in `reports/metrics/` and the project report.

## Setup (Windows)
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt

## Data
Download MovieLens 100K from https://grouplens.org/datasets/movielens/100k/ and extract it to
`data/raw/ml-100k/` (it must contain `u.data`). The dataset is not included in this repo.

## Reproduce the experiments
    python -m src.preprocessing.clean_data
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
    python -m src.evaluation.compare_all
    python -m src.evaluation.make_charts

Model weights (`models/*.pt`) are not stored in the repo; the commands above create them.
Seeds are fixed (42, 43, 44). Metrics are saved as CSV in `reports/metrics/`, figures in `reports/figures/`.

## Run the demo app
After training (set `models/app_config.json` to the BPR fusion model if you want it):

    pip install flask pytest
    python -m app.app        # open http://127.0.0.1:5000
    python -m pytest -q tests

The app has three clearly labelled modes: personalized Top-10 for a MovieLens user, similar
movies by content (not personalized), and a new-user cold-start mode based on content similarity
to the movies the visitor picks.

## Protocol in one paragraph
Per-user 80/10/10 split (seed 42); relevant = rating >= 4; K = 10; candidates = movies not rated
in train/validation; all fitting on train only; hyperparameters chosen on validation.

## Limitations
Small dataset, content limited to title and genres, some experiments use a single seed, BPR not
tuned. See the report for details.

## Team
Wasique Khan, Nitish Kumar, Nitin Singh, Suraj Yadav. Guide: Dr. K P Singh.