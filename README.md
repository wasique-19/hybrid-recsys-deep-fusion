# Hybrid Collaborative-Content Recommender with Deep Embedding Fusion

B.Tech final-year project (KCC Institute of Technology and Management, AKTU, 2026-27).
Goal: fuse collaborative and content embeddings with attention for movie recommendation.

**Status:** Week 1 done (data pipeline, EDA, popularity and content-based baselines).
            Week 2 done 

## Setup (Windows)
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt

## Data
Download MovieLens 100K from https://grouplens.org/datasets/movielens/100k/
and extract it to `data/raw/ml-100k/` (the folder must contain `u.data`).
The dataset is not included in this repo.

## Run
    python -m src.preprocessing.clean_data
    python -m src.preprocessing.eda
    python -m src.baselines.popularity
    python -m src.baselines.content
    python -m src.baselines.cf
    python -m src.baselines.hybrid
    python -m src.evaluation.run_baselines
    python -m src.training.train_mf
    python -m src.training.train_ncf
    python -m src.embeddings.content_encoder
    python -m src.training.train_content_only

## Protocol
Per-user random split 80/10/10 (seed 42), relevant = rating >= 4, K = 10,
candidates = movies the user has not seen. Results are saved in `reports/metrics/`.
