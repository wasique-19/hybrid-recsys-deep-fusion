# Scope (aligned to synopsis, KCC / AKTU 2026-27)
Dataset: MovieLens ml-latest-small (synopsis Sec 5, 10)
Split: per-user random 80/10/10, seed 42; cold-start users/items built from train (Day 21)
Relevant: rating >= 4 | K = 10 | candidates: unseen movies
Metrics: RMSE, MAE, Precision@10, Recall@10, NDCG@10
         + Wilcoxon test, training time, latency, model size
Baselines: Popularity, Content (TF-IDF), CF, Conventional hybrid (weighted score)
Proposed: NCF branch + MiniLM content branch + attention fusion
Ablation: concat vs fixed-weight vs gated vs attention
Experiments: sparsity (100/75/50/25/10%), cold-start users/items
Out of scope: cross-attention transformers, multimodal, sequential, live A/B, full fairness audit