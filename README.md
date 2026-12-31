# Retrieval Evaluation Benchmark

**Stack:** Python · TF-IDF · Pytest

Framework that compares retrieval configurations (chunk size, overlap, top-k) on a labelled question set and reports Recall@k, MRR@k and latency.

```mermaid
flowchart LR
  K[(Knowledge base)] --> C[Chunking] --> R[TF-IDF / dense / hybrid retriever]
  Q[(Labelled questions)] --> R --> M[Recall@k, MRR@k, latency]
```

## Results: TF-IDF, 62 synthetic questions, 9 configurations

| Chunk / overlap | top-k | Recall@k | MRR@k |
|---|---|---|---|
| 150 / 0 | 5 | 0.710 | 0.650 |
| 250 / 35 | 5 | 0.710 | 0.666 |
| 500 / 50 | 5 | 0.710 | 0.666 |

Reproduced in December 2026; full table in `results/advanced_summary.csv`. The data is small and synthetic, so these numbers compare configurations and say nothing about production accuracy. Dense and hybrid retrieval are implemented but not benchmarked here.

## Run
```bash
pip install -r requirements.txt
python -m pytest -q tests
python advanced_experiment.py --methods tfidf
```
