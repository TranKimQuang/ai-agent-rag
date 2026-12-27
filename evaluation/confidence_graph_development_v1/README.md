# Confidence-weighted graph fusion development

Same 74 opened development v10 questions, shared index and runtime thresholds
as the current retrieval baseline. The new variants retain the original
Hybrid RRF score for existing candidates. The graph bonus is at most
0.15 times the maximum Hybrid RRF, multiplied by the bounded graph score
and the mean of normalized BM25 and cosine similarity. An outside-pool
candidate uses its full text RRF capped at the lowest existing pool score
before receiving a bonus. Graph ties are resolved using text evidence;
duplicate paths use one strongest graph score. The 0.15 cap is an exploratory
design choice; graph scores are heuristic signals, not calibrated probabilities.

| Method | Recall@5 | MRR@5 | nDCG@5 | Better/worse vs Hybrid | Hit@20 (expanded pool) |
|---|---:|---:|---:|---:|---:|
| Hybrid | 0.6164 | 0.3818 | 0.4140 | 0/0 | 69/74 |
| Ontology Graph (old) | 0.6164 | 0.3721 | 0.4058 | 0/2 | 69/74 |
| Result Graph (old) | 0.6124 | 0.3529 | 0.3960 | 3/12 | 69/74 |
| Confidence Ontology Graph | 0.6164 | 0.3818 | 0.4140 | 0/0 | 69/74 |
| Confidence Result Graph | 0.6164 | 0.3795 | 0.4130 | 1/3 | 69/74 |

Confidence fusion mitigates old graph ranking degradation. It generates
no net improvement over Hybrid on this development set; no new Top-5
rescues. The existing Answer Agent default and frozen final results remain.
Do not tune the cap repeatedly to this development sample. Further work
requires a different evidence scoring hypothesis, e.g. verified role
matching or equal-pool ablation with the already implemented cross-encoder.

Reproduce from repository root with
`python -m scripts.benchmark_current_retrieval --confidence-graph`.
See results.json, summary.csv and comparison.svg.
