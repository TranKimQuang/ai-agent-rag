# Paired evidence reranking diagnostic

Previously opened development v10, 74 questions / 824 chunks / 20 papers.
Each query uses the same Hybrid pool of up to 20 chunks, with gold evidence
present for 68/74 questions. Both experimental methods share one MS MARCO
MiniLM-L6-v2 cross-encoder pass. The ontology variant multiplies the per-query
min-max normalized cross-encoder score by
`1 + 0.10 * max(context_ontology_score, result_path_score)`.
Neither method can add a chunk outside the same candidate pool.
The 0.10 value is an exploratory cap, not calibrated or selected on test data.

| Method | Recall@5 | MRR@5 | nDCG@5 | Hit@5 | Better/worse vs Hybrid |
|---|---:|---:|---:|---:|---:|
| Hybrid | 0.6164 | 0.3818 | 0.4140 | 52/74 | 0/0 |
| Hybrid + cross-encoder | 0.6455 | 0.3995 | 0.4537 | 54/74 | 21/16 |
| Hybrid + cross-encoder + Ontology | 0.6428 | 0.3901 | 0.4469 | 53/74 | 21/16 |

Relative to the text-only cross-encoder, Ontology changed six Top-5 lists,
improved zero first-gold ranks, worsened two and left 72 unchanged. A dataset
question lost a gold hit (rank 5 to outside Top-5), and a text-modelling
dataset question dropped from rank 1 to 2. The direct paired comparison
therefore provides no evidence of incremental ontology benefit.

The English development corpus supports a ranking improvement from the
cross-encoder, but not a claim about Vietnamese questions or unseen papers.
Elapsed retrieval/scoring time for the paired diagnostic was 109.8 seconds,
excluding initial ontology indexing. No answer generation or protected
split was used. Default Answer Agent and locked final metrics remain unchanged.
Next inspect role-specific evidence in these two regressions and the limited
candidate reachability of Result Graph instead of tuning the cap on v10.

Reproduce with `python -m scripts.benchmark_evidence_ranking` from repo root.
Full rankings and score explanations are in results.json.
