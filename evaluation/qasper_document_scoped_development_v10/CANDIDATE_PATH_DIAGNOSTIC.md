# Candidate pool and Result evidence path diagnostic

Current runtime on previously opened development v10 (20 papers, 824 chunks,
74 questions), with historical query/chunk linking thresholds 0.55/0.65.
No protected split accessed. This is a diagnostic rather than a reproduction
of frozen test metrics. The script verifies the dataset hash before indexing.

| Candidate source | All 74 questions with a gold hit | 22 Hybrid Top-5 zero-hit cases |
|---|---:|---:|
| Hybrid candidate pool (20) | 68 | 16 |
| Exact concept graph (20) | 4 | 0 |
| Exact plus one-hop graph (20) | 4 | 0 |
| Result candidates (20 rows before deduplication) | 3 | 1 |
| Gold chunk has any paper-scoped Result evidence edge | 11 | 6 |

All three graph sources returned zero questions with additional gold IDs
outside the Hybrid candidate pool. For 16/22 Top-5 misses, Hybrid already
contains at least one gold chunk within its 20-candidate pool. Six miss even
at that cutoff. These are question-level hit counts, not macro Recall@K.

Among the 22 misses, six have at least one gold chunk linked to a Result
node but only one is reached by the Result retrieval channel. The remaining
five indicate a gap between graph construction and query-to-Result matching
or candidate truncation. The corresponding diagnosis needs inspection of
query intent, anchor/dimension scores and ranking; this count alone does not
identify which of those stages failed.

Priority: inspect the six candidate-pool misses and the five unreachable
Result edge cases separately. A stronger evidence reranker can in principle
recover the 16 ranking misses. Improving Result extraction and retrieval may
address different cases; avoid adding generic concept-neighbor fusion,
which introduced no new gold in this diagnostic. No default changed.

Reproduce: `python -m scripts.diagnose_candidate_paths` from repository root.
Raw per-question data: `candidate_path_diagnostic.json`.
