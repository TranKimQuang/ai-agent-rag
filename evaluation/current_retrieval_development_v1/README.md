# Current retrieval development baseline

Seven methods, one shared index, 20 papers / 824 chunks / 74 questions from
previously opened development v10. Current runtime uses phrase linking,
query/chunk thresholds 0.55/0.65, weight 0.05 and gate 0.85. No LLM generation
or protected split used. See results.json for hashes and configuration.

| Method | Recall@5 | MRR@5 | nDCG@5 | Hit@20 | Rank better/worse vs Hybrid |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.5482 | 0.3466 | 0.3816 | 64/74 | 14/28 |
| Semantic | 0.4588 | 0.3642 | 0.3593 | 64/74 | 14/27 |
| Hybrid | 0.6164 | 0.3818 | 0.4140 | 69/74 | 0/0 |
| Hybrid + fixed ontology | 0.6164 | 0.3818 | 0.4147 | 69/74 | 1/2 |
| Selective Ontology | 0.6164 | 0.3818 | 0.4140 | 69/74 | 0/0 |
| Hybrid + Ontology Graph | 0.6164 | 0.3721 | 0.4058 | 69/74 | 0/2 |
| Hybrid + Result Graph | 0.6124 | 0.3529 | 0.3960 | 69/74 | 3/12 |

Selective gate activated in 4/74 Top-5 calls with no gold-rank changes.
Result Graph rescued one question and lost one, with a net ranking decrease.
The Hit@20 column uses a separate limit=20 request, giving the Hybrid
implementation an enlarged internal pool (80 instead of 20). It must not
be conflated with the 68/74 Hit count of the fixed 20-candidate diagnostic.
Rank counts use first gold rank at Top-5, treating misses as rank 6.

Reproduce: python -m scripts.benchmark_current_retrieval from the repository.
