# Root-cause assessment of Ontology retrieval

## 1. Knowledge coverage and extraction quality

- Concept-linking validation v19: 8/20 correct assignments, recall 40%, precision 72.73%, F1 51.61%. This is the project's existing reviewed concept benchmark, distinct from fact extraction. Source: `../qasper_concept_linking_validation_v19/VALIDATION_RESULT.md`.
- Result extraction pilot v2.3: 5/15 exact reference tuples, recall 33.33%, precision 100%, F1 50%. This is a small human-reviewed reference where the reviewer saw AI proposals, not blind independent gold. Source: `../result_extraction_pilot_v1/run_v2_3_multisentence_role_validated/HUMAN_REVIEWED_SCORE.md`.
- Query-to-fact validation v1: only 321/1,077 chunks have an indexed RDF record (29.8%). Direct fact retrieval recovers zero new gold chunks on 28 questions. Coverage is the proportion of indexed chunks and does not establish that the remaining passages should contain an ontology fact or that existing facts are correct. Source: `../query_to_fact_validation_v1/README.md`.

## 2. New counterfactual diagnostic

74 previously opened development v10 QASPER questions, same Hybrid-25 candidate lists and same MS MARCO MiniLM cross-encoder as the direct fact experiment. Uses reference gold passage IDs only to calculate artificial upper bounds, not a deployable retrieval method. Does not evaluate the official final/held-out splits. Dataset hash verified. All six affected stored Top-5 orders reproduced when rescored.

| Counterfactual | Recall@5 | MRR@5 | nDCG@5 | Hit@5 |
|---|---:|---:|---:|---:|
| Observed Hybrid 25 + cross-encoder | 0.6441 | 0.3995 | 0.4517 | 54/74 |
| Inject every missing gold chunk, same cross-encoder | 0.6847 | 0.4243 | 0.4805 | 57/74 |
| Perfect ranking within Hybrid 25 candidate pool | 0.9297 | 0.9459 | 0.9410 | 70/74 |
| Perfect candidates and ranking | 0.9910 | 1.0000 | 1.0000 | 74/74 |

Of 20 Top-5 zero-hit questions, 16 already have at least one gold chunk in Hybrid 25 and four lack any. In total six questions miss at least one gold ID, including two questions with another gold already in Top-5. Injecting all six missing gold IDs recovers three previously zero-hit questions; the non-autoregressive NMT comparison question still misses because the same ranker rejects its true evidence from Top-5.

The candidate-injection oracle is an optimistic diagnostic of perfect passage identification by a hypothetical knowledge graph; it is not a measurement of actual Ontology quality. The much higher ceiling for perfect ranking indicates that ranking/evidence selection is the larger immediate bottleneck on this development set. This does not establish that an achievable model would close the entire ranking gap.

## 3. Decision

Stop repeated Ontology search/fusion variants under the current scope. The evidence shows weak knowledge coverage/recall and, more importantly, a limited end-to-end payoff for improving candidate reach alone. Retain the frozen Selective Ontology method and documented negative results. If further research is necessary, use a sharply defined evaluation of evidence ranking and source-grounded extraction rather than rotating query expansion/PPR weights or adding vocabulary. The final report can present Ontology as a selectively applied research contribution whose gains are small and not reliably generalizable. No production defaults changed.

Reproduction: `python -m scripts.diagnose_ontology_root_cause`. Full per-question counterfactual results: `oracle_results.json`.
