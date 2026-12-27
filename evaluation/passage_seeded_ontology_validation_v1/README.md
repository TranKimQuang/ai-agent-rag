# Paper-disjoint validation of passage-seeded Ontology candidate expansion

Frozen before scoring: `manifest.json` stores the QASPER source hash, dataset hash, selection seed and method source hashes. 20 previously unused train papers, 847 chunks, 26 answerable questions. Selection was independent of retrieval performance and excluded 612 source papers found in the existing experiment artifacts. No official final or held-out rerun. All methods share the same cross-encoder and same candidate budget as the development pilot.

| Candidate pool, then same cross-encoder | Hit in pool (26) | Candidate Recall | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| Hybrid 20 | 23 | 0.8365 | 0.6923 | 0.5718 | 0.5804 |
| Hybrid 25 | 24 | 0.8846 | 0.6923 | 0.5718 | 0.5804 |
| Hybrid 20 + adjacency | 24 | 0.9038 | 0.6923 | 0.5718 | 0.5804 |
| Hybrid 20 + Ontology | 23 | 0.8846 | 0.6923 | 0.5699 | 0.5793 |
| Hybrid 20 + adjacency + Ontology | 24 | 0.9038 | 0.6923 | 0.5718 | 0.5804 |

Ontology-only expansion directly retrieves one additional gold ID outside Hybrid 25 for a practical-application question. Adjacency also retrieves that ID. It does not enter Top-5, and no previously zero-hit candidate pool is rescued by Ontology-only expansion. Adjacency and the combined graph recover a question outside Hybrid 20, but deeper Hybrid also retrieves it. The combined graph has the same summary metrics as adjacency alone. Paired cross-encoder evaluation took 82.9 seconds after indexing.

Conclusion: the separate development case where BLEU connected two paragraphs demonstrated the possibility of candidate recovery, but no incremental end-to-end retrieval improvement replicated on this validation. Keep the branch experimental and leave the production/locked configuration as is. Avoid tuning the propagation weights, depth or candidate quota on this validation. A new hypothesis should target document-specific, source-supported predicate/evidence indexing and query-to-fact seeds, rather than another propagation/ranking adjustment. The current static concept graph may be insufficient when the question asks for experimental roles and the gold passages do not contain matching ontology concepts.

Reproduce: `python -m scripts.validate_passage_seeded_ontology prepare` on a clean directory and `python -m scripts.validate_passage_seeded_ontology run` once. The runner checks the locked source hashes and refuses to overwrite evaluated validation results.
