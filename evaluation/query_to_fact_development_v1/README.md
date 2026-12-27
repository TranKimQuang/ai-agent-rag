# Direct query-to-fact retrieval over existing Ontology

This development-only pilot tests a different mechanism from the prior passage-seeded graph walk. It is inspired by the query-to-triple seed selection in HippoRAG 2 (https://proceedings.mlr.press/v267/gutierrez25a.html, https://github.com/OSU-NLP-Group/HippoRAG). It uses the existing RDF schema and existing embedding model, rather than importing HippoRAG or adding an LLM-based indexer.

The same 74 opened QASPER development questions are scored, without restricting question types. Every indexed RDF mention becomes a searchable phrase tied to its source chunk. Every existing Result role edge becomes a searchable relation record tied to `hasEvidence` and a combined record preserves co-occurring roles. These records cover Method, Model, Dataset, Metric, numeric Result, and ordinary concept mentions. Mentions are described as mentions; numeric values are not assigned to particular metrics unless the underlying graph establishes that pairing. The prototype does not add or validate newly extracted facts.

For each question, encode the question and relation records with the existing multilingual MiniLM encoder, rank facts within the same paper by cosine similarity, deduplicate by source chunk, and select up to five chunks outside Hybrid 20. Compare Result-only and all RDF records against Hybrid 25 at the same candidate budget, filling missing fact candidates using extra Hybrid. All pools are reranked using the same cross-encoder score for each chunk. The evaluation distinguishes candidate recall, additional gold, and Top-5 effectiveness. The source-linked fact channel can complement Hybrid, while general non-fact questions remain supported by the original pool.

No thresholds, model configuration, vocabulary, production routes, or protected test data are changed. Existing graph facts are heuristic extractions, not human-verified gold. Source passage verification remains necessary.

Reproduce from repository root: `python -m scripts.benchmark_query_to_fact`.

## Development results

822 records from 345/824 chunks: 276 Result role/group records and 546 mention records. A chunk may contribute multiple records; these counts do not measure extraction correctness or independent facts.

| Candidate pool + cross-encoder | Candidate hit (74) | Candidate Recall | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| Hybrid 20 | 68 | 0.8833 | 0.6455 | 0.3995 | 0.4537 |
| Hybrid 25 | 70 | 0.9387 | 0.6441 | 0.3995 | 0.4517 |
| Hybrid + Result facts | 72 | 0.9624 | 0.6712 | 0.4176 | 0.4720 |
| Hybrid + all facts | 70 | 0.9205 | 0.6712 | 0.4153 | 0.4702 |

Result facts directly recover two gold chunks outside even expanded Hybrid 25: `what are the baselines?` (paper 1806.09103, rank 1) and `What corpora is used?` (paper 1911.03154, rank 3). However, their highest-scoring indexed facts mention a dataset and a model respectively, which are indirect candidate cues rather than direct predicate matches. The evidence chunks, not the relation labels, support the retrieval scores. Generic mention records broaden candidate retrieval but reduce candidate recall relative to Result-only. This is a development result, not proof of generalization. The paired scoring phase took 151.2 seconds after indexing.

The unchanged method is evaluated once against 20 additional paper-disjoint QASPER train papers (28 questions) with a locked manifest. The production retriever and locked final results are unchanged.
