# Discourse Ontology and stronger reranker pilot

## Method

A lightweight experimental OWL/RDF schema (`ontology/discourse_roles_experimental.ttl`) introduces ten discourse roles. `app/ontology/discourse.py` maps explicit headings in the paragraph text to role labels and links paper, section and chunk. Unknown headings abstain. The inferred section roles are heuristic, not human-validated discourse labels. The role label is prepended only to the reranker input; source text and citation IDs remain intact. No query-specific rules or score bonuses are used.

Four configurations rerank exactly the same previously stored Hybrid candidate pools (up to 25 chunks), using the same 512-token maximum input, FP32 GPU and batch size 8. MiniLM and BGE are each measured with and without the discourse-role prefix. BGE is the official `BAAI/bge-reranker-base` model (revision `2cfc18c9415c912f9d8155881c133215df768a70`), not v2-m3. Model card: https://huggingface.co/BAAI/bge-reranker-base. BGE has more parameters than MiniLM, but its superiority on this task is an empirical question.

Development consists of 74 QASPER questions from 20 papers. The paper-disjoint replay consists of 28 questions from a different 20 papers, previously opened in the query-to-fact experiment; it is not a new unseen validation for the overall project. No official held-out or final data was reopened. Schema and code hashes are stored in both result files. All 102 GPU MiniLM rankings exactly reproduced the stored CPU baseline.

## Results

| Method | Dev Recall@5 | Dev MRR@5 | Dev nDCG@5 | Replay Recall@5 | Replay MRR@5 | Replay nDCG@5 |
|---|---:|---:|---:|---:|---:|---:|
| MiniLM | 0.6441 | 0.3995 | 0.4517 | 0.5859 | 0.3893 | 0.4229 |
| MiniLM + discourse | 0.6144 | 0.3797 | 0.4299 | 0.5085 | 0.4060 | 0.4083 |
| BGE-base | 0.5525 | 0.3619 | 0.3909 | 0.5986 | 0.4911 | 0.5051 |
| BGE-base + discourse | 0.5331 | 0.3552 | 0.3809 | 0.5629 | 0.4208 | 0.4405 |

Discourse enrichment covers 563/824 development chunks and 553/1,077 replay chunks. Compared directly with the same BGE ranker, enrichment improves first-gold rank for 5 and worsens it for 10 development questions; replay 1 improves and 7 worsen. BGE alone improves replay MRR and nDCG, but its development scores decline. Discourse enrichment reduces Recall@5 compared with each corresponding plain ranker on both sets.

Exploratory paired paper-level bootstrap (10,000 resamples, seed 20261227) on question-macro Recall@5, difference BGE + discourse minus BGE: development `-0.0194`, percentile CI `[-0.0568, 0.0111]`; replay `-0.0357`, CI `[-0.1111, 0.0000]`. These small samples do not establish a robust improvement. The comparison does not test an independently trained discourse classifier, richer factual context or a listwise ranker.

## Runtime and decision

The experimental CUDA-enabled PyTorch 2.9.1 environment was installed separately in workspace `.bge-gpu`. The existing project environment remains CPU-only. All scored models ran FP32 on a GTX 1650. The paired run took 110.3 seconds (74 development questions) and 39.3 seconds (28 replay questions), after initialization; initial CPU-only partial run stopped after 25 questions when GPU became available and is excluded from headline metrics. The CPU/GPU smoke test for BGE on one 25-pair query took approximately 5.58/1.10 seconds.

The observed role-prefix approach does not improve retrieval and should not enter the default system. The result does not preclude a different discourse modeling approach, but further changes require a new hypothesis and genuinely unseen validation. Do not tune role keywords or append more prefixes to these observed questions. The locked final test and runtime defaults remain unchanged.

Reproduction is via `scripts/benchmark_discourse_reranker.py --bge-path <local BGE snapshot>`, using the isolated CUDA-enabled PyTorch package on `PYTHONPATH`. The JSON outputs contain every candidate, role, ranking and timing.
