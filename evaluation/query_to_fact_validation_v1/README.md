# Query-to-fact paper-disjoint validation

20 previously unused QASPER train papers, 1,077 chunks, 28 evidence-bearing questions across unrestricted question types; 632 source papers excluded from earlier artifacts. Source, dataset and code hashes locked before scoring. Configuration same as development, no tuning against this validation.

Index contains 728 source-linked records spanning 321/1,077 chunks (29.8%): 216 Result role/group records and 512 mention records. Chunk coverage does not establish fact correctness.

| Candidate pool + same cross-encoder | Candidate hit (28) | Candidate Recall | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| Hybrid 20 | 23 | 0.7917 | 0.5145 | 0.3732 | 0.3937 |
| Hybrid 25 | 25 | 0.8631 | 0.5859 | 0.3893 | 0.4229 |
| Hybrid + Result facts | 24 | 0.8274 | 0.5502 | 0.3774 | 0.4050 |
| Hybrid + all facts | 23 | 0.7917 | 0.5145 | 0.3732 | 0.3937 |

Neither direct fact channel adds any gold chunk to the base Hybrid 20 pool. The Result-facts pool obtains one additional gold via text fallback. It consumes slots that deeper Hybrid would otherwise fill, leading to lower candidate and Top-5 recall. No new fact-derived gold candidate was found outside the equal-budget Hybrid 25 pool. The paired scoring phase took 80.6 seconds after indexing.

Conclusion: the two concrete development recoveries did not replicate on this independent sample. Do not adopt unconditional fact expansion, tune this validation, or claim a cross-paper improvement. The observed index coverage and indirect matches in development motivate source-grounded fact coverage and quality evaluation before further retrieval experiments; no restriction to one question type is imposed. Final/held-out and runtime defaults remain unchanged.

Artifacts: `manifest.json`, `validation.json`, `results.json`. Reproduce with the locked `scripts.validate_query_to_fact` prepare/run phases; evaluated output is protected from overwrite.
