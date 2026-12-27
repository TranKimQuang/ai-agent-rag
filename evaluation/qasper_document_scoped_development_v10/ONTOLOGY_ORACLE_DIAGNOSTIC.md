# Ontology oracle diagnostic

Offline analysis of the frozen development v10 artifacts (74 questions).
The saved Hybrid and exact graph rankings contain only Top-5 results. The
diagnostic does not measure the full candidate pool, rerun retrieval, or read
the held-out/final datasets. The dataset hash is verified against its config.

| Condition | Recall@5 | MRR@5 | nDCG@5 | Questions with gold hit |
|---|---:|---:|---:|---:|
| Hybrid (observed) | 0.6164 | 0.3818 | 0.4140 | 52/74 |
| Exact graph fusion (observed) | 0.6164 | 0.3851 | 0.4158 | 52/74 |
| Oracle ranking of observed Top-5 union | 0.6164 | 0.7027 | 0.6414 | 52/74 |
| Oracle given existing query–gold relation | 0.6164 | 0.3986 | 0.4278 | 52/74 |
| Oracle given any linked gold concept | 0.7365 | 0.5682 | 0.5990 | 58/74 |
| Perfect evidence oracle | 0.9910 | 1.0000 | 1.0000 | 74/74 |

Oracle scores are optimistic bounds using gold evidence IDs. In the
relation and gold-concept scenarios, all gold chunks of a qualifying question
are granted to the oracle, even if only some have the relevant concept.
Unqualified questions retain the observed Hybrid ranking. Perfect evidence
Recall@5 is below 1 because some questions have more than five gold chunks.

Among 22 questions with no gold evidence in Hybrid Top-5, graph fusion
rescued zero; four had a linked query concept, six had a linked gold concept,
and none had an existing query–gold relation.

The existing relations cannot rescue any zero-hit case even with perfect
ranking under this optimistic condition. Perfect use of the currently linked
gold concepts could rescue at most six zero-hit questions under the defined
oracle. The other 16 lack linked gold concepts. This does not establish that
those six can be linked correctly from the query alone.

Next: instrument development candidate pools before fusion and audit the
16 missing-gold-concept cases for schema gaps, missed annotation and questions
that are intrinsically outside the ontology. Do not tune against protected splits.

Reproduce with `python -m scripts.diagnose_ontology_oracle` from the repository.
Per-question outputs: `ontology_oracle_diagnostic.json`.
