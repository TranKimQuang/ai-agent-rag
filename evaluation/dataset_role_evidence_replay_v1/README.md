# Dataset-target evidence replay

Development v10, 74 questions. The dataset target selector activates for
8 questions. The script replays those 8 with the frozen 20-candidate pools
and cross-encoder; all eight reproduced the saved cross-encoder Top-5 exactly.
The other 66 use their unchanged text-only cross-encoder ranking, as the
new method has no role bonus for non-dataset queries.

| Method | Recall@5 (74) | MRR@5 (74) | nDCG@5 (74) | MRR@5 (8 dataset questions) |
|---|---:|---:|---:|---:|
| Hybrid | 0.6164 | 0.3818 | 0.4140 | 0.3229 |
| Cross-encoder | 0.6455 | 0.3995 | 0.4537 | 0.4938 |
| Previous evidence Ontology | 0.6428 | 0.3901 | 0.4469 | 0.4063 |
| Dataset-target evidence | 0.6455 | 0.4025 | 0.4548 | 0.5208 |

The new method improves first gold rank 5→3 and 4→3 on two questions
relative to the text-only cross-encoder and does not worsen any. No new
gold hit enters Top-5. The two previous regressions are corrected: the
dataset evaluation case moves from rank 6 (outside Top-5) to 3, and the
text-modelling dataset case moves from rank 2 to 1. The 8-question subgroup
was derived by the query-only selector, but the design was informed by these
development cases. It is not independent validation.

The heuristic identifies names in dataset sections or explicit current-paper
use statements, constructing a separate typed paper–dataset–chunk RDF path.
It does not claim measured Result values or modify the existing ontology
index. Name extraction is not fully reliable: e.g. “English” can be a
language descriptor rather than a dataset name, and acronym/full-name
variants can be duplicated. No name-level precision measurement was made.
Only the Dataset target is handled by this experiment; other roles have
no bonus. A new paper-disjoint validation and review of path correctness
are needed before adopting it as a default. The final test is untouched.

Reproduce: `python -m scripts.benchmark_dataset_role_replay`.
Full per-question rankings and paths: results.json. The replay verifies the
dataset hash and the saved cross-encoder Top-5 for every activated question.
