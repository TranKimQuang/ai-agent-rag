# ReLiK reader-only concept linking pilot

- Model: `sapienzanlp/relik-entity-linking-small` (ReLiK 1.0.7), reader-only, CPU, 4 threads.
- Candidate scope: the existing 22 preferred labels in `qasper_taxonomy_concept_development_v22/taxonomy_concept_catalog.csv`. No gold labels were used to choose candidates per question.
- Evaluation: 40 locked development questions, 17 positive labels and 23 no-concept cases. Labels are AI-assisted development annotations. The existing validation/final/held-out sets were not used.

| Method | Precision | Recall | F1 | Exact match |
|---|---:|---:|---:|---:|
| Existing whole-query | 1.0000 | 0.5882 | 0.7407 | 0.8250 |
| Existing phrase-first | 0.9167 | 0.6471 | 0.7586 | 0.8250 |
| ReLiK reader-only | 0.0000 | 0.0000 | 0.0000 | 0.5750 |

ReLiK returned zero linked spans on all 40 questions. Mean CPU inference was 0.37 s/question (cold model download/load 105.26 s; later offline load 3.81 s).

Positive control from the official ReLiK example linked Michael Jordan and NBA to the correct entities. Two separate controls naming technical NLP concepts explicitly returned no spans. This supports a domain/task mismatch for the reader-only setup using the existing taxonomy labels. This pilot does not evaluate a custom trained ReLiK model, relation extraction, or end-to-end retrieval/ranking.

Decision: keep the existing concept linker and ranking configuration. No production integration was made.

Artifacts: `evaluate.py`, `result.json`, `control.py`, `controls.json`. Environment is isolated in the workspace sibling `.relik-env`, with Python 3.10 and Windows compatibility adjustments recorded in `evaluate.py`. Source: https://github.com/SapienzaNLP/relik
