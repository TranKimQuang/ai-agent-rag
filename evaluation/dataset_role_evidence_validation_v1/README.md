# Paper-disjoint Dataset-role validation

20 questions from 20 previously unused QASPER train papers (1,027 chunks).
Selection excluded 592 source papers referenced by prior JSON artifacts.
The dataset and method source files were hashed before evaluation, and the
same 20-candidate Hybrid pool was shared across both cross-encoder variants.
No protected final split was used.

| Method | Recall@5 | MRR@5 | nDCG@5 | Hit@5 |
|---|---:|---:|---:|---:|
| Hybrid | 0.5075 | 0.4142 | 0.3680 | 14/20 |
| Cross-encoder | 0.7092 | 0.6208 | 0.5481 | 18/20 |
| Dataset-role | 0.7092 | 0.6458 | 0.5666 | 18/20 |

Candidate pool hit: 18/20. Relative to the cross-encoder, Dataset-role
improved first gold rank on one question (2→1), worsened zero, kept 19.
Only five questions had a nonzero role signal in the returned Top-5.
The single rank change was on “What domain does the dataset fall into?”,
where ActivityNet Captions dataset evidence describes video captioning.
This question requests domain rather than dataset identity, indicating
the query-only selector is overly broad. Other examples in the selected
sample ask for statistics, domains or modalities. Therefore the measured
gain is real for this frozen sample, but does not establish that the
mechanism improves the intended dataset-name question type.

No threshold or selector changes are made from this validation. The next
step is to evaluate role classification and extracted path precision on
development or a separately labeled set, before another ranking trial.
Do not broaden to Model/Method/Metric or change default solely from this
small experiment.

Artifacts: manifest.json, qasper_validation.json, results.json.
The runner refuses to overwrite an evaluated validation and checks locked hashes.
