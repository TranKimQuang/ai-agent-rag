# Selective Ontology and Result Graph validation summary

## Data protocol

- 60 papers across development, validation and final test;
- 20 papers per split with zero paper overlap;
- all 470 papers used by earlier project datasets were excluded;
- validation contains 31 evidence-labelled questions;
- final test contains 28 questions and remains sealed.

Only five previously unused QASPER-train papers had at least three eligible
questions after the exclusions. For this reason, the declared eligibility floor
was one evidence-labelled question per paper; this limitation is recorded in the
manifest rather than hidden by reusing prior papers.

## Selective Ontology threshold

Hybrid and fixed Ontology re-ranking were identical on the 31-question
validation. Thresholds `0.55` to `0.65` intervened on one question without a rank
change; thresholds `0.70` to `0.85` did not intervene. The predeclared
conservative tie-break selected `0.85`.

This is a negative but useful result: with the present concept coverage, the
confidence gate correctly avoids unsafe changes but does not improve retrieval.

## Result Graph ablation

Fourteen validation questions were selected from question text alone before the
Graph evaluation. The selector did not read answers, evidence or retrieval ranks.

| Method | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|
| Hybrid | 0.4107 | 0.2798 | 0.2996 |
| Result Graph | 0.0714 | 0.0714 | 0.0714 |
| Hybrid + Result Graph | 0.4107 | 0.2524 | 0.2791 |

Verified paths were returned for 5/14 questions and reached gold evidence for
1/14 at Top-5. Hybrid + Graph therefore does not replace Hybrid in the locked
configuration. Its value in the current prototype is the inspectable RDF evidence
path and the diagnosis that Result extraction/coverage is still the bottleneck.

## Decision before final test

- keep Selective Ontology threshold `0.85`;
- keep plain Hybrid as the primary general retriever;
- report Result Graph as a structured, explainable ablation;
- do not alter these settings after validation;
- keep final test sealed until the reporting protocol is explicitly approved.
