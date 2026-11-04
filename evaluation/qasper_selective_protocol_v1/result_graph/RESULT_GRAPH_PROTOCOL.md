# Result-centric Graph Retrieval protocol

## Preselection

Questions are selected from text alone by `result_centric_v1`. The selector never
reads answers, gold evidence or retrieval output. Every selected question and its
matching cue are recorded in `development_preselection.json` or
`validation_preselection.json`.

The rule covers three declared intents:

1. result value or comparison;
2. evaluation metric;
3. structured experiment dimension such as Dataset, Method, Model or System.

The development subset contains 14 questions from 10 papers. The independent
validation subset contains 14 questions from 14 different papers.

## Locked comparison

- Hybrid;
- Result Graph only;
- Hybrid + Result Graph using RRF;
- graph candidate weight: `1.0`;
- evaluation cutoffs: `1, 3, 5`.

The Graph methods may return a candidate only through RDF edges that exist in the
indexed graph. Diagnostics report verified evidence-path coverage and whether a
gold evidence chunk was reached by such a path.

## Development observation

On the 14-question development subset, Graph-only is weaker than Hybrid.
Hybrid + Graph raises Recall@5 from `0.4786` to `0.5143`, while MRR@5 decreases
from `0.3893` to `0.3083` and nDCG@5 decreases from `0.3720` to `0.3364`.
Verified graph paths exist for 10/14 questions, but reach a gold chunk at Top-5
for only 3/14 questions.

No configuration was changed after this observation. Validation was run once
with the locked configuration in `locked_result_graph_config.json`.

## One-time validation result

On validation, Hybrid + Graph ties Hybrid on Recall@5 (`0.4107`) but reduces
MRR@5 from `0.2798` to `0.2524` and nDCG@5 from `0.2996` to `0.2791`.
Graph-only reaches gold evidence at Top-5 for only 1/14 questions. Verified graph
paths exist for 5/14 questions. The structured Result graph therefore remains an
explainable diagnostic/prototype, not the selected general retrieval method.

The final-test split remains sealed.
