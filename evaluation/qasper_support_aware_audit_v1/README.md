# Support-aware evidence assessment

## Scope

This auxiliary assistant-reviewed audit samples 40/74 previously opened development v10 questions, using the same frozen Hybrid-25 + MiniLM Top-5 output. All 20 strict QASPER-ID zero-hit questions are included. A random 20 of the 54 strict-ID hit questions are selected with seed 20261227. The prior 16-miss qualitative review is retained as part of the 20-miss stratum; four additional misses and twenty sampled hits are newly reviewed against original QASPER answer annotations and the complete retrieved Top-5 passages. No held-out/final test is used. The sample is stratified to diagnose both failure modes, so the raw sample hit percentage must not be treated as the full-development population percentage.

Status rubric (Top-5 considered jointly): sufficient means the passages directly support all material parts of the reference answer; probable means plausible but not explicit enough for a confident strict judgment; partial means some answer parts are supported; alternative means a plausible different interpretation of the question; unclear means reference or support is ambiguous; none means no support for the reference answer. A shared gold ID is not sufficient if the reference requires additional facts, other passages or a table.

## Results

| Support status | 20 strict misses | 20 sampled strict hits | Total |
|---|---:|---:|---:|
| Sufficient | 7 | 11 | 18 |
| Probable | 1 | 2 | 3 |
| Partial | 5 | 5 | 10 |
| Alternative interpretation | 1 | 0 | 1 |
| Unclear | 1 | 2 | 3 |
| None | 5 | 0 | 5 |

For these 40 cases, strict QASPER-ID Hit@5 is 20/40 (50.0%), sufficient-answer support is 18/40 (45.0%), sufficient or probable is 21/40 (52.5%), and sufficient/probable/partial support is 31/40 (77.5%). These assess different properties. The raw sample deliberately oversamples misses.

The post-stratified estimates for 74 development questions weight strict hits by 54/20 and strict misses by 20/20. Official ID Hit@5 is 54/74 (73.0%); estimated sufficient support is 49.6%, sufficient-or-probable support is 58.2%, and sufficient/probable/partial support is 83.2%. These estimates depend on a small, assistant-reviewed random hit sample and are not revised official metrics or human-ground-truth estimates. They illustrate the difference between matching one evidence ID, retrieving some useful evidence, and retrieving enough information for a complete answer.

Key examples:

- Case 18, “What corpora is used?” is one of the earlier Ontology candidate-rescue demonstrations. MiniLM rank 1 already lists WMT15, NIST and IWSLT16, while official gold is another paragraph in the introduction. Thus the Ontology correctly recovered another annotated evidence passage, but it is not evidence that Ontology made this question answerable for the first time.
- Case 6 of the prior audit, human evaluation, has a clear alternative paragraph in the dedicated human evaluation section rather than the annotated introduction.
- Case 33 has an official gold hit for TREC, but the answer requires multiple datasets; retrieving TREC alone is insufficient. Similarly, case 34 contains the qualitative result but omits the exact BLEU difference from the selected table.

Conclusion: exact paragraph-ID Hit@5 misses valid alternatives and sometimes credits incomplete multi-part evidence. An answer-support diagnostic should accompany, not replace, official Recall@K/MRR/nDCG and should not be used to tune these already reviewed questions. The earlier Ontology experiments remain negative under the official independent protocol; this auxiliary review alone cannot establish a benefit for Ontology. Independent human adjudication is needed to claim support-aware performance formally.

Artifacts: `packet.json`, `review.csv`, `summary.json`. Existing runtime and frozen gold are unchanged.
