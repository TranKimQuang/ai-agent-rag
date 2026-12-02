# QASPER local answer baseline — 27/09/2026

## Scope

This is the first larger end-to-end development evaluation of the local
Qwen3:4b Agent. It covers retrieval, Ontology re-ranking, the calibrated
evidence gate, answer generation and server-owned citations.

- Retrieval data: 20 QASPER train-development papers already used for model
  development, one answerable question per paper.
- Natural unanswerable data: questions for which every available QASPER
  annotation says `Unanswerable`.
- Official source: `qasper-train-dev-v0.3.tgz`, SHA-256
  `a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a`.
- Model: local `qwen3:4b`; document-scoped Hybrid + Ontology re-ranking.
- Held-out data was not loaded or evaluated.

The requested sample was 20 answerable plus 5 naturally unanswerable
questions. Only two strict all-annotator-unanswerable questions were available
inside these selected 20 papers, so the actual run contains 22 questions.

## Metrics

Answer-F1 follows the official QASPER/SQuAD-style normalized token overlap and
takes the best score across reference annotations. Evidence-F1 compares cited
paragraph IDs with each annotation's evidence and also takes the best match.
An Agent refusal is evaluated as the QASPER answer `Unanswerable`.

| Metric | Result |
|---|---:|
| Answerable questions | 20 |
| Answered / refused | 15 / 5 |
| Answer-F1 on answerable questions | 0.246 |
| Evidence-F1 on answerable questions | 0.358 |
| Citation precision on answerable questions | 0.300 |
| Citation recall on answerable questions | 0.375 |
| Strict natural unanswerable questions | 2 |
| Correctly refused | 2/2 |
| Generation errors | 0 |
| Mean end-to-end time | 13.081 seconds |
| First cold case | 67.313 seconds |

Across all 22 questions, including the two correctly refused cases,
Answer-F1 is 0.315 and Evidence-F1 is 0.417. Those combined values are higher
because correct unanswerable refusals score 1.0; the answerable-only values are
the more informative baseline for answer quality.

## Findings

- The Agent can complete the full local pipeline without generation errors.
- It safely refused both strict natural unanswerable questions in this sample.
- Retrieval/citation remains the main bottleneck: several fluent answers cited
  same-paper passages outside the QASPER gold evidence.
- Boolean questions expose an answer-format weakness. The model often explains
  the evidence without beginning with the reference `Yes` or `No`, producing
  low token F1 even when its explanation points in the correct direction.
- Five answerable questions were rejected by the evidence gate. This is safer
  than unsupported generation but lowers answer coverage.

## Limitations and next step

This is a deterministic development sample, not independent human scoring and
not a held-out result. QASPER references can disagree (some questions contain
both an answer and an unanswerable annotation), and token F1 does not fully
measure semantic correctness.

The next iteration should improve direct-answer formatting, especially
yes/no questions, and perform a manual error analysis separating retrieval
misses, gate rejections, answer errors and citation errors. Any revised
configuration must be selected on development before the held-out set is run.

Detailed local artifact:
`results/qasper_answer_evaluation_20260927T115655Z.json`.

## Development follow-up: direct-answer prompt

The seven baseline cases classified as answer content/format errors were run
again after requiring the model to begin with the direct answer: `Yes`/`No`
for boolean questions and the requested number, name, task, metric or list for
short-answer questions.

| Metric on the same 7 cases | Baseline prompt | Direct-answer prompt |
|---|---:|---:|
| Answer-F1 | 0.201 | 0.563 |
| Evidence-F1 | 0.690 | 0.881 |
| Citation precision | 0.643 | 0.929 |
| Citation recall | 0.857 | 0.857 |

All seven cases were answered without generation errors; two reached
Answer-F1 1.0. This is a targeted development comparison selected from known
errors, so it demonstrates that the formatting fix works on those cases but is
not an unbiased replacement for the 22-question baseline. Retrieval misses and
evidence-gate rejections remain separate problems.

Detailed local artifact:
`results/qasper_answer_evaluation_20260927T120906Z.json`.

## Full direct-answer and cross-encoder comparison

The full 22-question development sample was run with the revised prompt under
both the existing retrieval method and the optional cross-encoder method.
Keeping the prompt fixed isolates the retrieval change.

| Answerable metric | Existing retrieval | Cross-encoder |
|---|---:|---:|
| Answer-F1 | **0.349** | 0.292 |
| Evidence-F1 | 0.425 | **0.450** |
| Citation precision | 0.400 | **0.425** |
| Citation recall | 0.375 | **0.425** |
| Answered | **16/20** | 15/20 |

Both correctly refused 2/2 strict unanswerable questions. Although the
cross-encoder increased retrieval Recall@5 from 0.600 to 0.850 in the separate
retrieval experiment, it did not increase end-to-end Answer-F1 and added about
2.9 seconds per case. It therefore remains an optional ablation method rather
than the Agent default.

## Question-type-aware answer formatting — 28/09/2026

The generator now receives a deterministic answer format inferred only from
the question wording: `boolean`, `number`, `short_phrase_or_list`, or
`explanation`. This prevents non-boolean questions such as “how are ...” from
being answered with `Yes`, and asks factoid/list questions to omit a repeated
question preamble.

The same 22-question development sample was run with unchanged default
retrieval and evidence-gate settings:

| Answerable metric | Direct-answer prompt | Question-type-aware prompt |
|---|---:|---:|
| Answer-F1 | 0.349 | **0.433** |
| Evidence-F1 | **0.425** | 0.417 |
| Citation precision | 0.400 | 0.400 |
| Citation recall | 0.375 | 0.375 |
| Answered | 16/20 | **17/20** |
| Mean time, all 22 cases | **9.738 s** | 10.508 s |

Both configurations correctly refused 2/2 strict natural unanswerable
questions and had no generation errors. The Answer-F1 gain is substantial,
while the small Evidence-F1 decrease shows that formatting does not solve
retrieval/citation selection. No held-out data was loaded.

Detailed local artifact:
`results/qasper_answer_evaluation_20260928T082453Z.json`.

## Expanded development sample — 28/09/2026

The question-type-aware configuration was then evaluated on 50 answerable
questions drawn deterministically from the same 20 real QASPER development
papers. The run also included the only two questions in those papers for which
all available annotations agree on `Unanswerable`. No held-out data was loaded.

| Metric | Expanded result |
|---|---:|
| Answerable questions | 50 |
| Answered / refused | 40 / 10 |
| Answer-F1 on answerable questions | 0.314 |
| Evidence-F1 on answerable questions | 0.307 |
| Citation precision on answerable questions | 0.317 |
| Citation recall on answerable questions | 0.290 |
| Strict natural unanswerable questions | 2 |
| Correctly refused | 2/2 |
| Generation errors | 0 |
| Mean end-to-end time | 10.077 seconds |

The larger sample is harder than the earlier one-question-per-paper sample:
Answer-F1 falls from 0.433 to 0.314 and Evidence-F1 from 0.417 to 0.307. This
is useful rather than a regression in the implementation: it reveals broader
question variation and confirms that retrieval/evidence selection remains the
main limitation. The Agent still rejected both natural unanswerable questions,
and a retry for transient invalid local-model output prevented infrastructure
noise from being counted as an answer failure.

This is still development evidence, not the final held-out result. The next
step is human scoring of the exported review cases, followed by one locked
held-out evaluation only after the configuration is frozen.

Detailed local artifact:
`results/qasper_answer_evaluation_20260928T085754Z.json`.

## Generation evidence-context ablation — 29/09/2026

Error analysis on the expanded 50-answerable-question run found that six
questions had gold evidence at rank 4 or 5, outside the three chunks exposed
to the local generator. The Agent now supports a configurable generation
evidence limit from one to five chunks. The safe application default remains
three chunks.

On the six known context-cutoff cases, exposing five chunks increased
Answer-F1 from 0.302 to 0.600 and Evidence-F1 from 0.000 to 0.639. Because this
subset was selected from known errors, a full comparison was then run on the
same 50 answerable and two strict unanswerable development questions.

| Metric | 3 evidence chunks | 5 evidence chunks |
|---|---:|---:|
| Answer-F1, answerable | 0.314 | **0.366** |
| Evidence-F1, answerable | 0.307 | **0.373** |
| Citation precision, answerable | 0.317 | **0.370** |
| Citation recall, answerable | 0.290 | **0.387** |
| Answered | 40/50 | 40/50 |
| Strict unanswerable refused | **2/2** | 1/2 |
| Generation errors | 0 | 0 |
| Mean time, all 52 cases | **10.077 s** | 14.015 s |

The wider context improves answer and citation metrics, but it also lets one
unanswerable question select a plausible yet unsupported same-paper sentence.
The unanswerable sample has only two cases, so neither the 100% nor 50% rate is
a stable estimate. Nevertheless, refusal safety takes priority: five chunks
remain an explicit experimental option and do not replace the three-chunk
default. The next improvement should add answer-support verification or an
adaptive context policy, evaluated with a larger unanswerable set, rather than
silently widening the production prompt.

Detailed local artifact:
`results/qasper_answer_evaluation_20260929T032301Z.json`.

## Prototype answer-support verifier — 29/09/2026

An optional second local-LLM pass now checks the exact question, proposed
answer and server-validated citation quotes. Its conservative prompt rejects
answers that merely share the topic, change the entity or requested attribute,
or require an assumption not present in the citations. It is disabled by
default and does not replace citation-ID validation.

A focused development pilot used four previously inspected answerable cases
and the strict unanswerable case that five-chunk generation had answered
incorrectly. The final verifier behavior was:

- kept two answers whose citations directly named the requested tasks/corpus;
- rejected one nominally correct metric answer because its citation said only
  `micro-averaged`, not the generated `micro-averaged F1 score`;
- rejected one generated list that named document collections rather than an
  actual computational-social-science NLP task;
- correctly rejected the hallucinated disadvantages answer because the cited
  sentence concerned problems in evaluation, not disadvantages of the proposed
  embeddings.

This pilot demonstrates useful unsupported-claim detection, but it is selected
and too small for an effectiveness claim. A second model call also adds major
latency, especially after cold start. Therefore `ANSWER_SUPPORT_CHECK=ollama`
and `--verify-answer-support` remain explicit experimental switches. The next
evaluation must use a larger labelled set of supported and unsupported claims
before this check can be enabled by default.

Pilot artifacts:
`results/qasper_answer_evaluation_20260929T034131Z.json` and
`results/qasper_answer_evaluation_20260929T034449Z.json`.

## Guided human review — 01/12/2026

Two reviewers completed a shared-rubric pilot on 20 answerable and 10 natural
unanswerable cases. The raw reviewer sheets were preserved and seven disagreements
were adjudicated separately.

| Agreement metric | Result |
|---|---:|
| Citation exact agreement | 23/30 (76.7%) |
| Citation Cohen's kappa | 0.662 |
| Answer/refusal decision exact agreement | 29/30 (96.7%) |
| Decision Cohen's kappa | 0.927 |

After adjudication, 13/18 answered cases had directly or partially supporting
citations (72.2%), and 20/30 answer/refusal decisions were rated acceptable
(66.7%). The system refused 6/10 QASPER natural-unanswerable cases. The other four
answers had supporting citations, which is evidence that missing QASPER gold
evidence does not always imply an unsupported answer.

Reviewer 2 received explanations of the rubric and terminology. If case-specific
labels were discussed, this evaluation must be described as guided human review,
not fully independent double annotation.

Canonical artifacts:

- `evaluation/qasper_human_evaluation_v1/HUMAN_EVALUATION_REPORT.md`
- `evaluation/qasper_human_evaluation_v1/human_evaluation_summary.json`
- `evaluation/qasper_human_evaluation_v1/human_evaluation_labels_30.csv`
