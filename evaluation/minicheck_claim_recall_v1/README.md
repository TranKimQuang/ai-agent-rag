# MiniCheck reference-claim recall experiment

## Scope and protocol

MiniCheck-DeBERTa-v3-Large (EMNLP 2024; official checkpoint, revision `2f2d01a54fa022a7ffadb76260e1ea8bc88c82bb`) is evaluated as a local claim-support judge. Sources: https://aclanthology.org/2024.emnlp-main.499/ and https://github.com/Liyan06/MiniCheck. The metric is inspired by RAGChecker's claim recall: https://github.com/amazon-science/RAGChecker.

The question and first available non-unanswerable original QASPER answer are manually converted by the assistant to declarative claims. Enumerated answers are divided into multiple claims when practical; the 74 development questions have 182 reference claims and the 28 paper-disjoint replay questions have 49. The remaining second reference for one replay question is not used. Claims are fixed before MiniCheck prediction, but are AI-assisted reference paraphrases, not independent human annotations. Some QASPER answers contain implicit negatives, formula placeholders, incomplete or ambiguous references and table-dependent facts. The claim list retains these limitations rather than silently dropping difficult cases.

Each method's existing frozen Top-5 passage IDs are deduplicated, ordered by their location within the source paper, and concatenated. The same passage set gives the same model input independent of retrieval order. The Gold context is scored as an additional reference control, not as a system. The judge uses the official document-[SEP]-claim input, softmax probability for label 1, threshold 0.5, max 2,048 tokens and max support across overlapping token windows when needed. All original passages remain available to the judge; a multi-window split can nevertheless miss relationships across windows. No answer generation and no retrieval rerun. GPU FP16 weights and FP32 softmax are used in the isolated CUDA experiment environment.

Comparisons on development: Hybrid vs fixed/Selective Ontology (ordinary retrieval outputs), plus Hybrid 25 + cross-encoder vs augmentation using Result fact candidates (same reranker and candidate budget). On the paper-disjoint replay: Hybrid 25 + cross-encoder vs Result fact augmentation only; this set is from 20 other previously opened papers and is not a fresh test. The official final/held-out sets are not accessed. Exact metrics remain in their original artifacts.

Claim recall is reported macro over questions and micro over claims. Complete support is the proportion of questions for which the judge marks every reference claim supported. A Gold-supported-only sensitivity measure is included because gold itself may not support every reference claim in the text-only benchmark. These are automated judge outputs, not correctness probabilities or a replacement for human adjudication.

Reproduce using `scripts/benchmark_minicheck_claim_recall.py --model-path <local snapshot>` with the workspace `.bge-gpu` directory on PYTHONPATH. Model checkpoint is stored separately in `.minicheck-hf`. Results persist after each question.

## Completed results

All 102 questions and 231 claims were scored after resuming the interrupted run. Positive/negative smoke controls were 0.9447/0.0149. Results below use the predeclared threshold 0.5.

| Method | Development macro claim recall | Development complete support | Paper-disjoint replay macro claim recall | Replay complete support |
|---|---:|---:|---:|---:|
| Hybrid | 0.6145 | 38/74 | — | — |
| Hybrid + fixed Ontology | 0.6145 | 38/74 | — | — |
| Hybrid + Selective Ontology | 0.6145 | 38/74 | — | — |
| Hybrid 25 + cross-encoder | 0.6185 | 40/74 | 0.7369 | 19/28 |
| Hybrid 20 + Result facts + cross-encoder | 0.6275 | 40/74 | 0.7369 | 19/28 |
| Gold paragraph context (judge control) | 0.6292 | 44/74 | 0.8690 | 23/28 |

The Result fact candidate method improves two claims in exactly one development question (`what are the baselines?`): the returned text now explicitly contains AS Reader and GA Reader; CAS Reader is still absent. This is a real partial evidence-recovery example, unlike the earlier corpora case whose Hybrid already contained equivalent evidence. Pairwise macro claim recall difference +0.0090, one win, zero losses, 73 ties; exploratory paper-level paired bootstrap 95% CI [0, 0.0290]. On the previously opened paper-disjoint replay all 28 questions tie. Fixed and Selective Ontology agree with plain Hybrid for all 74 development questions under the threshold.

The Gold context itself supports 132/182 claims on development and 44/49 on replay under MiniCheck. This indicates a combination of incomplete text-only gold, ambiguous reference claims and judge limitations. Against the prior assistant-assisted review of 40 cases, MiniCheck marks all claims supported on 16/18 labeled sufficient and 2/22 other cases. This comparison is illustrative rather than independent human calibration. Therefore the automated judge is not a definitive correctness oracle.

Conclusion: Claim Recall identifies a concrete incremental Ontology contribution in one development question, but the gain is small and fails to replicate on the paper-disjoint replay. No change to the default system or official results. Persisted files: `development_results.json`, `paper_disjoint_replay_results.json`, `comparison_summary.json`.
