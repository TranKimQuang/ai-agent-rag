# QASPER evidence-label audit — 16 development misses

## Scope and rubric

Assistant-assisted qualitative review of 16 previously opened development v10 questions where MiniLM's Top-5 omitted all official mapped gold IDs, despite at least one gold in the Hybrid-25 pool. Review compared the original QASPER answer annotations from the local train parquet, gold paragraph(s), and all five retrieved passages. This is a targeted case audit, not a blind human evaluation or a revised gold standard. The other 58 development questions were not audited here. Original gold and all frozen results are unchanged.

An equivalent alternative must directly support the reference answer (yes/no included), even if it uses a different passage. Partial support, a plausible alternative interpretation of a vague question, or insufficient evidence for a reference are kept distinct. See `review.csv` and `packet.json` for each case.

| Assessment | Count | Cases |
|---|---:|---|
| Equivalent alternative evidence in retrieved Top-5 | 6 | 3, 6, 7, 10, 13, 14 |
| Probable equivalent when combining two retrieved passages | 1 | 5 |
| Partial support | 4 | 1, 2, 4, 8 |
| Plausible alternative interpretation | 1 | 9 |
| Reference answer not clearly justified by mapped gold text | 1 | 11 |
| Retrieved list does not support the reference answer | 2 | 12, 15 |
| Table evidence omitted by paragraph conversion | 1 | 16 |

Examples of direct alternatives:

- Case 6, human evaluation: official gold is the introduction. Retrieved rank 1 is the dedicated Human Evaluation and Analysis section, which explicitly describes the human evaluation and 19 annotators.
- Case 14, experimental languages: gold is the introduction. Retrieved rank 1 explicitly names German-English, Chinese-English and the experiments. The answer matches German, English and Chinese.
- Case 3, prior baseline: retrieved rank 4 explicitly compares with Baseline_1850K from BIBREF13, matching the reference.
- Case 9 illustrates ambiguity: the question asks generally how generated-text quality is evaluated; Top-5 contains quantitative and qualitative evaluation, while the annotation expects reconstruction and KL loss. It is not counted as equivalent.

A separate conversion issue was confirmed directly in `app/evaluation/qasper.py`: the converter skips evidence beginning with `FLOAT SELECTED`. Cases 10 and 16 each have a selected table in the original answer evidence. Case 10 is still answerable from an alternative paragraph; case 16's full multi-dataset accuracy answer requires the table. Case 7 has two raw evidence annotations corresponding to one mapped paragraph. These distinctions matter for explaining paragraph-level retrieval metrics.

Of the 16 targeted strict misses, at least six have clear alternative evidence under the assistant review. Counting just those six as an illustrative additional hit would move question-level Hit@5 from 54/74 to 60/74. This is not a recomputed Recall@5 or a validated correction: other cases were not reviewed and alternative labels are not human-adjudicated. It confirms that strict ID-match errors mix genuine retrieval/ranking errors and incomplete evidence annotation. It does not erase the independent negative results for Ontology.

Decision: preserve QASPER official metrics and present this separate answer-support audit as a limitation. Further ranking experiments should ideally use additional adjudicated alternative evidence or support-aware evaluation; if used for tuning, reserve new independently reviewed papers for evaluation. No production changes or test reruns were made.
