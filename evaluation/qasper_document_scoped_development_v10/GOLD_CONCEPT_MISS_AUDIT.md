# Development v10: audit of the 16 zero-hit cases without gold concepts

This is a qualitative diagnostic on previously opened development evidence.
It uses the 16 cases identified by ontology_oracle_diagnostic.json, in dataset
order. It is an assistant review, not human gold or a new benchmark. Historical
coverage is from query_threshold_055_coverage.json; current vocabulary may
differ from the historical version.

Prior work already reviewed missing links and relations (v16 CONCEPT_ERROR_AUDIT
and v17 concept error audit). The new restriction here is to Hybrid zero-hit
cases with no gold concept, to assess whether graph retrieval could help.

| Case | Question focus | Evidence cue | Primary diagnostic hypothesis |
|---:|---|---|---|
| 1 | Performance measurement | Mean values over four evaluators, formula placeholders | Generic experiment role, evidence normalization |
| 2 | Four QA systems | WDAqua, QAKiS, gAnswer, Platypus | Paper-specific system entities |
| 3 | BERT objective comparison | Conditional BERT augmentation and accuracy | Model/method comparison with paper-specific variant |
| 4 | Human evaluation | Manual evaluation for En-It | Evaluation protocol and result relation |
| 5 | Difference from state of the art | FlowSeq, BLEU and baseline table reference | Result/baseline relation, table evidence |
| 6 | Three NMT datasets | WMT2014, WMT2016, IWSLT-2014 | Dataset identity and experiment relation |
| 7 | Domain-specific knowledge | Amazon review domains and category split | Domain definition and dataset context |
| 8 | Baselines | SAW Reader, AS Reader and WHU results | Paper-specific model/baseline relation |
| 9 | Text quality evaluation | Reconstruction loss and KL loss | Metric role; check whether gold passage fully answers |
| 10 | Hirability definition | Recruiter ratings and binary label construction | Domain-specific definition/context |
| 11 | Ethics | Fairness, bias and adversarial learning | Ethics discussion/research scope |
| 12 | Classifier assists annotation | Confidence filtering and manual reannotation | Workflow relation and threshold |
| 13 | Future improvement | Twitter language, reasoning and irony detection | Error analysis/recommendation |
| 14 | Error types | Three distinct conditions for correct inference | Error taxonomy, multi-evidence wording |
| 15 | Languages | DE-EN, EN-DE and ZH-EN | Language-pair experiment relation |
| 16 | Corpora | IWSLT16, WMT15, NIST | Dataset identity and experiment relation |

Tentative groups by question intent (mutually exclusive, not gold labels):
- Experiment roles and paper-specific entities: 10/16 (1–6, 8–9, 15–16).
- Domain definitions/context: 2/16 (7, 10).
- Ethics, workflow and error analysis: 4/16 (11–14).

The experiment group suggests that simply adding global AI/NLP topic labels
would be insufficient: the question asks for a role within a particular
paper. Case 6 and cases 15–16 illustrate the need to associate datasets and
language pairs with the experiment. Cases 3–5 and 8 require linking a model
to its comparison or evaluation result. Case 1 also has formula placeholders.
These are hypotheses, not proof of the historical linker failure for each case.

The project already attempted generic entity-type bonuses and Result Graph,
so another generic bonus or vocabulary expansion is not justified by this
audit alone. A discriminating next measurement is candidate recall by intent
before fusion, followed by checking whether the existing structured extraction
pipeline produces the required role/evidence edges on development papers.
Use the same development set for diagnosis and reserve separate papers for
any subsequent validation. No protected test was read or rerun.
