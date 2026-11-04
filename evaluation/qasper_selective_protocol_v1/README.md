# QASPER Selective Ontology protocol v1

This protocol excludes every paper used by the earlier QASPER protocols. Paper selection is deterministic and paper-disjoint.

- Selection seed: `20261030`.
- Excluded prior papers: 470.
- Evidence-labelled questions per paper: minimum 1, maximum 5.
- The minimum is one because only five unseen train papers still had at least three evidence-labelled questions after all prior datasets were excluded.

## Split summary

- development: 20 papers, 1058 chunks, 31 evidence-labelled questions; status `available`.
- validation: 20 papers, 1072 chunks, 31 evidence-labelled questions; status `available`.
- final_test: 20 papers, 1039 chunks, 28 evidence-labelled questions; status `sealed_not_evaluated`.

## Usage policy

- Development may be used for error analysis and method development.
- Validation may be used for selecting thresholds and configurations.
- Final test is sealed and has not been evaluated. Commit the frozen configuration before running it once.

See `protocol_manifest.json` for counts, SHA-256 hashes and the selection seed.
