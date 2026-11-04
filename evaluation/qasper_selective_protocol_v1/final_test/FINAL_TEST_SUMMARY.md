# One-time final-test results

Evaluation date: 2026-11-04  
Execution commit: `e11124f7f1542916ff6092c7e62b830d812bf421`

The final split contains 20 papers, 1,039 chunks and 28 evidence-labelled
questions. Its SHA-256 matched the sealed manifest before evaluation. The split
was evaluated once after all configurations were locked on validation.

## Selective Ontology-aware Retrieval

| Method | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|
| Hybrid | 0.4286 | 0.3286 | 0.3303 |
| Hybrid + fixed Ontology re-ranking | 0.4286 | 0.3315 | 0.3318 |
| Hybrid + Selective Ontology (`tau=0.85`) | 0.4286 | 0.3315 | 0.3318 |

The Selective gate intervened on 2/28 questions (7.14%). It improved one gold
rank within Top-5, worsened none and lost none. The gain over Hybrid is small:
Recall@5 is unchanged, while MRR@5 and nDCG@5 increase by about 0.0030 and
0.0015 respectively. This supports a conservative conclusion, not a claim of a
large retrieval improvement.

## Result Graph ablation

Nine questions from eight papers were preselected using question text only. The
selector did not inspect answers, gold evidence or retrieval ranks.

| Method | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|
| Hybrid | 0.2778 | 0.2778 | 0.2134 |
| Result Graph | 0.0000 | 0.0000 | 0.0000 |
| Hybrid + Result Graph | 0.2222 | 0.2500 | 0.1841 |

Verified graph paths existed for 3/9 questions, but none reached a gold evidence
chunk at Top-5. Result Graph therefore remains an explainable prototype and an
error-analysis instrument. It is not selected as the final retriever.

## Final decision

- Hybrid remains the primary general retrieval baseline.
- Selective Ontology is retained as a safe, low-intervention extension with a
  very small final-test improvement.
- Fixed Ontology and Selective Ontology tie on this final split; the advantage of
  Selective Ontology is explicit intervention control, not higher final metrics.
- Result Graph exposes verifiable RDF paths, but its extraction/coverage is not
  yet strong enough to improve retrieval on unseen papers.
- No parameter will be changed or re-evaluated on this final split.
