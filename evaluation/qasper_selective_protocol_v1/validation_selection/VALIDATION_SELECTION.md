# Selective Ontology validation selection

- Questions: 31
- Chunks: 1072
- Dataset SHA-256: `b25969ce254705fd7ff9a32da6d94ccb6c15948a89d44c1530b23858769b8991`
- Fixed Ontology weight: `0.05`
- Selected gate threshold: `0.85`
- Final test remains sealed and was not loaded by this script.

## Baselines

```json
{
  "hybrid": {
    "questions": 31.0,
    "precision@5": 0.12903225806451613,
    "recall@5": 0.4811827956989247,
    "mrr@5": 0.3704301075268817,
    "ndcg@5": 0.37650558910427584
  },
  "hybrid_ontology_rerank": {
    "questions": 31.0,
    "precision@5": 0.12903225806451613,
    "recall@5": 0.4811827956989247,
    "mrr@5": 0.3704301075268817,
    "ndcg@5": 0.37650558910427584
  }
}
```

## Threshold sweep

| Threshold | Recall@5 | MRR@5 | nDCG@5 | Intervention | Rescued | Worsened | Lost |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.55 | 0.4812 | 0.3704 | 0.3765 | 0.0323 | 0 | 0 | 0 |
| 0.60 | 0.4812 | 0.3704 | 0.3765 | 0.0323 | 0 | 0 | 0 |
| 0.65 | 0.4812 | 0.3704 | 0.3765 | 0.0323 | 0 | 0 | 0 |
| 0.70 | 0.4812 | 0.3704 | 0.3765 | 0.0000 | 0 | 0 | 0 |
| 0.75 | 0.4812 | 0.3704 | 0.3765 | 0.0000 | 0 | 0 | 0 |
| 0.80 | 0.4812 | 0.3704 | 0.3765 | 0.0000 | 0 | 0 | 0 |
| 0.85 | 0.4812 | 0.3704 | 0.3765 | 0.0000 | 0 | 0 | 0 |
