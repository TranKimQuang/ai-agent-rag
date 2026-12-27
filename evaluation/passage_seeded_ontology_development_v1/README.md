# Passage-seeded Ontology candidate retrieval

## Research rationale

The prior development diagnostic found gold evidence in the 20-candidate Hybrid pool for 68/74 questions. Of the 22 Top-5 zero-hit cases, 16 already had a gold candidate in that pool, and six had none. Existing direct concept-graph and Result-graph candidate sources added no gold evidence outside the pool. The new experiment therefore starts graph traversal at high-ranked passages rather than depending solely on a query concept match.

Relevant research:

- HippoRAG 2, ICML 2025, combines passage and fact seeds with personalized PageRank over phrase/passage nodes. The useful idea here is graph propagation from passages already retrieved, not a replacement of the current OWL schema. Paper: https://proceedings.mlr.press/v267/gutierrez25a.html; repository: https://github.com/OSU-NLP-Group/HippoRAG; implementation: https://github.com/OSU-NLP-Group/HippoRAG/blob/main/src/hipporag/HippoRAG.py.
- Knowledge Guided Text Retrieval and Reading for Open Domain Question Answering uses knowledge-guided passage graphs to improve coverage, motivating the passage-to-passage adjacency control. Paper: https://arxiv.org/abs/1911.03868.
- LightRAG, Findings of EMNLP 2025, combines retrieval over entity/relation knowledge with text, motivating comparison of typed concept edges and structural passage edges. Its graph construction and query keyword generation are broader than this experiment. Paper: https://aclanthology.org/2025.findings-emnlp.568/; repository: https://github.com/HKUDS/LightRAG.
- G-Retriever, NeurIPS 2024, optimizes a connected evidence subgraph using prize-collecting Steiner trees. It is targeted at textual graph QA; it is a potential later comparison if graph reachability improves. Paper: https://proceedings.neurips.cc/paper_files/paper/2024/hash/efaf1c9726648c8ba363a5c927440529-Abstract.html; repository: https://github.com/XiaoxinHe/G-Retriever.

## Protocol

Use only opened QASPER development v10, 74 questions, 824 passages, 20 papers. Check the existing dataset SHA-256. No generation, external model API, new vocabulary or protected test data.

Keep the original Hybrid 20 candidates and add up to five candidates (or fewer if a paper contains fewer). Compare equal-size extra budgets: deeper Hybrid, passage adjacency PPR, typed Ontology PPR, and adjacency + Ontology PPR. PPR starts from the top five Hybrid passages with normalized reciprocal rank weights, damping 0.85. Graphs are scoped to one paper, use existing chunk/mentionsConcept and result/evidence/dimension RDF facts, and only connect Ontology concept relations whose endpoints appear in that paper. Structural adjacency connects consecutive passages. Passage-to-concept and typed Result edges have weight 1; local concept relation weights are 0.5. If a graph returns fewer than five candidates, fill with extra Hybrid candidates. Score the union once with the existing text-only cross-encoder and sort each candidate pool independently. No tuning against the final test and no change to runtime defaults.

Candidate hit count, macro recall, newly added gold IDs, questions rescued outside base candidate pool, and final Recall/MRR/nDCG@5 are measured separately. Candidate recall is the primary focus; graph reachability paths are descriptive, never automatic proof of answer support.

Reproduce from repository root: `python -m scripts.benchmark_passage_seeded_ontology`.

## Development results

| Candidate pool, then same cross-encoder | Hit in pool (74) | Candidate Recall | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| Hybrid 20 | 68 | 0.8833 | 0.6455 | 0.3995 | 0.4537 |
| Hybrid 25 | 70 | 0.9387 | 0.6441 | 0.3995 | 0.4517 |
| Hybrid 20 + adjacency | 69 | 0.9279 | 0.6455 | 0.3995 | 0.4537 |
| Hybrid 20 + Ontology | 70 | 0.9250 | 0.6590 | 0.4041 | 0.4605 |
| Hybrid 20 + adjacency + Ontology | 69 | 0.9178 | 0.6455 | 0.3995 | 0.4537 |

The Ontology-only expansion directly added six gold IDs across four questions. Two questions had gold IDs outside the expanded Hybrid 25 pool. Only one of those questions had a new gold in Top-5; the other retained its prior evidence in the candidate pool and the added gold was not ranked in Top-5. The candidate recall of the ontology method is below that of deeper Hybrid, while reranking Recall@5 is 0.0149 higher. Average improvements are modest and untested for significance here.

Example: `What corpora is used?` (paper 1911.03154). Hybrid 20 and 25 both miss `qasper:1911.03154:s0:p2`. The second Hybrid seed `qasper:1911.03154:s7:p3` mentions the paper-scoped Metric BLEU. Its existing RDF `mentionsConcept` connection leads to the gold introduction paragraph, which also contains BLEU and specifies IWSLT16 and other corpora; the shared cross-encoder ranks that paragraph third. This path identifies a real candidate-recovery event, not a semantic claim that BLEU implies a dataset. Another new candidate for a baseline question in paper 1810.05334 was reached via TextSummarization but stayed outside Top-5.

Runtime of the paired benchmark was 167.1 seconds after indexing. No production code/config was changed. The candidate expansion is being checked once on a new paper-disjoint validation; no tuning from those results.
