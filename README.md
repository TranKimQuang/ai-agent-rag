# AI Agent + RAG

Document-grounded scientific question answering using Hybrid RAG, Selective
Ontology and claim-level citation verification.

Research status and reproducibility:

- `FINAL_EXPERIMENT_SUMMARY.md`: consolidated results, including the locked final
  retrieval test, extraction pilot, independent claim verification and prior
  unsuccessful retrieval experiments, oracle diagnostics, evidence-label audit,
  MiniCheck Claim Recall, and the 55-paper Multi-hop GraphRAG diagnostic (sections 11–15).
- `PROJECT_PROGRESS.md`: chronological implementation and submission history.
- `PROJECT_FINISH_PLAN.md`: scope of the submitted thesis milestone and next
  technical closure.
- `SELECTIVE_ONTOLOGY_METHOD.md`: locked gate definition and pseudo-code.
- `MULTIHOP_GRAPHRAG_METHOD.md`: experimental method, ablation and 55-paper results.
- `LOCAL_LLM.md`: model routing and reproducible local configuration.

Technical freeze (27 December 2026): the locked final retrieval test and runtime
configuration are preserved. Post-final retrieval variants are research artifacts;
none have demonstrated sufficient independent gains to replace the main method.
Experimental results and provenance are under `evaluation/`. Optional research
models are only needed for their corresponding experiments.

## Development setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` to view the API documentation.

## Step 1: PDF retrieval

The first RAG pipeline stores its index in memory:

1. `POST /documents` extracts text from a PDF and splits each page into overlapping chunks.
2. The chunks are indexed with BM25 keyword retrieval.
3. `GET /search?q=...` returns matching chunks with their filename, page, and score.

Upload a PDF from PowerShell:

```powershell
$pdf = [System.IO.File]::ReadAllBytes("C:\path\to\document.pdf")
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/documents" `
  -Method Post `
  -ContentType "application/pdf" `
  -Headers @{ "X-Filename" = "document.pdf" } `
  -Body $pdf
```

Search the indexed document:

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/search?q=keyword&limit=5"
```

The index is intentionally temporary at this stage and is cleared whenever the server restarts.

## Step 2: Semantic and hybrid retrieval

The search endpoint supports sixteen methods:

- `bm25`: exact keyword retrieval.
- `semantic`: meaning-based retrieval with multilingual sentence embeddings.
- `hybrid`: combines both rankings with Reciprocal Rank Fusion (default).
- `hybrid_ontology_expansion`: Hybrid with Ontology query expansion only.
- `hybrid_ontology_rerank`: Hybrid with Ontology re-ranking only.
- `hybrid_ontology`: Hybrid with both query expansion and Ontology re-ranking.
- `hybrid_selective_ontology`: primary method; applies Ontology re-ranking only
  when the locked confidence gate reaches `0.85`, otherwise preserves Hybrid.
- `result_graph`: structured retrieval through verified Result evidence paths.
- `hybrid_result_graph`: RRF fusion of Hybrid and Result Graph candidates.
- `hybrid_ontology_graph`: experimental Hybrid + exact concept-to-chunk graph candidates.
- `hybrid_confidence_ontology_graph` and `hybrid_confidence_result_graph`:
  experimental bounded graph bonuses weighted by graph score and text relevance.
  Development results are in `evaluation/confidence_graph_development_v1/`;
  these methods are not the default for Answer Agent.
- `hybrid_cross_encoder` and `hybrid_evidence_ontology`: paired experimental
  evidence ranking on the same Hybrid candidate pool, respectively text-only
  and with a bounded ontology/Result-path signal. See
  `evaluation/evidence_ranking_development_v1/`.
- `hybrid_role_evidence`: experimental dataset-target ranking with a separate
  paper-scoped dataset evidence path, including Experimental Setup. Other
  query targets retain cross-encoder ranking. See
  `evaluation/dataset_role_evidence_replay_v1/`.
- `hybrid_ontology_cross_encoder`: experimental second-stage cross-encoder re-ranking.

The embedding model is loaded lazily on CPU when semantic or hybrid search is used for the first
time. The first request can therefore take longer while the model is downloaded and initialized.

```powershell
# Keyword search
Invoke-RestMethod "http://127.0.0.1:8000/search?q=BM25&method=bm25&limit=5"

# Meaning-based search
Invoke-RestMethod "http://127.0.0.1:8000/search?q=tim%20kiem%20theo%20y%20nghia&method=semantic&limit=5"

# Primary Selective Ontology search
Invoke-RestMethod "http://127.0.0.1:8000/search?q=tim%20kiem%20tai%20lieu&method=hybrid_selective_ontology&limit=5"
```

## Step 3: Ontology foundation and v2 research model

The first ontology version is stored in `ontology/document_qa.ttl`. It defines core AI/NLP
resources such as papers, chunks, research tasks, methods, datasets, and metrics. Ontology v2
also models authorship, structured citations, and experiment results. A `Result` connects the
evaluated method/model, dataset, metric, numeric value, and supporting evidence instead of
attaching a metric directly to a paper. Inverse properties and explicit domain/range constraints
make these relations usable for inference and validation.

The API currently exposes read-only inspection endpoints:

```powershell
# Count classes, properties, and sample individuals
Invoke-RestMethod "http://127.0.0.1:8000/ontology/summary"

# Inspect incoming and outgoing relations for a named concept
Invoke-RestMethod "http://127.0.0.1:8000/ontology/concepts/QASPER" |
  ConvertTo-Json -Depth 5
```

This stage validates the knowledge model independently. The next stage will recognize ontology
concepts in document chunks and use those relations to expand and re-rank hybrid-search results.

## Step 4: Ontology-aware retrieval

The final `hybrid_selective_ontology` method connects the ontology to retrieval
through a conservative gate:

1. Recognize concepts and aliases in the question.
2. Expand the query with synonyms and directly related/broader/narrower concepts.
3. Run BM25 and semantic retrieval, then combine them with RRF.
4. Calculate an Ontology score from concepts found in each candidate chunk.
5. Compute Ontology confidence from six declared features. Apply weight `0.05`
   only when confidence reaches the validation-selected threshold `0.85`;
   otherwise keep the Hybrid ranking.
6. Return the score breakdown, gate decision and explanation.

```powershell
# Inspect query expansion without running retrieval
Invoke-RestMethod `
  "http://127.0.0.1:8000/ontology/expand?q=hoi%20dap" |
  ConvertTo-Json -Depth 5

# Run the primary Selective Ontology retrieval
Invoke-RestMethod `
  "http://127.0.0.1:8000/search?q=information%20retrieval&method=hybrid_selective_ontology&limit=5" |
  ConvertTo-Json -Depth 5
```

The ontology schema is available in both Turtle (`ontology/document_qa.ttl`) and RDF/XML
(`ontology/document_qa.owl`). Example competency questions and SPARQL queries are stored in the
same directory. This remains a small proof of concept; the next step is to create concept links
from real PDF chunks and prepare a labelled evaluation set.

The project also maps a deliberately small subset of local topics to Computer Science Ontology
v3.5 resources with `skos:exactMatch`: Information Retrieval, Natural Language Processing,
Question Answering, Retrieval-Augmented Generation, and Semantic Search. Mapping decisions and
official sources are documented in `ontology/CSO_MAPPING.md`; the full CSO is not imported.

Concept linking can be inspected with three explicit strategies: `alias` (exact aliases),
`semantic` (embedding similarity), and `hybrid` (the union, with exact aliases taking priority):

```powershell
Invoke-RestMethod `
  "http://127.0.0.1:8000/ontology/concept-linking?q=retrieves%20external%20evidence%20before%20answering&method=semantic&threshold=0.40" |
  ConvertTo-Json -Depth 5
```

Run the development comparison with:

```powershell
python -m scripts.run_concept_linking_benchmark
```

This writes Precision, Recall, F1, and exact-match scores to
`results/concept_linking_benchmark.json`. The included six-example dataset is a pipeline fixture,
not final thesis evidence; it must later be replaced with manually labelled QASPER text.

## Step 5: Chunk concept indexing and benchmark

When a PDF is uploaded, detected concepts are now attached to each chunk and written into the
in-memory knowledge graph as `Chunk -> mentionsConcept -> Concept` triples. The ingest response
includes `concept_links`, which reports how many links were created.

The application and benchmark pipeline use hybrid concept linking: exact aliases remain the
strongest signal, while multilingual sentence embeddings can link paraphrases that do not appear
in the alias list. Chunk texts are encoded as one batch and share the same embedding encoder as
semantic retrieval. The current v3 development configuration uses threshold `0.65`, re-ranking
weight `0.05`, and disables query expansion in the locked retrieval path because expansion caused
query drift.

A reproducible benchmark runner compares BM25 and Semantic retrieval plus the four ablation
configurations Hybrid, Hybrid + Expansion, Hybrid + Re-ranking, and Hybrid + both Ontology
components. It reports Precision@k, Recall@k, MRR, and nDCG@k:

```powershell
python -m scripts.run_benchmark --dataset evaluation/sample_benchmark.json --k-values 1 3 5
```

Summary results are written to `results/retrieval_benchmark.json` and
`results/retrieval_benchmark.csv`. The runner also creates a per-question result file and
`results/ontology_rank_changes.csv`, which directly compares the gold-evidence rank before and
after Ontology re-ranking. The included dataset is only a development fixture; do not use its
scores as final thesis evidence.

On the 72-question QASPER-train development split, semantic concept linking raised Ontology
re-ranking over plain Hybrid at `k=5`: Recall `0.2037 -> 0.2176`, MRR `0.1648 -> 0.1764`, and
nDCG `0.1576 -> 0.1697`. Expansion variants were worse and remain disabled. These are model
development results, not final held-out thesis results.

A deterministic real-data subset of official QASPER v0.3 is stored under `evaluation/qasper`.
It contains 20 papers and 75 evidence-labelled questions split by paper into validation and test.
See `evaluation/qasper/README.md` for provenance, checksum, limitations, and reproduction steps.

Generate the controlled sixteen-page PDF fixture and its twenty-four-question benchmark with:

```powershell
python -m scripts.create_benchmark_pdf
```

The PDF is saved to `output/pdf/tai-lieu-kiem-thu-ontology-rag.pdf`, and its labelled benchmark
is saved to `evaluation/pdf_benchmark.json`.

## Checks

```powershell
ruff check .
pytest -q
```

## Step 6: Agent orchestration and evidence gate

`POST /ask` now coordinates document-scoped Ontology-aware retrieval, evidence validation,
answer generation, and citation validation. Its locked retrieval path uses Hybrid + Ontology
re-ranking without query expansion. The runtime default is Selective Ontology with weight
`0.05` and gate threshold `0.85`, matching the validation-locked final configuration.
The default `/ask` runtime uses a local intent router: extractive fast path when applicable,
`OLLAMA_SIMPLE_MODEL=qwen3:4b` for simple questions and `OLLAMA_MODEL=qwen3:8b` for complex questions.
Claim-level verification uses the same intent routing; the optional whole-answer verifier defaults to the simple model.
For a 4B-only demo on limited hardware, set both model variables to `qwen3:4b` before launching the API.
The 55-question experiment used Qwen3:4b for every mode, including generation and verification.
All these paths use local Ollama; no paid generation API is required. Set `ANSWER_BACKEND=extractive` and
`ANSWER_SUPPORT_CHECK=off` when a deterministic no-LLM test mode is needed.

For local LLM answers, `ANSWER_SUPPORT_CHECK=ollama` keeps the original
whole-answer verifier. `ANSWER_SUPPORT_CHECK=ollama_claim` verifies every generated
claim only against that claim's own cited sentences. After verification, unsupported
claims are removed while directly supported claims and their citations are preserved;
the Agent refuses only when no verified claim remains. Claim-level verification is the
demo default. Claim repair is attempted only when the first verification leaves no
supported claim, avoiding an extra LLM call for partially supported answers. Both verifier
modes require `ANSWER_BACKEND=ollama`.

```powershell
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/ask" `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"question":"QA thuộc lĩnh vực NLP như thế nào?","limit":5,"document_id":"id-returned-by-upload"}' |
  ConvertTo-Json -Depth 6
```

The demo keeps exactly one active PDF index. Uploading a new PDF atomically replaces the old
retriever, ontology links and Agent runtime, so evidence from a previous document cannot leak
into the next answer. The content-derived `document_id` stays stable when the same PDF is
indexed again and reconnects it to its local question history.

The `/ask` response also includes the ranked `evidence` used by the Agent. The web interface
uses it to show the Selective Ontology gate decision, score features, verified evidence paths,
and the full Agent trace. PDFs uploaded in the current server session can be opened at
`GET /documents/{document_id}/pdf#page={page}` so each citation links to its source page.

Every `/ask` attempt is also appended locally to `debug/query_history.jsonl`. Each JSONL record
keeps the request, elapsed time, answer or error, citations, ranked evidence and Agent trace so
manual failures can be reproduced after a server restart. The file is intentionally ignored by
Git. Open `GET /debug/history?limit=50` for recent records or use the **Tải lịch sử test/debug**
link in the web interface to download the complete history.

The web interface defaults to **Chế độ người dùng**, where technical scores, gate features and
the full trace are folded away. **Chế độ debug** exposes those diagnostics. `POST /ask/stream`
returns newline-delimited progress events emitted by the real retrieval, evidence-gate,
generation and claim-verification stages; it does not animate a fabricated timer. Recent
questions are available per active PDF through `GET /history`, and the three-state feedback
control writes `correct`, `incomplete` or `incorrect` records without modifying the answer.
The history drawer supports clearing the active document’s questions, feedback and answer cache
through `DELETE /history?document_id=...`. Result Graph evidence paths are displayed as a
subject–relation–object table, with the original RDF URIs available in an expandable section.

If evidence is weak, the Agent returns `insufficient_evidence` and does not call the answer
generator. The extractive fallback and the default Ollama generator share the same evidence
gate, citations, and orchestration trace. List questions also require evidence that explicitly
enumerates the requested items instead of merely sharing the same topic.

Evidence-gate thresholds are selected only from paper-separated QASPER development data. The
calibration includes deterministic wrong-paper negatives and an internal verification half;
it does not use held-out data. See `EVIDENCE_GATE_CALIBRATION.md` for metrics, limitations and
the reproduction command. The local Qwen3 generator and the 4B/8B runtime trade-off are
documented in `LOCAL_LLM.md`.

The first answer-generation baseline on official QASPER references is documented in
`QASPER_ANSWER_EVALUATION.md`. Its runner calculates normalized Answer-F1, Evidence-F1 and
citation precision/recall for answerable and naturally unanswerable development questions:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_qasper_answers `
  --source C:\path\to\qasper-train-v0.3.json `
  --answerable 20 --unanswerable 5
```

An optional second-stage cross-encoder is available as the separate search
method `hybrid_ontology_cross_encoder`. It reranks 20 Hybrid + Ontology
candidates before returning the requested top results. The Agent deliberately
keeps the cross-encoder opt-in because development evaluation improved retrieval
and citation metrics but not end-to-end Answer-F1. To run an explicit ablation:

```powershell
$env:AGENT_RETRIEVAL_METHOD = "hybrid_ontology_cross_encoder"
$env:RERANKER_DEVICE = "cpu"
python -m uvicorn app.main:app --reload
```

See `CROSS_ENCODER_RERANKER.md` for the fair same-prompt comparison and its
limitations.

For answer-quality diagnosis, semantic similarity can be calculated alongside
token F1 and a UTF-8 CSV manual-review sheet can be exported:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_answer_semantics `
  --input results\qasper_answer_evaluation_TIMESTAMP.json
```

Semantic similarity is only a review-prioritization proxy. Human answer
correctness and citation support remain separate labels; see
`ANSWER_SEMANTIC_REVIEW.md`.

## Experimental Multi-hop GraphRAG

The condition-level prototype is exposed separately from the default Answer Agent at `POST /experiments/multihop/ask`, after indexing an active PDF.

```json
{"question":"Does model A outperform model B on dataset X?","mode":"constrained","limit":5}
```

The six modes are `hybrid_ce`, `selective`, `decomposed`, `unconstrained`, `constrained`, and `constrained_no_coverage`. They share a 25-candidate Hybrid budget and at most five evidence chunks. Experimental generation, verification and synthesis use the configured `OLLAMA_SIMPLE_MODEL` (default `qwen3:4b`). The response exposes subquestions, per-condition citations, missing-condition IDs, graph paths and synthesis coverage. A simple question falls back to Hybrid+Cross-encoder. Only source text is passed to claim verification; graph paths are reported separately.

The experimental API uses exact source-grounded mention paths for ordinary uploaded PDFs; validated result graphs can be supplied to the offline experimental retriever. Full automatic validated result extraction and table-cell integration for every PDF remain limited. The method has passed controlled smoke checks and a 55-paper diagnostic; independent human adjudication is pending. See `MULTIHOP_GRAPHRAG_METHOD.md`.

The 55-paper diagnostic is complete: see [Multi-hop method and results](MULTIHOP_GRAPHRAG_METHOD.md) and `evaluation/multihop_55_comparison_v1/`. With the shared 25-candidate pool and top-5 limit, constrained GraphRAG matches Hybrid+CE Recall@5 (0.4378) and has lower overall Answer F1 (0.2445 vs 0.2647). Selective has F1 0.2868 in this diagnostic. The graph contribution has not demonstrated a reliable gain. The 55 questions use original QASPER labels; independent review, table-cell evidence and human path correctness remain pending. The existing final test and production default remain frozen.
