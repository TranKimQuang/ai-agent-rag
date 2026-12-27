"""One-shot paper-disjoint validation of the existing dataset-role method."""

import argparse
import json
import random
import re
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from app.evaluation.benchmark import evaluate_ranking
from app.evaluation.qasper import build_split, convert_qasper_paper
from app.models import ConceptLinkingMethod
from app.ontology.dataset_evidence import asks_for_dataset
from app.ontology.service import DEFAULT_ONTOLOGY_PATH, OntologyService
from app.rag.reranker import SentenceTransformerCrossEncoderReranker
from app.rag.retriever import InMemoryHybridRetriever, SentenceTransformerEncoder
from scripts.prepare_qasper_parquet_subset import parquet_row_to_original
from scripts.prepare_qasper_result_validation import EXPECTED_SOURCE_SHA256, file_sha256
from scripts.run_benchmark import load_dataset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evaluation/dataset_role_evidence_validation_v1"
DATA = OUT / "qasper_validation.json"
MANIFEST = OUT / "manifest.json"
SOURCE = ROOT / "output/qasper-protocol-source/qasper-train.parquet"
SEED = 20261225
PAPER_LIMIT = 20
PAPER_ID = re.compile(r"(?<![\d.])\d{4}\.\d{4,5}(?![\d.])")
LOCKED_FILES = (
    "app/ontology/dataset_evidence.py", "app/rag/retriever.py",
    "app/rag/reranker.py", "app/ontology/service.py",
    "ontology/document_qa.ttl", "scripts/validate_dataset_role.py",
)


def hashes():
    return {name: file_sha256(ROOT / name) for name in LOCKED_FILES}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare():
    if OUT.exists():
        raise FileExistsError("Validation packet already exists; refusing to overwrite")
    import pyarrow.parquet as pq

    assert file_sha256(SOURCE) == EXPECTED_SOURCE_SHA256
    # Conservative exclusion: even papers mentioned in older JSON artifacts
    # are excluded. No retrieval results or gold ranks are used in selection.
    excluded = set()
    for path in [*(ROOT / "evaluation").rglob("*.json"), *(ROOT / "results").rglob("*.json")]:
        excluded.update(PAPER_ID.findall(path.read_text(encoding="utf-8-sig", errors="replace")))
    payload = dict(parquet_row_to_original(row) for row in pq.read_table(SOURCE).to_pylist())
    ids = sorted(set(payload) - excluded)
    random.Random(SEED).shuffle(ids)
    selected = []
    for paper_id in ids:
        paper = convert_qasper_paper(paper_id, payload[paper_id], max_questions=10000)
        eligible = [q for q in paper.questions if asks_for_dataset(str(q["query"]))]
        if eligible:
            selected.append(replace(paper, questions=eligible[:1]))
        if len(selected) == PAPER_LIMIT:
            break
    if not selected:
        raise RuntimeError("No eligible paper-disjoint dataset-target questions")
    split = build_split(selected, split="dataset_role_evidence_validation_v1")
    selected_ids = set(split["metadata"]["paper_ids"])
    assert not (selected_ids & excluded)
    OUT.mkdir(parents=True)
    write_json(DATA, split)
    write_json(MANIFEST, {
        "protocol": "Dataset-role paper-disjoint validation; one eligible question per paper",
        "source_sha256": EXPECTED_SOURCE_SHA256, "selection_seed": SEED,
        "excluded_paper_count": len(set(payload) & excluded),
        "remaining_source_papers": len(ids),
        "overlap": [], "papers": len(selected), "questions": len(split["questions"]),
        "dataset_sha256": file_sha256(DATA), "locked_files_sha256": hashes(),
        "config": {"candidate_depth": 20, "ontology_cap": 0.10,
                   "embedding": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                   "reranker": "cross-encoder/ms-marco-MiniLM-L6-v2",
                   "query_threshold": 0.55, "chunk_threshold": 0.65, "phrase_linking": True},
        "policy": "Question-only target selection plus annotated evidence availability. Compare paired ranking once. No previously used papers. No result-based tuning.",
    })
    print(f"Prepared {len(selected)} papers/questions; excluded {len(set(payload) & excluded)} prior source papers.", flush=True)


def run():
    result_path = OUT / "results.json"
    if result_path.exists():
        raise FileExistsError("Validation already evaluated; refusing to overwrite")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest["locked_files_sha256"] == hashes()
    assert manifest["dataset_sha256"] == file_sha256(DATA)
    chunks, questions = load_dataset(DATA)
    encoder = SentenceTransformerEncoder()
    ontology = OntologyService(
        semantic_encoder=encoder, linking_method=ConceptLinkingMethod.HYBRID,
        linking_threshold=0.65, query_linking_threshold=0.55, query_phrase_linking=True,
    )
    chunks, _ = ontology.index_chunks(chunks)
    retriever = InMemoryHybridRetriever(
        semantic_encoder=encoder, ontology_service=ontology,
        cross_encoder_reranker=SentenceTransformerCrossEncoderReranker(),
    )
    retriever.add(chunks)
    print(f"Indexed {len(chunks)} chunks", flush=True)
    rows = []
    start = perf_counter()
    for i, q in enumerate(questions, 1):
        pool = retriever._rank_hybrid_candidates(q.query, 20, q.document_id)
        plain, role = retriever.rank_evidence_pair(q.query, 5, q.document_id, role_aware=True)
        ids = [item.chunk_id for item in pool]
        assert all(item.chunk_id in ids for item in plain + role)
        rows.append({
            "question_id": q.question_id, "paper": q.document_id, "query": q.query,
            "gold": sorted(q.relevant_chunk_ids), "pool": ids,
            "rankings": {"hybrid": ids[:5], "cross_encoder": [r.chunk_id for r in plain],
                         "dataset_role": [r.chunk_id for r in role]},
            "role_candidates": [{"chunk_id": r.chunk_id, "score": r.ontology_score,
                                 "explanation": r.ontology_explanation,
                                 "evidence_path": [edge.model_dump() for edge in r.evidence_path]}
                                for r in role],
        })
        print(f"{i}/{len(questions)}", flush=True)
    summary = {}
    for method in rows[0]["rankings"]:
        values = [evaluate_ranking(r["rankings"][method], set(r["gold"]), k=5) for r in rows]
        summary[method] = {"recall@5": sum(m.recall_at_k for m in values) / len(rows),
                           "mrr@5": sum(m.reciprocal_rank for m in values) / len(rows),
                           "ndcg@5": sum(m.ndcg_at_k for m in values) / len(rows),
                           "hit5": sum(m.reciprocal_rank > 0 for m in values)}
    def first_rank(row, method):
        return next((i for i, item in enumerate(row["rankings"][method], 1) if item in row["gold"]), 6)
    pairs = [(first_rank(r, "cross_encoder"), first_rank(r, "dataset_role")) for r in rows]
    report = {"dataset_sha256": manifest["dataset_sha256"], "summary": summary,
              "pairwise": {"better": sum(b < a for a, b in pairs), "worse": sum(b > a for a, b in pairs),
                           "same": sum(a == b for a, b in pairs)},
              "candidate_hit": sum(bool(set(r["gold"]) & set(r["pool"])) for r in rows),
              "elapsed_seconds": perf_counter() - start, "rows": rows}
    write_json(result_path, report)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["prepare", "run"])
    args = parser.parse_args()
    (prepare if args.phase == "prepare" else run)()
