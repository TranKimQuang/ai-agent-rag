"""Frozen 55-question experimental comparison using original QASPER references."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter

from app.agent.multihop import MultiHopQuestionAgent, OllamaMultiHopSynthesis
from app.agent.ollama import OllamaAnswerGenerator, OllamaClaimSupportVerifier
from app.evaluation.benchmark import evaluate_ranking
from app.evaluation.qasper_answers import token_f1
from app.models import Chunk, ConceptLinkingMethod, SearchResult
from app.ontology.service import DEFAULT_ONTOLOGY_PATH, OntologyService
from app.rag.multihop import EvidenceCondition, EvidenceEdge
from app.rag.multihop_runtime import MultiHopMode, MultiHopRetriever, MultiHopSelection
from app.rag.query_decomposition import OllamaQueryDecomposer
from app.rag.reranker import SentenceTransformerCrossEncoderReranker
from app.rag.retriever import InMemoryHybridRetriever, SentenceTransformerEncoder

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "evaluation/multihop_graph_independent_review_v1"
SOURCE = PACK / "candidate_review_dataset.json"
OUT = ROOT / "evaluation/multihop_55_comparison_v1"
FINAL = ROOT / "evaluation/qasper_selective_protocol_v1/final_test/selective_ontology_final_once.json"
FINAL_HASH = "2a69d4709d4d2e2af98ab3cc58a6762f6c6aee8529e81a09a848f52c1b794796"
MODES = tuple(MultiHopMode)
MODEL = "qwen3:4b"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen():
    manifest = json.loads((PACK / "manifest.json").read_text(encoding="utf-8"))
    if sha(SOURCE) != manifest["dataset_sha256"] or sha(PACK / "independent_review.csv") != manifest["review_csv_sha256"]:
        raise ValueError("Original 55-question packet changed")
    if sha(FINAL) != FINAL_HASH:
        raise ValueError("Old final test changed")
    dataset = json.loads(SOURCE.read_text(encoding="utf-8"))
    papers = {q["paper_id"] for q in dataset["questions"]}
    if len(dataset["questions"]) != 55 or len(papers) != 55:
        raise ValueError("Expected 55 questions in disjoint papers")
    trained = json.loads((ROOT / "evaluation/minilm_hard_negative_development_v1/manifest.json").read_text(encoding="utf-8"))
    calibration = json.loads((ROOT / "evaluation/ontology_ltr_development_v1/manifest.json").read_text(encoding="utf-8"))
    if papers & set(trained["train_papers"] + trained["internal_papers"] + calibration["calibration_papers"]):
        raise ValueError("Evaluation papers overlap supervised experiments")
    return dataset


class CachedScorer:
    def __init__(self, scorer):
        self.scorer = scorer
        self.cache = {}

    def score_pairs(self, pairs):
        missing = list(dict.fromkeys(pair for pair in pairs if pair not in self.cache))
        self.cache.update(zip(missing, self.scorer.score_pairs(missing), strict=True))
        return [self.cache[pair] for pair in pairs]


class CachedDecomposer:
    def __init__(self):
        self.model = OllamaQueryDecomposer(MODEL)
        self.cache = {}

    def decompose(self, question):
        if question not in self.cache:
            self.cache[question] = self.model.decompose(question)
        return self.cache[question]


def serialize_selection(selection):
    return {"mode": selection.mode.value, "effective_mode": selection.effective_mode.value,
        "conditions": [asdict(c) for c in selection.conditions], "decomposition_source": selection.decomposition_source,
        "candidate_ids": selection.candidate_ids, "evidence": [item.model_dump(mode="json") for item in selection.evidence],
        "paths": {cid: [asdict(edge) for edge in path] for cid, path in selection.paths.items()}}


def deserialize_selection(data):
    return MultiHopSelection(MultiHopMode(data["mode"]), MultiHopMode(data["effective_mode"]),
        [EvidenceCondition(**c) for c in data["conditions"]], data["decomposition_source"], data["candidate_ids"],
        [SearchResult.model_validate(item) for item in data["evidence"]],
        {cid: tuple(EvidenceEdge(**edge) for edge in path) for cid, path in data["paths"].items()})


def gold_ids(question):
    return {cid for ref in question["references"] if ref["answer_type"] != "none" for cid in ref["evidence_ids"]}


def retrieval_metrics(selection, gold):
    ids = [item["chunk_id"] for item in selection["evidence"]]
    metric = evaluate_ranking(ids, gold, k=5)
    return {"recall@5": metric.recall_at_k, "mrr@5": metric.reciprocal_rank, "ndcg@5": metric.ndcg_at_k,
        "candidate_recall": len(set(selection["candidate_ids"]) & gold) / len(gold) if gold else 0.0,
        "complete_gold@5": float(bool(gold) and gold <= set(ids))}


def bootstrap(rows, left, right, metric, section="retrieval"):
    differences = [r[section][left][metric] - r[section][right][metric] for r in rows]
    rng = random.Random(20261230)
    draws = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(10000))
    return {"delta": mean(differences), "ci95": [draws[250], draws[9750]]}


def retrieval_summary(rows):
    groups = {"answerable_all": [r for r in rows if r["gold"]], "paragraph_answerable": [r for r in rows if r["gold"] and r["category"] != "table"],
              **{cat: [r for r in rows if r["category"] == cat and r["gold"]] for cat in ("multihop", "simple", "table")}}
    result = {}
    for name, group in groups.items():
        if not group:
            continue
        result[name] = {"questions": len(group), "metrics": {mode.value: {key: mean(r["retrieval"][mode.value][key] for r in group) for key in group[0]["retrieval"][mode.value]} for mode in MODES}}
    answerable = groups["answerable_all"]
    return {"questions": len(rows), "groups": result, "paired_recall": {f"constrained_minus_{mode.value}": bootstrap(answerable, "constrained", mode.value, "recall@5") for mode in MODES if mode != MultiHopMode.CONSTRAINED},
        "effective_modes": {mode.value: dict(Counter(r["selections"][mode.value]["effective_mode"] for r in rows)) for mode in MODES},
        "decomposition_sources": dict(Counter(r["selections"]["constrained"]["decomposition_source"] for r in rows)),
        "with_paths": {mode.value: sum(bool(r["selections"][mode.value]["paths"]) for r in rows) for mode in MODES},
        "table_policy": "Caption-only floats excluded from retrieval; table gold retained in strict scores; paragraph group reported separately.",
        "labels": "Original QASPER references; no independent answer, condition or path annotation."}


def run_retrieval(dataset, device):
    OUT.mkdir(exist_ok=False)
    with (PACK / "independent_review.csv").open(encoding="utf-8-sig", newline="") as stream:
        reviewed = list(csv.DictReader(stream))
    manifest = {"dataset_sha256": sha(SOURCE), "review_sha256": sha(PACK / "independent_review.csv"), "final_sha256": sha(FINAL),
        "ontology_sha256": sha(DEFAULT_ONTOLOGY_PATH), "mode_names": [m.value for m in MODES], "model": MODEL,
        "pool": 25, "limit": 5, "graph": "source-grounded current runtime; no verified result triples for new papers", "device": device,
        "review_status": dict(Counter(row["review_status"] for row in reviewed)), "scope": "One locked diagnostic on candidate 55 with original QASPER labels, not certified human gold. No parameter tuning."}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    chunks = [Chunk.model_validate(c) for c in dataset["chunks"] if c.get("source_kind") == "paragraph" and c["page"] >= 1]
    encoder = SentenceTransformerEncoder(device=device)
    ontology = OntologyService(semantic_encoder=encoder, linking_method=ConceptLinkingMethod.HYBRID, linking_threshold=0.65, query_linking_threshold=0.55, query_phrase_linking=True)
    indexed, _ = ontology.index_chunks(chunks)
    retriever = InMemoryHybridRetriever(semantic_encoder=encoder, ontology_service=ontology)
    retriever.add(indexed)
    scorer = SentenceTransformerCrossEncoderReranker(device=device)
    decomposer = CachedDecomposer()
    rows = []
    for i, question in enumerate(dataset["questions"], 1):
        engine = MultiHopRetriever(retriever, CachedScorer(scorer), decomposer)
        gold = gold_ids(question)
        row = {"id": question["id"], "paper": question["paper_id"], "query": question["query"], "category": question["category"], "gold": sorted(gold), "selections": {}, "retrieval": {}}
        for mode in MODES:
            selection = serialize_selection(engine.retrieve(question["query"], question["paper_id"], mode))
            row["selections"][mode.value] = selection
            row["retrieval"][mode.value] = retrieval_metrics(selection, gold)
        if len({tuple(s["candidate_ids"]) for s in row["selections"].values()}) != 1:
            raise ValueError("Candidate pool differs between modes")
        rows.append(row)
        (OUT / "retrieval_cases.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        if i % 5 == 0 or i == 55:
            print(f"retrieval {i}/55", flush=True)
    result = retrieval_summary(rows)
    (OUT / "retrieval_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


def answer_metrics(response, question):
    unanswerable = all(ref["answer_type"] == "none" for ref in question["references"])
    if response is None:
        return {"answer_f1": 0.0, "answered": 0.0, "correct_refusal": 0.0, "error": 1.0, "citation_id_precision": 0.0,
                "citation_count": 0, "condition_coverage": 0.0, "complete_condition_coverage": 0.0}
    answered = response.status.value == "answered"
    pred = re.sub(r"\s*\[\d+\]", "", response.answer).strip()
    f1 = float(not answered) if unanswerable else max((token_f1(pred, ref["answer"]) for ref in question["references"] if ref["answer_type"] != "none"), default=0.0) if answered else 0.0
    gold = gold_ids(question)
    citations = {c.chunk_id for c in response.citations}
    return {"answer_f1": f1, "answered": float(answered), "correct_refusal": float(unanswerable and not answered), "error": 0.0,
        "citation_id_precision": len(citations & gold) / len(citations) if citations else 0.0, "citation_count": len(citations),
        "condition_coverage": response.evidence_coverage, "complete_condition_coverage": float(response.evidence_coverage == 1)}


def answer_signature(selection):
    return json.dumps({"conditions": selection["conditions"], "evidence": [(e["chunk_id"], e["text"]) for e in selection["evidence"]]}, sort_keys=True, ensure_ascii=False)


class FrozenSelectionRetriever:
    """The evaluation calls answer_selection directly; no retrieval reruns are allowed."""

    def retrieve(self, *args, **kwargs):
        raise RuntimeError("Use frozen retrieval selection")


def answer_summary(rows):
    groups = {"all": rows, "answerable": [r for r in rows if r["category"] != "unanswerable"], **{cat: [r for r in rows if r["category"] == cat] for cat in ("multihop", "table", "simple", "unanswerable")}}
    result = {}
    for name, group in groups.items():
        if not group:
            continue
        result[name] = {"questions": len(group), "metrics": {mode.value: {key: mean(r["answer"][mode.value][key] for r in group) for key in group[0]["answer"][mode.value]} for mode in MODES}}
    return {"questions": len(rows), "groups": result, "paired_answer_f1": {f"constrained_minus_{mode.value}": bootstrap(rows, "constrained", mode.value, "answer_f1", section="answer") for mode in MODES if mode != MultiHopMode.CONSTRAINED},
        "unique_agent_calls": sum(r["unique_agent_calls"] for r in rows), "note": "QASPER reference F1 and citation-ID precision proxy. Condition coverage is model verdict; no human path-correctness or support gold."}


def run_answer(dataset):
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    if manifest["dataset_sha256"] != sha(SOURCE) or sha(FINAL) != FINAL_HASH:
        raise ValueError("Locked benchmark input changed")
    rows = json.loads((OUT / "retrieval_cases.json").read_text(encoding="utf-8"))
    if len(rows) != 55:
        raise ValueError("Retrieval benchmark is incomplete")
    q_by_id = {q["id"]: q for q in dataset["questions"]}
    agent = MultiHopQuestionAgent(FrozenSelectionRetriever(), OllamaAnswerGenerator(MODEL), OllamaClaimSupportVerifier(MODEL, explicit_decision=True), OllamaMultiHopSynthesis(MODEL))
    path = OUT / "answer_cases.json"
    completed = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    done = {r["id"] for r in completed}
    for row in rows:
        if row["id"] in done:
            continue
        question = q_by_id[row["id"]]
        cache = {}
        record = {"id": row["id"], "paper": row["paper"], "query": row["query"], "category": row["category"], "answer": {}, "responses": {}, "elapsed_seconds": {}, "unique_agent_calls": 0}
        for mode in MODES:
            data = row["selections"][mode.value]
            key = answer_signature(data)
            before = perf_counter()
            if key not in cache:
                try:
                    response = agent.answer_selection(row["query"], deserialize_selection(data))
                    cache[key] = (response, None, perf_counter() - before)
                except Exception as exc:  # noqa: BLE001 - preserve per-mode failures as errors
                    cache[key] = (None, f"{type(exc).__name__}: {str(exc)[:500]}", perf_counter() - before)
                record["unique_agent_calls"] += 1
            response, error, duration = cache[key]
            if response is not None:
                selection = deserialize_selection(data)
                response = response.model_copy(update={"mode": mode, "effective_mode": selection.effective_mode, "decomposition_source": selection.decomposition_source,
                    "paths": selection.paths, "evidence": selection.evidence, "candidate_ids": selection.candidate_ids})
                record["responses"][mode.value] = response.model_dump(mode="json")
            else:
                record["responses"][mode.value] = {"error": error}
            record["answer"][mode.value] = answer_metrics(response, question)
            record["elapsed_seconds"][mode.value] = duration
        completed.append(record)
        path.write_text(json.dumps(completed, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"answer {len(completed)}/55: {record['unique_agent_calls']} unique runs", flush=True)
    result = answer_summary(completed)
    (OUT / "answer_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("retrieval", "answer"), required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    dataset = load_frozen()
    if args.phase == "retrieval":
        run_retrieval(dataset, args.device)
    else:
        run_answer(dataset)


if __name__ == "__main__":
    main()
