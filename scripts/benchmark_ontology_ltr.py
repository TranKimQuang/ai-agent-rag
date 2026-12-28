"""Calibrate a pairwise LTR model and isolate the contribution of Ontology features."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.evaluation.qasper import convert_qasper_paper, normalize_evidence
from app.models import ConceptLinkingMethod
from app.ontology.service import DEFAULT_ONTOLOGY_PATH, OntologyService, local_name
from app.rag.learning_to_rank import (
    ONTOLOGY_FEATURES,
    TEXT_FEATURES,
    RankingExample,
    fit_pairwise,
    normalize_scores,
    rank_candidates,
)
from app.rag.reranker import DEFAULT_RERANKER_MODEL
from app.rag.retriever import InMemoryHybridRetriever, SentenceTransformerEncoder, tokenize
from scripts.finetune_minilm_hard_negatives import (
    CACHE,
    DEV,
    POOL_SOURCE,
    paper_bootstrap,
    ranking_metrics,
    score_pairs,
)
from scripts.prepare_minilm_hard_negatives import OUT as FINETUNE_OUT
from scripts.prepare_minilm_hard_negatives import (
    SOURCE,
    negative_reason,
    potential_answer_spans,
    prior_papers,
)
from scripts.prepare_qasper_parquet_subset import parquet_row_to_original
from scripts.run_benchmark import load_dataset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evaluation/ontology_ltr_development_v1"
METHODS = ("base_minilm", "fine_tuned_minilm", "ltr_text", "ltr_text_ontology")


def build_ontology(encoder, chunks):
    ontology = OntologyService(semantic_encoder=encoder, linking_method=ConceptLinkingMethod.HYBRID,
        linking_threshold=0.65, query_linking_threshold=0.55, query_phrase_linking=True)
    indexed, _ = ontology.index_chunks(chunks)
    return ontology, {c.id: c for c in indexed}


def features_for_question(row, by_id, ontology, base_model, tuned_model, tokenizer, device):
    query, pool, paper = row["query"], row["candidate_pool"], row["paper_id"]
    passages = [by_id[cid].text for cid in pool]
    base_raw = score_pairs(base_model, tokenizer, device, query, passages)
    tuned_raw = score_pairs(tuned_model, tokenizer, device, query, passages)
    base_scores, tuned_scores = normalize_scores(base_raw), normalize_scores(tuned_raw)
    query_words = set(tokenize(query))
    expansion = ontology.expand_query(query, document_id=paper)
    query_names = set(expansion.query_concepts)
    requested = ontology.identify_query_type_concepts(query)
    known = {local_name(uri): uri for uri in ontology._concept_aliases}
    paths = defaultdict(float)
    for path in ontology.result_evidence_candidates(query, document_id=paper, limit=len(by_id)):
        paths[path.chunk_id] = max(paths[path.chunk_id], path.score)
    result = {}
    for i, cid in enumerate(pool):
        chunk = by_id[cid]
        match = ontology.score_context(query, chunk.text, query_concepts=expansion.query_concepts, chunk_concepts=chunk.concepts, chunk_id=cid)
        typed = any(ontology._is_instance_of(known[name], kind) for name in chunk.concepts if name in known for kind in requested)
        result[cid] = {"base_ce": base_scores[i], "tuned_ce": tuned_scores[i], "hybrid_rank": 1 - i / max(len(pool) - 1, 1),
            "lexical_overlap": len(query_words & set(tokenize(chunk.text))) / max(len(query_words), 1), "ontology_score": match.score,
            "relation_score": match.relation_score, "result_context": match.result_context_score,
            "exact_concept_overlap": len(query_names & set(chunk.concepts)) / max(len(query_names), 1),
            "requested_type_match": float(typed), "result_path": paths[cid]}
    return result, sorted(pool, key=dict(zip(pool, base_raw, strict=True)).get, reverse=True)[:5], sorted(pool, key=dict(zip(pool, tuned_raw, strict=True)).get, reverse=True)[:5]


def calibration_data(encoder):
    manifest = json.loads((FINETUNE_OUT / "manifest.json").read_text(encoding="utf-8"))
    internal = [row for row in json.loads((FINETUNE_OUT / "examples.json").read_text(encoding="utf-8")) if row["split"] == "internal"]
    used = prior_papers() | set(manifest["train_papers"] + manifest["internal_papers"])
    internal_ids = set(manifest["internal_papers"])
    fresh = []
    chunks = []
    for raw in pq.read_table(SOURCE).to_pylist():
        pid, paper = parquet_row_to_original(raw)
        if pid not in internal_ids and pid in used:
            continue
        converted = convert_qasper_paper(pid, paper, max_questions=1000)
        if pid in internal_ids:
            chunks.extend(converted.chunks)
        elif converted.questions:
            fresh.append((converted, paper))
            chunks.extend(converted.chunks)
    retriever = InMemoryHybridRetriever(semantic_encoder=encoder)
    retriever.add([chunk for converted, _ in fresh for chunk in converted.chunks])
    for converted, paper in fresh:
        by_id = {chunk.id: chunk for chunk in converted.chunks}
        qas = {str(q["question_id"]): q for q in paper["qas"]}
        raw_paragraphs = {normalize_evidence(str(p)) for s in paper["full_text"] for p in s.get("paragraphs", [])}
        for question in converted.questions:
            qa = qas[question["id"]]
            if any(a.get("answer", {}).get("unanswerable") for a in qa.get("answers", [])):
                continue
            evidence = [normalize_evidence(str(e)) for a in qa.get("answers", []) for e in a.get("answer", {}).get("evidence", [])]
            if any(e not in raw_paragraphs for e in evidence):
                continue
            positives = [by_id[cid] for cid in question["relevant_chunk_ids"]]
            pool = [r.chunk_id for r in retriever._rank_hybrid_candidates(question["query"], 25, converted.paper_id)]
            negatives = [cid for cid in pool if negative_reason(by_id[cid], positives, potential_answer_spans(qa)) is None][:3]
            internal.append({"split": "fresh_ltr", "paper_id": converted.paper_id, "question_id": question["id"], "query": question["query"],
                             "positive_ids": question["relevant_chunk_ids"], "negative_ids": negatives, "candidate_pool": pool})
    return internal, chunks, manifest, sorted(p.paper_id for p, _ in fresh)


def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = SentenceTransformerEncoder(device=str(device))
    rows, chunks, prior, fresh_papers = calibration_data(encoder)
    dev_chunks, dev_questions = load_dataset(DEV)
    dev_papers = {q.document_id for q in dev_questions}
    calibration_papers = {r["paper_id"] for r in rows}
    if calibration_papers & (dev_papers | set(prior["train_papers"])):
        raise ValueError("LTR calibration paper overlaps development or MiniLM weight training")
    if prior["development_sha256"] != hashlib.sha256(DEV.read_bytes()).hexdigest():
        raise ValueError("development dataset changed")
    manifest = {"model_checkpoint_sha256": hashlib.sha256((CACHE / "best-checkpoint/model.safetensors").read_bytes()).hexdigest(),
        "ontology_sha256": hashlib.sha256(DEFAULT_ONTOLOGY_PATH.read_bytes()).hexdigest(), "development_sha256": prior["development_sha256"],
        "pool_sha256": hashlib.sha256(POOL_SOURCE.read_bytes()).hexdigest(), "calibration_papers": sorted(calibration_papers), "fresh_papers": fresh_papers,
        "internal_previously_used_for_checkpoint_selection": True, "calibration_questions": len(rows), "text_features": TEXT_FEATURES,
        "ontology_features": ONTOLOGY_FEATURES, "learner": "L2 pairwise logistic regression, fixed C=1, equally weighted questions",
        "note": "Calibration excludes MiniLM weight-training papers and development/final. Internal papers previously selected the CE checkpoint, so calibration is not an independent evaluation."}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (OUT / "calibration_examples.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_RERANKER_MODEL, local_files_only=True, trust_remote_code=False)
    base = AutoModelForSequenceClassification.from_pretrained(DEFAULT_RERANKER_MODEL, local_files_only=True, trust_remote_code=False, use_safetensors=True).to(device)
    tuned = AutoModelForSequenceClassification.from_pretrained(CACHE / "best-checkpoint", local_files_only=True, trust_remote_code=False, use_safetensors=True).to(device)
    print(f"Calibrating on {len(rows)} questions / {len(calibration_papers)} papers ({len(fresh_papers)} newly sampled papers)", flush=True)
    ontology, by_id = build_ontology(encoder, chunks)
    examples = []
    artifacts = []
    for index, row in enumerate(rows, 1):
        values, _, _ = features_for_question(row, by_id, ontology, base, tuned, tokenizer, device)
        examples.append(RankingExample(values, row["positive_ids"], row["negative_ids"]))
        artifacts.append({"question_id": row["question_id"], "features": values})
        if index % 10 == 0:
            print(f"calibration {index}/{len(rows)}", flush=True)
    (OUT / "calibration_features.json").write_text(json.dumps(artifacts, indent=2), encoding="utf-8")
    text_model, text_fit = fit_pairwise(examples, TEXT_FEATURES)
    ontology_model, onto_fit = fit_pairwise(examples, TEXT_FEATURES + ONTOLOGY_FEATURES)
    (OUT / "learned_weights.json").write_text(json.dumps({"text": text_fit, "text_ontology": onto_fit}, indent=2), encoding="utf-8")
    del ontology, by_id
    ontology, by_id = build_ontology(encoder, dev_chunks)
    source = json.loads(POOL_SOURCE.read_text(encoding="utf-8"))
    q_by_id = {q.question_id: q for q in dev_questions}
    results = []
    for index, saved in enumerate(source["rows"], 1):
        q = q_by_id[saved["question_id"]]
        assert set(q.relevant_chunk_ids) == set(saved["gold"]) and q.query == saved["query"]
        row = {"query": q.query, "paper_id": q.document_id, "candidate_pool": saved["candidate_pool"]}
        before = perf_counter()
        values, base_rank, tuned_rank = features_for_question(row, by_id, ontology, base, tuned, tokenizer, device)
        rankings = {"base_minilm": base_rank, "fine_tuned_minilm": tuned_rank, "ltr_text": rank_candidates(text_model, values, TEXT_FEATURES)[:5],
                    "ltr_text_ontology": rank_candidates(ontology_model, values, TEXT_FEATURES + ONTOLOGY_FEATURES)[:5]}
        results.append({"question_id": q.question_id, "paper": q.document_id, "query": q.query, "gold": saved["gold"], "pool": saved["candidate_pool"],
            "rankings": rankings, "metrics": {name: ranking_metrics(rank, saved["gold"]) for name, rank in rankings.items()},
            "features": values, "elapsed_seconds": perf_counter() - before})
        (OUT / "development_cases.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        if index % 10 == 0 or index == len(source["rows"]):
            print(f"development {index}/{len(source['rows'])}", flush=True)
    metrics = {}
    for name in METHODS:
        metrics[name] = {key: mean(row["metrics"][name][key] for row in results) for key in results[0]["metrics"][name]}
        metrics[name]["hit@1"] = sum(row["rankings"][name][0] in row["gold"] for row in results)
    comparisons = {}
    for left, right in (("ltr_text", "fine_tuned_minilm"), ("ltr_text_ontology", "ltr_text"), ("ltr_text_ontology", "fine_tuned_minilm"), ("ltr_text_ontology", "base_minilm")):
        pair_rows = [{"paper": r["paper"], "fine_tuned_metrics": r["metrics"][left], "baseline_metrics": r["metrics"][right]} for r in results]
        comparisons[f"{left}_minus_{right}"] = paper_bootstrap(pair_rows)
    summary = {"questions": len(results), "calibration_questions": len(rows), "calibration_papers": len(calibration_papers), "metrics": metrics, "paired_recall": comparisons,
        "learned_weights": {"text": text_fit, "text_ontology": onto_fit}, "features_total_mean_seconds_per_question": mean(r["elapsed_seconds"] for r in results),
        "note": "Development-only ablation with identical pools and frozen model. Ontology paths are heuristic features, not verified claims."}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
