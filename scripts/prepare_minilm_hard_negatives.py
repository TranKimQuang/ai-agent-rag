"""Mine paper-disjoint weak hard negatives from the local official QASPER train split."""
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import torch

from app.evaluation.qasper import convert_qasper_paper, normalize_evidence
from app.rag.retriever import InMemoryHybridRetriever, SentenceTransformerEncoder, tokenize
from scripts.prepare_qasper_parquet_subset import parquet_row_to_original

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "output/qasper-protocol-source/qasper-train.parquet"
DEV = ROOT / "evaluation/qasper_document_scoped_development_v10/qasper_development.json"
OUT = ROOT / "evaluation/minilm_hard_negative_development_v1"
PAPER_ID = re.compile(r"(?<!\d)\d{4}\.\d{4,5}(?!\d)")
SEED, TRAIN_PAPERS, INTERNAL_PAPERS, NEGATIVES = 20261230, 100, 20, 3


def prior_papers():
    """Exclude every paper ID from previous evaluation artifacts and diagnostics."""
    excluded = set()
    for path in [*(ROOT / "evaluation").rglob("*.json"), *(ROOT / "results").rglob("*.json")]:
        if OUT in path.parents:
            continue
        excluded.update(PAPER_ID.findall(path.read_text(encoding="utf-8")))
    return excluded


def potential_answer_spans(qa):
    spans = []
    for annotation in qa.get("answers", []):
        answer = annotation.get("answer", {})
        for text in answer.get("extractive_spans", []):
            text = normalize_evidence(str(text)).casefold()
            if len(text.split()) >= 2 or re.search(r"\d", text):
                spans.append(text)
        text = normalize_evidence(str(answer.get("free_form_answer") or "")).casefold()
        if 2 <= len(text.split()) <= 12:
            spans.append(text)
    return spans


def negative_reason(chunk, positives, answer_spans):
    """Conservative weak-negative filters; unlabeled passages may still support answers."""
    if chunk.id in {p.id for p in positives}:
        return "annotated_gold"
    if any(abs(chunk.page - p.page) <= 1 for p in positives):
        return "adjacent_gold"
    words = set(tokenize(chunk.text))
    for positive in positives:
        other = set(tokenize(positive.text))
        if len(words & other) / max(1, len(words | other)) >= 0.8:
            return "near_duplicate_gold"
    normalized = normalize_evidence(chunk.text).casefold()
    if any(re.search(r"(?<!\w)" + re.escape(span) + r"(?!\w)", normalized) for span in answer_spans):
        return "explicit_answer_span"
    return None


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    excluded = prior_papers()
    rows = pq.read_table(SOURCE).to_pylist()
    selected = []
    for raw in rows:
        paper_id, paper = parquet_row_to_original(raw)
        if paper_id in excluded:
            continue
        converted = convert_qasper_paper(paper_id, paper, max_questions=1000)
        if converted.questions:
            selected.append((converted, paper))
    selected.sort(key=lambda item: item[0].paper_id)
    random.Random(SEED).shuffle(selected)
    if len(selected) < TRAIN_PAPERS + INTERNAL_PAPERS:
        raise ValueError(f"Only {len(selected)} unused answerable papers")
    train, internal = selected[:TRAIN_PAPERS], selected[TRAIN_PAPERS:TRAIN_PAPERS + INTERNAL_PAPERS]
    selected_ids = {p.paper_id for p, _ in train + internal}
    if selected_ids & excluded:
        raise ValueError("paper leakage into training")
    OUT.mkdir(exist_ok=False)
    manifest = {"source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(), "development_sha256": hashlib.sha256(DEV.read_bytes()).hexdigest(),
        "seed": SEED, "train_papers": [p.paper_id for p, _ in train], "internal_papers": [p.paper_id for p, _ in internal],
        "prior_excluded_id_count": len(excluded), "overlap_with_previous_evaluation": sorted(selected_ids & excluded), "eligible_unused_papers": len(selected),
        "selection": "fixed random paper sample from previously unused answerable QASPER train papers; no ranking outcomes used", "candidate_pool": 25,
        "negatives_per_question": NEGATIVES, "labels": "union of answerable annotated paragraph evidence; non-gold candidates are weak negatives after conservative filtering"}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = SentenceTransformerEncoder(device=device)
    retriever = InMemoryHybridRetriever(semantic_encoder=encoder)
    chunks = [chunk for p, _ in train + internal for chunk in p.chunks]
    by_id = {c.id: c for c in chunks}
    print(f"Indexing {len(chunks)} paragraphs from {len(selected_ids)} papers on {device}", flush=True)
    retriever.add(chunks)
    counts = Counter()
    records = []
    for split, papers in (("train", train), ("internal", internal)):
        for converted, paper in papers:
            qas = {str(q["question_id"]): q for q in paper["qas"]}
            for question in converted.questions:
                qa = qas[question["id"]]
                positives = [by_id[cid] for cid in question["relevant_chunk_ids"]]
                if any(a.get("answer", {}).get("unanswerable") for a in qa.get("answers", [])):
                    counts["mixed_answerability"] += 1
                    continue
                # Skip references that cannot be mapped or refer to table cells, avoiding incomplete labels.
                evidence = [normalize_evidence(str(e)) for a in qa.get("answers", []) for e in a.get("answer", {}).get("evidence", [])]
                raw_paragraphs = {normalize_evidence(str(p)) for section in paper["full_text"] for p in section.get("paragraphs", [])}
                if any(e not in raw_paragraphs for e in evidence):
                    counts["unmapped_evidence"] += 1
                    continue
                pool = [r.chunk_id for r in retriever._rank_hybrid_candidates(question["query"], 25, converted.paper_id)]
                negatives = []
                for cid in pool:
                    reason = negative_reason(by_id[cid], positives, potential_answer_spans(qa))
                    if reason:
                        counts[reason] += 1
                    elif len(negatives) < NEGATIVES:
                        negatives.append(cid)
                if split == "train" and not negatives:
                    counts["no_eligible_negatives"] += 1
                    continue
                records.append({"split": split, "paper_id": converted.paper_id, "question_id": question["id"], "query": question["query"],
                                "positive_ids": question["relevant_chunk_ids"], "negative_ids": negatives, "candidate_pool": pool})
        print(f"{split}: {sum(r['split'] == split for r in records)} questions", flush=True)
    (OUT / "examples.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    used = {cid for record in records for cid in record["positive_ids"] + record["negative_ids"] + record["candidate_pool"]}
    cache = ROOT / "output/model-cache/minilm-hard-negatives-v1"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "passages.json").write_text(json.dumps({cid: by_id[cid].text for cid in sorted(used)}, ensure_ascii=False), encoding="utf-8")
    summary = {"device": device, "train_questions": sum(r["split"] == "train" for r in records), "internal_questions": sum(r["split"] == "internal" for r in records),
        "train_negatives": sum(len(r["negative_ids"]) for r in records if r["split"] == "train"), "filter_counts": dict(counts)}
    (OUT / "mining_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
