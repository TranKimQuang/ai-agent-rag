"""Prepare a fresh review packet without evaluating or tuning on it."""
import csv
import hashlib
import json
import random
import re
from pathlib import Path

import pyarrow.parquet as pq

from app.evaluation.qasper import convert_qasper_paper, normalize_evidence
from app.evaluation.qasper_answers import answer_text, paragraph_chunk_lookup
from scripts.prepare_qasper_parquet_subset import parquet_row_to_original

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "output/qasper-protocol-source/qasper-train.parquet"
OUT = ROOT / "evaluation/multihop_graph_independent_review_v1"
PAPER_ID = re.compile(r"(?<!\d)\d{4}\.\d{4,5}(?!\d)")
COMPARISON = re.compile(r"\b(?:baseline|compar\w*|better|outperform\w*|improv\w*|difference|versus)\b", re.IGNORECASE)


def used_papers():
    # Conservative: all paper IDs mentioned anywhere in prior experiment JSONs
    # are excluded, even if a paper appeared only in a diagnostic.
    found = set()
    paths = list((ROOT / "evaluation").rglob("*.json")) + list((ROOT / "results").rglob("*.json"))
    for path in paths:
        if OUT in path.parents:
            continue
        try:
            found.update(PAPER_ID.findall(path.read_text(encoding="utf-8")))
        except (OSError, UnicodeDecodeError):
            continue
    return found


def captions(row, paper_id):
    floats = row.get("figures_and_tables") or {}
    items = []
    for i, (caption, filename) in enumerate(zip(floats.get("caption", []), floats.get("file", []), strict=True)):
        if not caption:
            continue
        items.append({
            "id": f"qasper:{paper_id}:float{i}",
            "document_id": paper_id,
            "filename": f"qasper-{paper_id}.json",
            "page": 0,
            "text": f"Table/figure caption: {caption}",
            "source_kind": "float_caption",
            "source_locator": filename,
            "caption": caption,
            "cells_available": False,
        })
    return items


def references(paper_id, paper, qa, floats):
    lookup = paragraph_chunk_lookup(paper_id, paper)
    float_lookup = {normalize_evidence(item["caption"]): item["id"] for item in floats}
    result = []
    for annotation in qa.get("answers", []):
        answer = annotation["answer"]
        try:
            text, kind = answer_text(answer)
        except ValueError:
            continue
        ids, unresolved = [], []
        for raw in answer.get("evidence") or []:
            raw = str(raw)
            if raw.startswith("FLOAT SELECTED:"):
                target = float_lookup.get(normalize_evidence(raw.split(":", 1)[1]))
            else:
                target = lookup.get(normalize_evidence(raw))
            if target:
                ids.append(target)
            else:
                unresolved.append(raw)
        result.append({
            "answer": text, "answer_type": kind, "evidence_ids": sorted(set(ids)),
            "unresolved_evidence": unresolved,
        })
    return result


def main():
    if OUT.exists():
        raise FileExistsError(f"Review packet already exists: {OUT}")
    rows = pq.read_table(SOURCE).to_pylist()
    excluded = used_papers()
    groups = {name: [] for name in ("multihop", "table", "simple", "unanswerable")}
    sources = {}
    for row in rows:
        paper_id, paper = parquet_row_to_original(row)
        if paper_id in excluded:
            continue
        floats = captions(row, paper_id)
        sources[paper_id] = (paper, floats)
        for qa in paper["qas"]:
            question = str(qa["question"]).strip()
            if len(question.split()) < 4:
                continue
            refs = references(paper_id, paper, qa, floats)
            if not refs:
                continue
            usable = [ref for ref in refs if ref["answer_type"] != "none" and ref["evidence_ids"]]
            if all(ref["answer_type"] == "none" for ref in refs):
                group = "unanswerable"
            elif usable:
                if any(any(":float" in cid for cid in ref["evidence_ids"]) for ref in usable):
                    group = "table"
                elif max(len(ref["evidence_ids"]) for ref in usable) >= 2:
                    group = "multihop"
                elif COMPARISON.search(question):
                    # Comparison cue alone is a candidate, not confirmed multihop.
                    continue
                else:
                    group = "simple"
            else:
                continue
            groups[group].append({
                "id": str(qa["question_id"]), "paper_id": paper_id,
                "query": question, "category": group, "references": refs,
                "review_status": "pending_independent_review",
            })
    rng = random.Random(20261227)
    used, selected = set(), []
    targets = {"table": 7, "multihop": 28, "simple": 10, "unanswerable": 10}
    for group, count in targets.items():
        items = sorted(groups[group], key=lambda item: (item["paper_id"], item["id"]))
        rng.shuffle(items)
        picked = []
        for item in items:
            if item["paper_id"] in used:
                continue
            picked.append(item)
            used.add(item["paper_id"])
            if len(picked) == count:
                break
        if len(picked) != count:
            raise ValueError(f"Insufficient fresh papers for {group}: {len(picked)}")
        selected.extend(picked)
    chunks = []
    for paper_id in sorted(used):
        paper, floats = sources[paper_id]
        text_chunks = convert_qasper_paper(paper_id, paper, max_questions=0).chunks
        chunks.extend(chunk.model_dump() | {"source_kind": "paragraph"} for chunk in text_chunks)
        chunks.extend(floats)
    by_id = {v["id"]: v for v in chunks}
    dataset = {
        "metadata": {
            "paper_ids": sorted(used), "excluded_prior_papers_count": len(excluded),
            "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            "selection_seed": 20261227, "counts": targets,
            "review_status": "pending; not a locked human gold set",
            "table_note": "Parquet stores captions and image filenames only, not numeric table cells.",
        },
        "chunks": chunks, "questions": selected,
    }
    OUT.mkdir(parents=True)
    data = OUT / "candidate_review_dataset.json"
    data.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT / "independent_review.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id", "paper", "question", "category", "QASPER_reference_answers",
            "QASPER_reference_evidence", "source_text", "reviewed_answer",
            "required_conditions", "required_evidence_ids", "required_path",
            "table_cells_checked", "review_status", "reviewer_notes",
        ])
        for item in selected:
            ids = sorted({cid for ref in item["references"] for cid in ref["evidence_ids"]})
            evidence = "\n\n".join(f"{cid}: {by_id[cid]['text']}" for cid in ids)
            writer.writerow([
                item["id"], f"https://arxiv.org/abs/{item['paper_id']}", item["query"],
                item["category"], "\n".join(ref["answer"] for ref in item["references"]),
                "\n".join(ids), evidence, "", "", "", "", "", "pending", "",
            ])
    manifest = {
        "dataset_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
        "review_csv_sha256": hashlib.sha256((OUT / "independent_review.csv").read_bytes()).hexdigest(),
        "paper_count": len(used), "question_count": len(selected), "counts": targets,
        "prior_paper_overlap": len(used & excluded),
        "status": "candidate selection frozen; evaluation blocked pending independent review",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

