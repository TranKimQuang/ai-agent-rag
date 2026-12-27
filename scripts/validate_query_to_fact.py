"""Freeze and run a paper-disjoint validation for direct query-to-fact retrieval."""

import argparse
import json
import random
import re
from dataclasses import replace
from pathlib import Path

from app.evaluation.qasper import build_split, convert_qasper_paper
from scripts.benchmark_query_to_fact import main as benchmark
from scripts.prepare_qasper_parquet_subset import parquet_row_to_original
from scripts.prepare_qasper_result_validation import EXPECTED_SOURCE_SHA256, file_sha256

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evaluation/query_to_fact_validation_v1"
SOURCE = ROOT / "output/qasper-protocol-source/qasper-train.parquet"
PAPER_ID = re.compile(r"(?<![\d.])\d{4}\.\d{4,5}(?![\d.])")
SEED = 20261227
PAPER_LIMIT = 20
LOCKED = (
    "scripts/benchmark_passage_seeded_ontology.py",
    "scripts/benchmark_query_to_fact.py",
    "scripts/validate_query_to_fact.py",
    "app/ontology/service.py",
    "app/rag/retriever.py",
    "app/rag/reranker.py",
    "ontology/document_qa.ttl",
)


def hashes():
    return {name: file_sha256(ROOT / name) for name in LOCKED}


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare():
    import pyarrow.parquet as pq

    if OUT.exists():
        raise FileExistsError("Validation directory already exists")
    if file_sha256(SOURCE) != EXPECTED_SOURCE_SHA256:
        raise ValueError("QASPER source checksum mismatch")
    excluded = set()
    for path in [*(ROOT / "evaluation").rglob("*.json"), *(ROOT / "results").rglob("*.json")]:
        excluded.update(PAPER_ID.findall(path.read_text(encoding="utf-8-sig", errors="replace")))
    source = dict(parquet_row_to_original(row) for row in pq.read_table(SOURCE).to_pylist())
    eligible_ids = sorted(set(source) - excluded)
    rng = random.Random(SEED)
    rng.shuffle(eligible_ids)
    selected = []
    for paper_id in eligible_ids:
        paper = convert_qasper_paper(paper_id, source[paper_id], max_questions=10000)
        if not paper.questions:
            continue
        selected.append(
            replace(paper, questions=rng.sample(paper.questions, min(2, len(paper.questions))))
        )
        if len(selected) == PAPER_LIMIT:
            break
    if len(selected) != PAPER_LIMIT:
        raise ValueError("Insufficient unused papers")
    split = build_split(selected, split=OUT.name)
    if set(split["metadata"]["paper_ids"]) & excluded:
        raise ValueError("Paper overlap")
    OUT.mkdir(parents=True)
    save(OUT / "validation.json", split)
    manifest = {
        "selection": "Seeded random paper order, up to two randomly selected evidence-bearing questions per paper, no retrieval results used for selection.",
        "seed": SEED,
        "source_sha256": EXPECTED_SOURCE_SHA256,
        "excluded_source_papers": len(set(source) & excluded),
        "papers": len(selected),
        "questions": len(split["questions"]),
        "overlap": [],
        "dataset_sha256": file_sha256(OUT / "validation.json"),
        "locked_files": hashes(),
    }
    save(OUT / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


def run():
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    if manifest["locked_files"] != hashes():
        raise ValueError("Locked method source changed")
    benchmark(OUT / "validation.json", OUT, manifest["dataset_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["prepare", "run"])
    (prepare if parser.parse_args().phase == "prepare" else run)()
