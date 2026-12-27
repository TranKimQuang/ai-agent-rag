"""Paired fixed-pool reranking with a separate experimental discourse ontology."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from sentence_transformers import CrossEncoder

from app.evaluation.benchmark import evaluate_ranking
from app.ontology.discourse import SCHEMA, DiscourseIndex
from app.rag.reranker import DEFAULT_RERANKER_MODEL

ROOT = Path(__file__).resolve().parents[1]
MODEL = "BAAI/bge-reranker-base"
REVISION = "2cfc18c9415c912f9d8155881c133215df768a70"
SPLITS = {
    "development": (
        "qasper_document_scoped_development_v10/qasper_development.json",
        "query_to_fact_development_v1/results.json",
    ),
    "paper_disjoint_replay": (
        "query_to_fact_validation_v1/validation.json",
        "query_to_fact_validation_v1/results.json",
    ),
}
METHODS = ("minilm", "minilm_discourse", "bge", "bge_discourse")
OUT = ROOT / "evaluation/discourse_reranking_pilot_v1"


def metrics(rows):
    report = {}
    for method in METHODS:
        scores = [evaluate_ranking(row["rankings"][method], set(row["gold"]), k=5) for row in rows]
        baseline = [
            evaluate_ranking(row["rankings"]["minilm"], set(row["gold"]), k=5) for row in rows
        ]
        report[method] = {
            "recall@5": sum(m.recall_at_k for m in scores) / len(rows),
            "mrr@5": sum(m.reciprocal_rank for m in scores) / len(rows),
            "ndcg@5": sum(m.ndcg_at_k for m in scores) / len(rows),
            "hit5": sum(m.reciprocal_rank > 0 for m in scores),
            "rank_wins": sum(
                m.reciprocal_rank > b.reciprocal_rank for m, b in zip(scores, baseline, strict=True)
            ),
            "rank_losses": sum(
                m.reciprocal_rank < b.reciprocal_rank for m, b in zip(scores, baseline, strict=True)
            ),
        }
    return report


def score_rank(reranker, query, ids, texts):
    scores = reranker.predict(
        [(query, texts[cid]) for cid in ids], batch_size=8, show_progress_bar=False
    )
    return dict(zip(ids, map(float, scores), strict=True))


def run_split(split, minilm, bge):
    dataset_name, source_name = SPLITS[split]
    dataset = ROOT / "evaluation" / dataset_name
    source_path = ROOT / "evaluation" / source_name
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if digest != source["dataset_sha256"]:
        raise ValueError("Frozen dataset hash mismatch")
    raw_chunks = json.loads(dataset.read_text(encoding="utf-8"))["chunks"]
    raw = {chunk["id"]: chunk["text"] for chunk in raw_chunks}
    discourse = DiscourseIndex(raw_chunks)
    context = {chunk["id"]: discourse.contextualize(chunk) for chunk in raw_chunks}
    path = OUT / f"{split}.json"
    header = {
        "split": split,
        "dataset_sha256": digest,
        "pool_artifact_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "schema_sha256": hashlib.sha256(SCHEMA.read_bytes()).hexdigest(),
        "covered_chunks": sum(raw[cid] != context[cid] for cid in raw),
        "chunks": len(raw),
        "expected_questions": len(source["rows"]),
        "model": MODEL,
        "revision": REVISION,
        "minilm": DEFAULT_RERANKER_MODEL,
        "precision": "FP32 GPU",
        "torch_version": torch.__version__,
        "device": torch.cuda.get_device_name(),
        "discourse_code_sha256": hashlib.sha256(
            (ROOT / "app/ontology/discourse.py").read_bytes()
        ).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "threads": torch.get_num_threads(),
    }
    rows = []
    if path.exists():
        prior = json.loads(path.read_text(encoding="utf-8"))
        if any(prior.get(k) != v for k, v in header.items()):
            raise ValueError("Cannot resume with changed inputs")
        rows = prior["rows"]
        result = prior
    for old in source["rows"][len(rows) :]:
        start = perf_counter()
        ids = old["pools"]["hybrid25"]
        query = old["query"]
        enriched = [cid for cid in ids if context[cid] != raw[cid]]
        mini_raw = score_rank(minilm, query, ids, raw)
        mini_scores = mini_raw.copy()
        if enriched:
            mini_scores.update(score_rank(minilm, query, enriched, context))
        bge_scores = score_rank(bge, query, ids, raw)
        bge_context = bge_scores.copy()
        if enriched:
            bge_context.update(score_rank(bge, query, enriched, context))
        rankings = {
            "minilm": sorted(ids, key=lambda cid: -mini_raw[cid])[:5],
            "minilm_discourse": sorted(ids, key=lambda cid: -mini_scores[cid])[:5],
            "bge": sorted(ids, key=lambda cid: -bge_scores[cid])[:5],
            "bge_discourse": sorted(ids, key=lambda cid: -bge_context[cid])[:5],
        }
        rows.append(
            {
                "question_id": old["question_id"],
                "paper": old["paper"],
                "query": query,
                "gold": old["gold"],
                "candidate_ids": ids,
                "prior_minilm_ranking": old["rankings"]["hybrid25"],
                "roles": {cid: discourse.roles(cid) for cid in enriched},
                "rankings": rankings,
                "seconds": perf_counter() - start,
            }
        )
        result = {
            **header,
            "completed_questions": len(rows),
            "summary": metrics(rows),
            "rows": rows,
        }
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temp.replace(path)
        if len(rows) % 5 == 0 or len(rows) == len(source["rows"]):
            print(f"{split}: {len(rows)}/{len(source['rows'])}", flush=True)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=[*SPLITS, "both"], default="both")
    parser.add_argument("--bge-path", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(6)
    OUT.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the experimental environment")
    minilm = CrossEncoder(
        DEFAULT_RERANKER_MODEL, device="cuda", local_files_only=True, max_length=512
    )
    bge = CrossEncoder(
        str(args.bge_path.resolve()), device="cuda", local_files_only=True, max_length=512
    )
    for split in SPLITS if args.split == "both" else (args.split,):
        run_split(split, minilm, bge)


if __name__ == "__main__":
    main()
