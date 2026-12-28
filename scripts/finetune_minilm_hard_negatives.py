"""Pairwise MiniLM adaptation on disjoint QASPER papers, with frozen-pool evaluation."""
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.evaluation.benchmark import evaluate_ranking
from app.rag.reranker import DEFAULT_RERANKER_MODEL
from scripts.run_benchmark import load_dataset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evaluation/minilm_hard_negative_development_v1"
CACHE = ROOT / "output/model-cache/minilm-hard-negatives-v1"
DEV = ROOT / "evaluation/qasper_document_scoped_development_v10/qasper_development.json"
POOL_SOURCE = ROOT / "evaluation/ontology_root_cause_development_v1/oracle_results.json"
SEED, EPOCHS, BATCH, MAX_LENGTH, LR = 20261230, 2, 4, 512, 2e-5


def ranking_metrics(ranking, gold):
    metric = evaluate_ranking(ranking, set(gold), k=5)
    return {"recall@5": metric.recall_at_k, "mrr@5": metric.reciprocal_rank, "ndcg@5": metric.ndcg_at_k}


def pairwise_loss(positive, negative):
    return F.softplus(negative - positive).mean()


def score_pairs(model, tokenizer, device, query, passages, batch_size=16):
    model.eval()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(passages), batch_size):
            batch = passages[start:start + batch_size]
            inputs = tokenizer([query] * len(batch), batch, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt").to(device)
            scores.extend(model(**inputs).logits.reshape(-1).cpu().tolist())
    return scores


def evaluate_internal(model, tokenizer, device, records, passages):
    metrics = []
    for row in records:
        pool = row["candidate_pool"]
        scores = score_pairs(model, tokenizer, device, row["query"], [passages[cid] for cid in pool])
        ranked = sorted(pool, key=dict(zip(pool, scores, strict=True)).get, reverse=True)
        metrics.append(ranking_metrics(ranked, row["positive_ids"]))
    return {key: mean(row[key] for row in metrics) for key in metrics[0]}


def paper_bootstrap(rows, samples=10000):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["paper"]].append(row["fine_tuned_metrics"]["recall@5"] - row["baseline_metrics"]["recall@5"])
    rng = random.Random(SEED)
    papers = sorted(grouped)
    draws = sorted(mean(x for p in rng.choices(papers, k=len(papers)) for x in grouped[p]) for _ in range(samples))
    return {"mean_difference": mean(x for p in papers for x in grouped[p]), "ci95": [draws[int(samples * .025)], draws[int(samples * .975)]],
        "paper_clusters": len(papers)}


def main():
    if (OUT / "training_history.json").exists():
        raise FileExistsError("Preserve previous training attempt")
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = json.loads((OUT / "examples.json").read_text(encoding="utf-8"))
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    passages = json.loads((CACHE / "passages.json").read_text(encoding="utf-8"))
    train = [r for r in records if r["split"] == "train"]
    internal = [r for r in records if r["split"] == "internal"]
    tuples = [(r["query"], passages[r["positive_ids"][i % len(r["positive_ids"])]], passages[cid]) for r in train for i, cid in enumerate(r["negative_ids"])]
    if not tuples or not internal:
        raise ValueError("Insufficient training or internal validation examples")
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_RERANKER_MODEL, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(DEFAULT_RERANKER_MODEL, local_files_only=True, trust_remote_code=False, use_safetensors=True).to(device)
    revision = getattr(model.config, "_commit_hash", None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01)
    initial = evaluate_internal(model, tokenizer, device, internal, passages)
    history = [{"epoch": 0, "internal": initial}]
    print(f"Training {len(tuples)} pairs on {device}; internal baseline {initial}", flush=True)
    best = (-1., -1.)
    checkpoint = CACHE / "best-checkpoint"
    started = perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = list(range(len(tuples)))
        random.Random(SEED + epoch).shuffle(order)
        running = []
        for start in range(0, len(order), BATCH):
            batch = [tuples[i] for i in order[start:start + BATCH]]
            queries = [q for q, _, _ in batch]
            texts = [p for _, p, _ in batch] + [n for _, _, n in batch]
            inputs = tokenizer(queries + queries, texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt").to(device)
            optimizer.zero_grad(set_to_none=True)
            scores = model(**inputs).logits.reshape(-1)
            loss = pairwise_loss(scores[:len(batch)], scores[len(batch):])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running.append(float(loss.detach().cpu()))
            if len(running) % 20 == 0:
                print(f"epoch {epoch} step {len(running)}/{(len(order)+BATCH-1)//BATCH}: loss {mean(running[-20:]):.4f}", flush=True)
        internal_metrics = evaluate_internal(model, tokenizer, device, internal, passages)
        criterion = (internal_metrics["recall@5"], internal_metrics["mrr@5"])
        if criterion > best:
            best = criterion
            model.save_pretrained(checkpoint, safe_serialization=True)
            tokenizer.save_pretrained(checkpoint)
            best_epoch = epoch
        history.append({"epoch": epoch, "pairwise_loss": mean(running), "internal": internal_metrics})
        (OUT / "training_history.json").write_text(json.dumps({"history": history, "best_epoch": best_epoch, "criterion": "internal Recall@5, then MRR@5"}, indent=2), encoding="utf-8")
        print(f"epoch {epoch}: loss {mean(running):.4f}, internal {internal_metrics}", flush=True)
    training_seconds = perf_counter() - started
    peak_memory = torch.cuda.max_memory_allocated() if device.type == "cuda" else None
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False, use_safetensors=True).to(device)
    baseline = AutoModelForSequenceClassification.from_pretrained(DEFAULT_RERANKER_MODEL, local_files_only=True, trust_remote_code=False, use_safetensors=True).to(device)
    saved = json.loads(POOL_SOURCE.read_text(encoding="utf-8"))
    if saved["dataset_sha256"] != manifest["development_sha256"] or hashlib.sha256(DEV.read_bytes()).hexdigest() != manifest["development_sha256"]:
        raise ValueError("development pool mismatch")
    chunks, questions = load_dataset(DEV)
    by_id = {c.id: c for c in chunks}
    q_by_id = {q.question_id: q for q in questions}
    if {q.document_id for q in questions} & set(manifest["train_papers"] + manifest["internal_papers"]):
        raise ValueError("paper leakage into development")
    rows = []
    for index, row in enumerate(saved["rows"], 1):
        q = q_by_id[row["question_id"]]
        pool = row["candidate_pool"]
        texts = [by_id[cid].text for cid in pool]
        if q.query != row["query"] or set(q.relevant_chunk_ids) != set(row["gold"]) or any(by_id[cid].document_id != q.document_id for cid in pool):
            raise ValueError("saved pool mismatch")
        before = perf_counter()
        base_scores = score_pairs(baseline, tokenizer, device, q.query, texts)
        if device.type == "cuda":
            torch.cuda.synchronize()
        base_seconds = perf_counter() - before
        before = perf_counter()
        tuned_scores = score_pairs(model, tokenizer, device, q.query, texts)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tuned_seconds = perf_counter() - before
        base_rank = sorted(pool, key=dict(zip(pool, base_scores, strict=True)).get, reverse=True)[:5]
        tuned_rank = sorted(pool, key=dict(zip(pool, tuned_scores, strict=True)).get, reverse=True)[:5]
        rows.append({"question_id": q.question_id, "paper": q.document_id, "query": q.query, "gold": row["gold"], "pool": pool,
            "baseline": base_rank, "fine_tuned": tuned_rank, "baseline_matches_saved": base_rank == row["rankings"]["observed"],
            "baseline_metrics": ranking_metrics(base_rank, row["gold"]), "fine_tuned_metrics": ranking_metrics(tuned_rank, row["gold"]),
            "baseline_seconds": base_seconds, "fine_tuned_seconds": tuned_seconds})
        (OUT / "development_cases.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        if index % 10 == 0 or index == len(saved["rows"]):
            print(f"development {index}/{len(saved['rows'])}", flush=True)
    metrics = {name: {key: mean(row[f"{name}_metrics"][key] for row in rows) for key in rows[0]["baseline_metrics"]} for name in ("baseline", "fine_tuned")}
    deltas = [row["fine_tuned_metrics"]["recall@5"] - row["baseline_metrics"]["recall@5"] for row in rows]
    summary = {"model": DEFAULT_RERANKER_MODEL, "revision": revision, "checkpoint": str(checkpoint.relative_to(ROOT)), "device": str(device),
        "epochs": EPOCHS, "best_epoch": best_epoch, "batch_pairs": BATCH, "max_tokens": MAX_LENGTH, "learning_rate": LR,
        "training_pairs": len(tuples), "training_seconds": training_seconds, "cuda_peak_allocated_bytes": peak_memory,
        "internal_history": history, "development_questions": len(rows), "baseline_matches_saved": sum(r["baseline_matches_saved"] for r in rows),
        "metrics": metrics, "paired_recall_bootstrap": paper_bootstrap(rows), "win_tie_loss": [sum(d > 0 for d in deltas), sum(d == 0 for d in deltas), sum(d < 0 for d in deltas)],
        "warm_median_seconds": {name: median(r[f"{name}_seconds"] for r in rows[1:]) for name in ("baseline", "fine_tuned")},
        "dataset_sha256": manifest["development_sha256"], "pool_sha256": hashlib.sha256(POOL_SOURCE.read_bytes()).hexdigest(),
        "note": "Development diagnostic using frozen Hybrid pool; checkpoint chosen only on separate internal paper split. No final or independent evaluation."}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
