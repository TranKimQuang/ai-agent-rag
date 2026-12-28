"""Fixed-budget development pilot for set-level multi-hop evidence selection."""
import argparse
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter

from rdflib import Graph

from app.evaluation.benchmark import evaluate_ranking
from app.models import ConceptLinkingMethod, SearchMethod
from app.ontology.service import DEFAULT_ONTOLOGY_PATH, OntologyService
from app.rag.multihop import (
    EvidenceCondition,
    PaperEvidenceGraph,
    decompose_question,
    probability,
    select_evidence,
)
from app.rag.query_decomposition import OllamaQueryDecomposer, guard_conditions
from app.rag.reranker import SentenceTransformerCrossEncoderReranker
from app.rag.retriever import InMemoryHybridRetriever, SentenceTransformerEncoder
from scripts.run_benchmark import load_dataset

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "evaluation/qasper_document_scoped_development_v10/qasper_development.json"
OUT = ROOT / "evaluation/multihop_graph_development_pilot_v1"
POOL = 25
TOP_K = 5
SEEDS = 5
METHODS = (
    "hybrid_cross_encoder", "selective_reference", "decomposition_no_graph",
    "unconstrained_graph", "ontology_constrained_graph", "constrained_no_coverage",
)


def summarize(rows, method):
    metrics = [evaluate_ranking(row["rankings"][method], set(row["gold"]), k=TOP_K) for row in rows]
    return {
        "questions": len(rows),
        "recall@5": mean(m.recall_at_k for m in metrics),
        "mrr@5": mean(m.reciprocal_rank for m in metrics),
        "ndcg@5": mean(m.ndcg_at_k for m in metrics),
        "full_gold_coverage": mean(set(row["gold"]) <= set(row["rankings"][method]) for row in rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="Deterministic development prefix; 0 means all")
    parser.add_argument("--multi-gold", action="store_true", help="Diagnostic subset with at least two official gold paragraphs")
    parser.add_argument("--llm-decomposition", action="store_true")
    parser.add_argument("--legacy-pilot", action="store_true", help="Reproduce initial development diagnostic")
    parser.add_argument("--matched-selective", action="store_true", help="Use identical 25-candidate pool for Selective")
    parser.add_argument("--source-grounded", action="store_true")
    parser.add_argument("--validated-graph", type=Path)
    parser.add_argument("--replay-decomposition", type=Path, help="Use saved question-only clauses from a development pilot")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    output = args.output
    if output.exists():
        raise FileExistsError(f"Preserve existing pilot: {output}")
    chunks, questions = load_dataset(DEV)
    if args.multi_gold:
        questions = [q for q in questions if len(q.relevant_chunk_ids) >= 2]
    if args.limit:
        questions = questions[:args.limit]
    replay = {}
    if args.replay_decomposition:
        replay = {row["id"]: row for row in json.loads(args.replay_decomposition.read_text(encoding="utf-8"))["cases"]}
        questions = [q for q in questions if q.question_id in replay]
    if not questions:
        raise ValueError("No development questions")
    decomposer = OllamaQueryDecomposer() if args.llm_decomposition else None
    encoder = SentenceTransformerEncoder()
    ontology = OntologyService(
        semantic_encoder=encoder, linking_method=ConceptLinkingMethod.HYBRID,
        linking_threshold=0.65, query_linking_threshold=0.55, query_phrase_linking=True,
    )
    chunks, _ = ontology.index_chunks(chunks)
    retriever = InMemoryHybridRetriever(semantic_encoder=encoder, ontology_service=ontology)
    retriever.add(chunks)
    reranker = SentenceTransformerCrossEncoderReranker()
    grouped = defaultdict(list)
    for chunk in chunks:
        grouped[chunk.document_id].append(chunk)
    validated = Graph().parse(args.validated_graph, format="turtle") if args.validated_graph else None
    graphs = {
        paper: PaperEvidenceGraph(items, ontology, validated_graph=validated, source_grounded=args.source_grounded)
        for paper, items in grouped.items()
    }
    by_id = {chunk.id: chunk for chunk in chunks}
    rows = []
    started = perf_counter()
    for i, q in enumerate(questions, 1):
        before = perf_counter()
        pool = [
            item.chunk_id for item in retriever._rank_hybrid_candidates(q.query, POOL, q.document_id)
        ]
        conditions, decomposition_source = (
            decomposer.decompose(q.query) if decomposer else (decompose_question(q.query), "rule")
        )
        guard = decomposer.last_guard if decomposer else None
        if replay:
            clauses, guard = guard_conditions(q.query, [item["query"] for item in replay[q.question_id]["conditions"]])
            conditions = [EvidenceCondition(f"condition_{i}", clause) for i, clause in enumerate(clauses, 1)]
            decomposition_source = "guarded_replay"
        pairs = [(q.query, by_id[cid].text) for cid in pool]
        if len(conditions) > 1:
            pairs += [(condition.query, by_id[cid].text) for condition in conditions for cid in pool]
        scores = reranker.score_pairs(pairs)
        rel = dict(zip(pool, map(probability, scores[:len(pool)]), strict=True))
        coverage = {
            cid: [probability(scores[(j + 1) * len(pool) + index]) for j in range(len(conditions))]
            if len(conditions) > 1 else [rel[cid]]
            for index, cid in enumerate(pool)
        }
        ranks = sorted(pool, key=lambda cid: -rel[cid])
        # Reference uses the original, frozen Selective method (native pool 20).
        # All set-selection comparisons below use the exact same pool of 25.
        selective = (
            retriever._search_with_ontology(
                q.query, TOP_K, method=SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
                use_expansion=False, use_reranking=True, selective=True,
                document_id=q.document_id, candidate_budget=POOL,
            ) if args.matched_selective else retriever.search(
                q.query, TOP_K, SearchMethod.HYBRID_SELECTIVE_ONTOLOGY, q.document_id,
            )
        )
        graph = graphs[q.document_id]
        allowed = None if args.legacy_pilot else set(pool)
        constrained = graph.paths(pool[:SEEDS], constrained=True, allowed_source_ids=allowed)
        unrestricted = graph.paths(pool[:SEEDS], constrained=False, allowed_source_ids=allowed)
        decisions = {
            "decomposition_no_graph": select_evidence(by_id, pool, rel, coverage, {}),
            "unconstrained_graph": select_evidence(by_id, pool, rel, coverage, unrestricted, require_complete_path=not args.legacy_pilot),
            "ontology_constrained_graph": select_evidence(by_id, pool, rel, coverage, constrained, require_complete_path=not args.legacy_pilot),
            "constrained_no_coverage": select_evidence(by_id, pool, rel, coverage, constrained, use_coverage=False, require_complete_path=not args.legacy_pilot),
        }
        # A simple query uses the shared CE ranking, avoiding unnecessary graph intervention.
        if len(conditions) == 1 and not args.legacy_pilot:
            decisions = {name: [] for name in decisions}
        rankings = {
            "hybrid_cross_encoder": ranks[:TOP_K],
            "selective_reference": [item.chunk_id for item in selective],
            **{method: ([item.chunk_id for item in items] if items else ranks[:TOP_K]) for method, items in decisions.items()},
        }
        rows.append({
            "id": q.question_id, "paper": q.document_id, "query": q.query,
            "gold": sorted(q.relevant_chunk_ids), "conditions": [asdict(c) for c in conditions],
            "decomposition_source": decomposition_source,
            "decomposition_guard": guard,
            "decomposition_error": decomposer.last_error if decomposer else None,
            "pool": pool, "rankings": rankings,
            "selected": {method: [asdict(item) for item in items] for method, items in decisions.items()},
            "elapsed_seconds": perf_counter() - before,
        })
        if i % 5 == 0 or i == len(questions):
            print(f"{i}/{len(questions)}", flush=True)
    payload = {
        "dataset": str(DEV.relative_to(ROOT)),
        "dataset_sha256": hashlib.sha256(DEV.read_bytes()).hexdigest(),
        "ontology_sha256": hashlib.sha256(DEFAULT_ONTOLOGY_PATH.read_bytes()).hexdigest(),
        "config": {"pool": POOL, "top_k": TOP_K, "seeds": SEEDS, "max_hops": 3,
                   "embedding": encoder.model_name, "reranker": reranker.model_name,
                   "decomposition": "llm" if decomposer else "rule", "multi_gold_subset": args.multi_gold,
                   "complete_path_sources_required": not args.legacy_pilot,
                   "simple_fallback": "none" if args.legacy_pilot else "hybrid_cross_encoder",
                   "selective_pool": POOL if args.matched_selective else 20,
                   "source_grounded": args.source_grounded,
                   "validated_graph_sha256": hashlib.sha256(args.validated_graph.read_bytes()).hexdigest() if args.validated_graph else None,
                   "replay_decomposition": str(args.replay_decomposition) if args.replay_decomposition else None,
                   "note": "Development diagnostic; no final or independent evaluation."},
        "summary": {m: summarize(rows, m) for m in METHODS},
        "multi_condition_summary": {
            m: summarize([r for r in rows if len(r["conditions"]) > 1], m)
            for m in METHODS
        } if any(len(r["conditions"]) > 1 for r in rows) else {},
        "elapsed_seconds": perf_counter() - started,
        "cases": rows,
    }
    output.mkdir(parents=True)
    (output / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
