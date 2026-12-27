"""Development-only test of passage-seeded ontology candidate expansion.

Inspired by HippoRAG 2's passage seeds and personalized PageRank. This is
an ablation on existing RDF edges, not an implementation of HippoRAG 2.
"""

import hashlib
import json
from collections import defaultdict, deque
from itertools import pairwise
from pathlib import Path
from time import perf_counter

import numpy as np
from rdflib import URIRef
from rdflib.namespace import SKOS

from app.evaluation.benchmark import evaluate_ranking
from app.models import ConceptLinkingMethod
from app.ontology.service import DEFAULT_ONTOLOGY_PATH, QA, OntologyService
from app.rag.reranker import SentenceTransformerCrossEncoderReranker
from app.rag.retriever import InMemoryHybridRetriever, SentenceTransformerEncoder
from scripts.run_benchmark import load_dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evaluation/qasper_document_scoped_development_v10"
OUT = ROOT / "evaluation/passage_seeded_ontology_development_v1"
BASE_DEPTH = 20
EXTRA = 5
SEEDS = 5
DAMPING = 0.85


class PassageGraph:
    def __init__(self, passage_ids, edges):
        self.passages = {str(URIRef(f"{QA}chunk-{cid}")): cid for cid in passage_ids}
        self.nodes = sorted(
            set(self.passages) | {node for left, right, _ in edges for node in (left, right)}
        )
        self.positions = {node: i for i, node in enumerate(self.nodes)}
        self.adjacency = defaultdict(set)
        matrix = np.zeros((len(self.nodes), len(self.nodes)), dtype=np.float64)
        for left, right, weight in edges:
            if left == right:
                continue
            i, j = self.positions[left], self.positions[right]
            matrix[i, j] = matrix[j, i] = max(matrix[i, j], weight)
            self.adjacency[left].add(right)
            self.adjacency[right].add(left)
        degrees = matrix.sum(axis=1)
        self.dangling = degrees == 0
        self.transition = matrix / np.where(degrees > 0, degrees, 1)[:, None]

    def expand(self, seed_ids, exclude, limit):
        seed = np.zeros(len(self.nodes), dtype=np.float64)
        start_nodes = [str(URIRef(f"{QA}chunk-{cid}")) for cid in seed_ids]
        for rank, node in enumerate(start_nodes, 1):
            seed[self.positions[node]] = 1 / rank
        if not seed.sum():
            return []
        seed /= seed.sum()
        score = seed.copy()
        for _ in range(100):
            updated = (1 - DAMPING) * seed + DAMPING * (
                score @ self.transition + score[self.dangling].sum() * seed
            )
            if np.linalg.norm(updated - score, ord=1) < 1e-9:
                score = updated
                break
            score = updated
        ranked = sorted(self.passages, key=lambda n: (-score[self.positions[n]], n))
        return [
            self.passages[node]
            for node in ranked
            if self.passages[node] not in exclude and score[self.positions[node]] > 1e-12
        ][:limit]

    def evidence_path(self, seed_ids, target_id):
        target = str(URIRef(f"{QA}chunk-{target_id}"))
        starts = [str(URIRef(f"{QA}chunk-{cid}")) for cid in seed_ids]
        queue = deque((node, [node]) for node in starts)
        visited = set(starts)
        while queue:
            node, path = queue.popleft()
            if node == target:
                return path
            for neighbor in sorted(self.adjacency[node] - visited):
                visited.add(neighbor)
                queue.append((neighbor, path + [neighbor]))
        return []


def build_graphs(chunks, ontology):
    by_document = defaultdict(list)
    for chunk in chunks:
        by_document[chunk.document_id].append(chunk)
    graphs = {}
    rdf = ontology.graph
    for document, local_chunks in by_document.items():
        ids = [chunk.id for chunk in local_chunks]
        passages = [URIRef(f"{QA}chunk-{cid}") for cid in ids]
        structural = [(str(left), str(right), 1.0) for left, right in pairwise(passages)]
        typed = []
        concepts = set()
        for passage in passages:
            for concept in rdf.objects(passage, QA.mentionsConcept):
                if isinstance(concept, URIRef):
                    concepts.add(concept)
                    typed.append((str(passage), str(concept), 1.0))
            for evidence in rdf.subjects(QA.hasEvidence, passage):
                typed.append((str(passage), str(evidence), 1.0))
                for predicate in (
                    QA.resultUsesMethod,
                    QA.resultUsesModel,
                    QA.resultUsesDataset,
                    QA.measuredBy,
                ):
                    for value in rdf.objects(evidence, predicate):
                        if isinstance(value, URIRef):
                            concepts.add(value)
                            typed.append((str(evidence), str(value), 1.0))
        # Only local concept nodes: no walks through another paper or generic ontology hubs.
        for concept in sorted(concepts):
            for predicate in (SKOS.broader, SKOS.narrower, SKOS.related, QA.relatedTo):
                for neighbor in rdf.objects(concept, predicate):
                    if neighbor in concepts:
                        typed.append((str(concept), str(neighbor), 0.5))
        graphs[document] = {
            "adjacency": PassageGraph(ids, structural),
            "ontology": PassageGraph(ids, typed),
            "adjacency_ontology": PassageGraph(ids, structural + typed),
        }
    return graphs


def summarize(rows, method):
    pools = [row["pools"][method] for row in rows]
    rankings = [row["rankings"][method] for row in rows]
    golds = [set(row["gold"]) for row in rows]
    scores = [evaluate_ranking(rank, gold, k=5) for rank, gold in zip(rankings, golds, strict=True)]
    added = [
        gold & (set(pool) - set(row["pools"]["hybrid20"]))
        for row, pool, gold in zip(rows, pools, golds, strict=True)
    ]
    return {
        "candidate_hit": sum(
            bool(gold & set(pool)) for pool, gold in zip(pools, golds, strict=True)
        ),
        "candidate_recall": sum(
            len(gold & set(pool)) / len(gold) for pool, gold in zip(pools, golds, strict=True)
        )
        / len(rows),
        "new_gold_questions": sum(bool(items) for items in added),
        "new_gold_chunks": sum(map(len, added)),
        "rescued_candidate_misses": sum(
            bool(items) and not (gold & set(row["pools"]["hybrid20"]))
            for row, gold, items in zip(rows, golds, added, strict=True)
        ),
        "hit@5": sum(
            bool(set(rank[:5]) & gold) for rank, gold in zip(rankings, golds, strict=True)
        ),
        "recall@5": sum(s.recall_at_k for s in scores) / len(scores),
        "mrr@5": sum(s.reciprocal_rank for s in scores) / len(scores),
        "ndcg@5": sum(s.ndcg_at_k for s in scores) / len(scores),
    }


def main(dataset=None, output=OUT, expected_digest=None):
    if dataset is None:
        dataset = DATA / "qasper_development.json"
        config = json.loads((DATA / "query_threshold_055_config.json").read_text(encoding="utf-8"))
        expected_digest = config["dataset_sha256"]
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    if digest != expected_digest:
        raise ValueError("Dataset hash mismatch")
    if output != OUT and (output / "results.json").exists():
        raise FileExistsError("Validation results already exist")
    chunks, questions = load_dataset(dataset)
    encoder = SentenceTransformerEncoder()
    reranker = SentenceTransformerCrossEncoderReranker()
    ontology = OntologyService(
        semantic_encoder=encoder,
        linking_method=ConceptLinkingMethod.HYBRID,
        linking_threshold=0.65,
        query_linking_threshold=0.55,
        query_phrase_linking=True,
    )
    chunks, _ = ontology.index_chunks(chunks)
    retriever = InMemoryHybridRetriever(semantic_encoder=encoder, ontology_service=ontology)
    retriever.add(chunks)
    by_id = {chunk.id: chunk for chunk in chunks}
    graphs = build_graphs(chunks, ontology)
    rows = []
    started = perf_counter()
    print(f"Indexed {len(chunks)} chunks; {len(questions)} questions", flush=True)
    for index, question in enumerate(questions, 1):
        base = [
            item.chunk_id
            for item in retriever._rank_hybrid_candidates(
                question.query, BASE_DEPTH, question.document_id
            )
        ]
        expanded = [
            item.chunk_id
            for item in retriever._rank_hybrid_candidates(
                question.query, BASE_DEPTH + EXTRA, question.document_id
            )
        ]
        text_extra = [cid for cid in expanded if cid not in base]
        budget = min(BASE_DEPTH + EXTRA, len(base) + len(text_extra))
        pools = {"hybrid20": base, "hybrid25": (base + text_extra)[:budget]}
        graph_additions, paths = {}, {}
        for name, graph in graphs[question.document_id].items():
            candidates = graph.expand(base[:SEEDS], set(base), budget - len(base))
            graph_additions[name] = candidates
            paths[name] = {cid: graph.evidence_path(base[:SEEDS], cid) for cid in candidates}
            pools[name] = list(dict.fromkeys(base + candidates + text_extra))[:budget]
        # Score the union once so every candidate receives exactly the same reranker score.
        all_ids = list(dict.fromkeys(cid for pool in pools.values() for cid in pool))
        values = reranker.score_pairs([(question.query, by_id[cid].text) for cid in all_ids])
        scores = dict(zip(all_ids, values, strict=True))
        rankings = {
            name: sorted(pool, key=lambda cid: -scores[cid])[:5] for name, pool in pools.items()
        }
        rows.append(
            {
                "question_id": question.question_id,
                "query": question.query,
                "paper": question.document_id,
                "gold": sorted(question.relevant_chunk_ids),
                "pools": pools,
                "rankings": rankings,
                "graph_additions": graph_additions,
                "paths": paths,
            }
        )
        if index % 10 == 0:
            print(f"{index}/{len(questions)}", flush=True)
    summary = {method: summarize(rows, method) for method in rows[0]["pools"]}
    report = {
        "scope": f"{output.name}; existing RDF, passage-seeded PPR, shared cross-encoder.",
        "dataset_sha256": digest,
        "ontology_sha256": hashlib.sha256(DEFAULT_ONTOLOGY_PATH.read_bytes()).hexdigest(),
        "config": {
            "base_depth": BASE_DEPTH,
            "extra": EXTRA,
            "seeds": SEEDS,
            "damping": DAMPING,
            "embedding": encoder.model_name,
            "reranker": reranker.model_name,
        },
        "elapsed_seconds": perf_counter() - started,
        "summary": summary,
        "rows": rows,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
