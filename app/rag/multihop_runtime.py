"""Experimental shared-budget retrieval modes for condition-level verification."""
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from rdflib import Graph

from app.models import SearchMethod, SearchResult
from app.rag.multihop import (
    EvidenceCondition,
    EvidenceEdge,
    PaperEvidenceGraph,
    probability,
    select_evidence,
)
from app.rag.query_decomposition import guard_conditions
from app.rag.retriever import InMemoryHybridRetriever


class MultiHopMode(str, Enum):
    HYBRID_CE = "hybrid_ce"
    SELECTIVE = "selective"
    DECOMPOSED = "decomposed"
    UNCONSTRAINED = "unconstrained"
    CONSTRAINED = "constrained"
    NO_COVERAGE = "constrained_no_coverage"


class Decomposer(Protocol):
    def decompose(self, question: str) -> tuple[list[EvidenceCondition], str]: ...


class PairScorer(Protocol):
    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]: ...


@dataclass(frozen=True)
class MultiHopSelection:
    mode: MultiHopMode
    effective_mode: MultiHopMode
    conditions: list[EvidenceCondition]
    decomposition_source: str
    candidate_ids: list[str]
    evidence: list[SearchResult]
    paths: dict[str, tuple[EvidenceEdge, ...]]


class MultiHopRetriever:
    POOL = 25
    SEEDS = 5

    def __init__(self, retriever: InMemoryHybridRetriever, scorer: PairScorer, decomposer: Decomposer, *, validated_graph: Graph | None = None) -> None:
        self.retriever = retriever
        self.scorer = scorer
        self.decomposer = decomposer
        self.validated_graph = validated_graph

    def retrieve(self, question: str, document_id: str, mode: MultiHopMode, limit: int = 5) -> MultiHopSelection:
        if not document_id or not 1 <= limit <= 5:
            raise ValueError("Require one document and 1–5 evidence chunks")
        pool = self.retriever._rank_hybrid_candidates(question, self.POOL, document_id)
        pool_ids = [item.chunk_id for item in pool]
        if any(item.document_id != document_id for item in pool):
            raise ValueError("Candidate scope mismatch")
        conditions = [EvidenceCondition("question", question)]
        source = "original"
        effective = mode
        if mode not in {MultiHopMode.HYBRID_CE, MultiHopMode.SELECTIVE}:
            _, guard = guard_conditions(question, [question])
            if guard != "single_target":
                conditions, source = self.decomposer.decompose(question)
            if len(conditions) <= 1:
                conditions = [EvidenceCondition("question", question)]
                effective = MultiHopMode.HYBRID_CE
        if not pool:
            return MultiHopSelection(mode, effective, conditions, source, [], [], {})
        by_id = {item.chunk_id: item for item in pool}
        if effective == MultiHopMode.SELECTIVE:
            selected = self.retriever._search_with_ontology(question, limit, method=SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
                use_expansion=False, use_reranking=True, selective=True, document_id=document_id, candidate_budget=self.POOL)
            if not {item.chunk_id for item in selected} <= set(pool_ids):
                raise ValueError("Selective candidate budget mismatch")
            return MultiHopSelection(mode, effective, conditions, source, pool_ids, [item.model_copy(update={"evidence_path": []}) for item in selected], {})
        pairs = [(question, item.text) for item in pool]
        if len(conditions) > 1:
            pairs.extend((condition.query, item.text) for condition in conditions for item in pool)
        scores = self.scorer.score_pairs(pairs)
        if len(scores) != len(pairs):
            raise ValueError("Cross-encoder score count mismatch")
        relevance = dict(zip(pool_ids, map(probability, scores[:len(pool)]), strict=True))
        if effective == MultiHopMode.HYBRID_CE:
            ids = sorted(pool_ids, key=lambda cid: -relevance[cid])[:limit]
            evidence = [by_id[cid].model_copy(update={"method": SearchMethod.HYBRID_CROSS_ENCODER, "score": relevance[cid], "evidence_path": []}) for cid in ids]
            return MultiHopSelection(mode, effective, conditions, source, pool_ids, evidence, {})
        coverage = {cid: [probability(scores[(j + 1) * len(pool) + i]) for j in range(len(conditions))] for i, cid in enumerate(pool_ids)}
        chunks = {cid: chunk for cid, chunk in self.retriever._chunks_by_id.items() if chunk.document_id == document_id}
        paths = {}
        if effective != MultiHopMode.DECOMPOSED and self.retriever.ontology is not None:
            graph = PaperEvidenceGraph(list(chunks.values()), self.retriever.ontology, validated_graph=self.validated_graph, source_grounded=True)
            paths = graph.paths(pool_ids[:self.SEEDS], constrained=effective != MultiHopMode.UNCONSTRAINED, allowed_source_ids=set(pool_ids))
        selected = select_evidence(chunks, pool_ids, relevance, coverage, paths, limit=limit,
            use_coverage=effective != MultiHopMode.NO_COVERAGE, require_complete_path=True)
        evidence = [by_id[item.chunk_id].model_copy(update={"score": max(0.0, item.score), "evidence_path": []}) for item in selected]
        # Path metadata remains separate: the verifier receives original sentences,
        # not graph edges presented as semantically verified facts.
        selected_paths = {item.chunk_id: item.path for item in selected if item.path}
        return MultiHopSelection(mode, effective, conditions, source, pool_ids, evidence, selected_paths)
