"""Experimental paper-scoped graph traversal and set-level evidence selection.

Existing Result Graph edges are heuristic candidates. Provenance shows where
they arose, not that a semantic relationship is independently verified.
"""
from __future__ import annotations

import re
from collections import defaultdict, deque
from dataclasses import dataclass
from math import exp

from rdflib import RDF, Graph, URIRef
from rdflib.namespace import SKOS

from app.models import Chunk
from app.ontology.service import QA, OntologyService
from app.rag.retriever import tokenize


@dataclass(frozen=True)
class EvidenceCondition:
    id: str
    query: str


@dataclass(frozen=True)
class EvidenceEdge:
    subject: str
    predicate: str
    object: str
    source_chunk_id: str
    reliability: float
    constrained: bool
    origin: str = "heuristic"
    source_quote: str | None = None


@dataclass(frozen=True)
class SelectedEvidence:
    chunk_id: str
    relevance: float
    coverage_gain: float
    relation_reliability: float
    redundancy: float
    score: float
    path: tuple[EvidenceEdge, ...]


ROLE_TYPES = {
    QA.resultUsesMethod: QA.Method,
    QA.resultUsesModel: QA.Model,
    QA.resultUsesDataset: QA.Dataset,
    QA.measuredBy: QA.Metric,
}
_CONDITION_CUES = (
    ("comparison", r"\b(?:compar(?:e|ed|ison)|better|worse|outperform\w*|baseline|versus|vs|so sanh|hon)\b",
     "comparison or baseline and its reported result"),
    ("dataset", r"\b(?:datasets?|corpora|corpus|benchmarks?|data set|tap du lieu)\b",
     "dataset or experimental data"),
    ("metric", r"\b(?:metrics?|accuracy|precision|recall|f1|bleu|mrr|ndcg|chi so)\b",
     "evaluation metric and reported value"),
    ("method", r"\b(?:models?|methods?|architectures?|approach(?:es)?|mo hinh|phuong phap)\b",
     "model or method and its role"),
)


def decompose_question(question: str) -> list[EvidenceCondition]:
    """Deterministic pilot. Preserve the original question in every condition."""
    normalized = " ".join(tokenize(question))
    matched = [
        EvidenceCondition(kind, f"{question} Evidence focus: {focus}.")
        for kind, pattern, focus in _CONDITION_CUES
        if re.search(pattern, normalized)
    ]
    # A question with one focus does not require an artificial decomposition.
    return matched if len(matched) >= 2 else [EvidenceCondition("question", question)]


class PaperEvidenceGraph:
    def __init__(
        self, chunks: list[Chunk], ontology: OntologyService,
        *, validated_graph: Graph | None = None, source_grounded: bool = False,
    ) -> None:
        if len({chunk.document_id for chunk in chunks}) > 1:
            raise ValueError("Evidence graph must be scoped to one paper")
        self.chunks = {chunk.id: chunk for chunk in chunks}
        self.nodes = {str(QA[f"chunk-{chunk.id}"]): chunk.id for chunk in chunks}
        self.adjacency: dict[str, list[tuple[str, EvidenceEdge]]] = defaultdict(list)
        self.edges: list[EvidenceEdge] = []
        rdf = ontology.graph

        def add(subject, predicate, obj, source, reliability, constrained, source_graph=rdf,
                *, origin="heuristic", quote=None):
            if (subject, predicate, obj) not in source_graph:
                return
            edge = EvidenceEdge(
                str(subject), str(predicate), str(obj), source, reliability, constrained, origin, quote
            )
            self.edges.append(edge)
            self.adjacency[edge.subject].append((edge.object, edge))
            self.adjacency[edge.object].append((edge.subject, edge))

        def mention_quote(entity, text, source_graph):
            labels = [
                str(label) for predicate in (SKOS.prefLabel, SKOS.altLabel)
                for label in source_graph.objects(entity, predicate)
            ]
            for label in labels:
                if not label.strip():
                    continue
                pattern = r"(?<!\w)" + r"\s+".join(re.escape(word) for word in label.split()) + r"(?!\w)"
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    return match.group(0)
            return None

        # A locally validated result observation can connect to an exact mention
        # in another chunk of this paper. Materialize these triples in a separate
        # graph so every traversed edge exists and has source provenance.
        mention_graph = Graph()
        if validated_graph is not None:
            local_results = set()
            for node, cid in self.nodes.items():
                for result in validated_graph.subjects(QA.hasEvidence, URIRef(node)):
                    quote = str(validated_graph.value(result, QA.resultNote) or "")
                    if quote and quote in self.chunks[cid].text:
                        local_results.add(result)
            for predicate, role in ROLE_TYPES.items():
                entities = {
                    entity for result in local_results
                    for entity in validated_graph.objects(result, predicate)
                    if isinstance(entity, URIRef) and (entity, RDF.type, role) in validated_graph
                }
                for entity in sorted(entities, key=str):
                    for node, cid in self.nodes.items():
                        label = mention_quote(entity, self.chunks[cid].text, validated_graph)
                        if label:
                            mention_graph.add((URIRef(node), QA.mentionsConcept, entity))
                            add(
                                URIRef(node), QA.mentionsConcept, entity, cid, 0.75, True,
                                mention_graph, origin="exact_validated_entity_mention", quote=label,
                            )

        for node, chunk_id in self.nodes.items():
            passage = URIRef(node)
            for entity in sorted(set(rdf.objects(passage, QA.mentionsConcept)), key=str):
                typed = any(ontology._is_instance_of(entity, kind) for kind in (
                    QA.Method, QA.Model, QA.Dataset, QA.Metric, QA.Task
                )) if isinstance(entity, URIRef) else False
                if isinstance(entity, URIRef):
                    quote = mention_quote(entity, self.chunks[chunk_id].text, rdf)
                    add(
                        passage, QA.mentionsConcept, entity, chunk_id, 0.55,
                        typed and (not source_grounded or quote is not None),
                        origin="exact_mention" if quote else "semantic_mention", quote=quote,
                    )

            for section in rdf.subjects(QA.hasChunk, passage):
                add(section, QA.hasChunk, passage, chunk_id, 0.4, False)
                for paper in rdf.subjects(QA.hasSection, section):
                    add(paper, QA.hasSection, section, chunk_id, 0.3, False)

            for result in sorted(set(rdf.subjects(QA.hasEvidence, passage)), key=str):
                add(result, QA.hasEvidence, passage, chunk_id, 1.0, not source_grounded)
                for predicate, role in ROLE_TYPES.items():
                    for entity in sorted(set(rdf.objects(result, predicate)), key=str):
                        if isinstance(entity, URIRef):
                            add(
                                result, predicate, entity, chunk_id, 0.65,
                                ontology._is_instance_of(entity, role) and not source_grounded,
                            )
                # A generic paper link is valid RDF but not a typed evidence connection.
                for paper in rdf.objects(result, QA.resultOf):
                    add(result, QA.resultOf, paper, chunk_id, 0.3, False)
            if validated_graph is not None:
                for result in validated_graph.subjects(QA.hasEvidence, passage):
                    quote = str(validated_graph.value(result, QA.resultNote) or "")
                    if not quote or quote not in self.chunks[chunk_id].text:
                        continue
                    add(
                        result, QA.hasEvidence, passage, chunk_id, 1.0, True, validated_graph,
                        origin="locally_validated_result", quote=quote,
                    )
                    for predicate, role in ROLE_TYPES.items():
                        for entity in validated_graph.objects(result, predicate):
                            if isinstance(entity, URIRef):
                                add(
                                    result, predicate, entity, chunk_id, 0.9,
                                    (entity, RDF.type, role) in validated_graph, validated_graph,
                                    origin="locally_validated_result", quote=quote,
                                )

    def paths(
        self, seed_ids: list[str], *, constrained: bool, max_hops: int = 3,
        allowed_source_ids: set[str] | None = None,
        required_origin: str | None = None,
    ) -> dict[str, tuple[EvidenceEdge, ...]]:
        if not 1 <= max_hops <= 3:
            raise ValueError("Use at most three hops")
        result: dict[str, tuple[EvidenceEdge, ...]] = {}
        for seed_id in seed_ids:
            start = str(QA[f"chunk-{seed_id}"])
            if start not in self.nodes:
                continue
            queue = deque([(start, (), frozenset([start]))])
            while queue:
                node, path, visited = queue.popleft()
                if node in self.nodes and node != start and len(path) >= 2 and (
                    required_origin is None or any(edge.origin == required_origin for edge in path)
                ):
                    cid = self.nodes[node]
                    existing = result.get(cid)
                    if existing is None or (
                        min(e.reliability for e in path), -len(path)
                    ) > (min(e.reliability for e in existing), -len(existing)):
                        result[cid] = path
                if len(path) == max_hops:
                    continue
                for neighbor, edge in self.adjacency.get(node, []):
                    if (
                        neighbor in visited or (constrained and not edge.constrained)
                        or (allowed_source_ids is not None and edge.source_chunk_id not in allowed_source_ids)
                    ):
                        continue
                    queue.append((neighbor, (*path, edge), visited | {neighbor}))
        return result


def probability(score: float) -> float:
    """Bound a cross-encoder logit; used as a ranking signal, not calibrated confidence."""
    return 1.0 / (1.0 + exp(-max(-60.0, min(60.0, score))))


def select_evidence(
    chunks: dict[str, Chunk],
    candidate_ids: list[str],
    relevance: dict[str, float],
    condition_scores: dict[str, list[float]],
    paths: dict[str, tuple[EvidenceEdge, ...]],
    *,
    limit: int = 5,
    use_coverage: bool = True,
    require_complete_path: bool = False,
) -> list[SelectedEvidence]:
    """Greedy set selection inside a common fixed candidate pool.

    All graph paths and source chunks are auditable. Coverage is a semantic
    proxy, never an entailment verdict; graph reliability is a declared prior.
    """
    if not candidate_ids:
        return []
    covered = [0.0] * len(condition_scores[candidate_ids[0]])
    selected: list[SelectedEvidence] = []
    words = {cid: set(tokenize(chunks[cid].text)) for cid in candidate_ids}
    remaining = list(dict.fromkeys(candidate_ids))
    while remaining and len(selected) < limit:
        options = []
        selected_ids = {item.chunk_id for item in selected}
        for cid in remaining:
            rel = relevance[cid]
            scores = condition_scores[cid]
            gain = sum(max(0.0, value - old) for value, old in zip(scores, covered, strict=True))
            gain = gain / max(1, len(covered)) if use_coverage else 0.0
            path = paths.get(cid, ())
            if require_complete_path and not {edge.source_chunk_id for edge in path} <= selected_ids | {cid}:
                path = ()
            reliability = min((edge.reliability for edge in path), default=0.0)
            redundancy = max((
                len(words[cid] & words[x.chunk_id]) / max(1, len(words[cid] | words[x.chunk_id]))
                for x in selected
            ), default=0.0)
            score = 0.55 * rel + 0.30 * gain + 0.10 * reliability - 0.05 * redundancy
            options.append(SelectedEvidence(cid, rel, gain, reliability, redundancy, score, path))
        best = max(options, key=lambda item: (item.score, -remaining.index(item.chunk_id)))
        selected.append(best)
        remaining.remove(best.chunk_id)
        covered = [
            max(old, new) for old, new in zip(covered, condition_scores[best.chunk_id], strict=True)
        ]
    return selected

