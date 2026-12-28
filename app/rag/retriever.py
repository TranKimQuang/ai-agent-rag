import re
import unicodedata
from threading import RLock
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from rank_bm25 import BM25Okapi

from app.models import Chunk, ConceptLinkingMethod, SearchMethod, SearchResult
from app.ontology.dataset_evidence import asks_for_dataset, dataset_evidence
from app.ontology.service import OntologyService

_TOKEN = re.compile(r"\w+", re.UNICODE)
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class SemanticModelError(RuntimeError):
    pass


def tokenize(text: str) -> list[str]:
    lowered = text.lower().replace("đ", "d")
    without_accents = "".join(
        character
        for character in unicodedata.normalize("NFD", lowered)
        if unicodedata.category(character) != "Mn"
    )
    return _TOKEN.findall(without_accents)


def retrieval_text(chunk: Chunk) -> str:
    """Return enriched index text while preserving the original citation text."""
    return chunk.retrieval_text or chunk.text


class InMemoryBM25Retriever:
    """Small development index. Data disappears when the server restarts."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._index: BM25Okapi | None = None
        self._lock = RLock()

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        with self._lock:
            self._chunks.extend(chunks)
            self._index = BM25Okapi(
                [tokenize(retrieval_text(chunk)) for chunk in self._chunks]
            )

    def search(
        self, query: str, limit: int = 5, document_id: str | None = None
    ) -> list[SearchResult]:
        tokens = tokenize(query)
        if not tokens or not self._index:
            return []

        with self._lock:
            scores = self._index.get_scores(tokens)
            ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)

            results: list[SearchResult] = []
            for index, score in ranked:
                if len(results) >= limit:
                    break
                chunk = self._chunks[index]
                if document_id is not None and chunk.document_id != document_id:
                    continue
                if not set(tokens).intersection(tokenize(retrieval_text(chunk))):
                    continue
                results.append(
                    SearchResult(
                        chunk_id=chunk.id,
                        document_id=chunk.document_id,
                        filename=chunk.filename,
                        page=chunk.page,
                        text=chunk.text,
                        method=SearchMethod.BM25,
                        score=max(float(score), 0.0),
                        bm25_score=max(float(score), 0.0),
                        chunk_concepts=chunk.concepts,
                    )
                )
            return results


class TextEncoder(Protocol):
    def encode(self, texts: list[str]) -> NDArray[np.float32]: ...


class ResultReranker(Protocol):
    def rerank(
        self, query: str, candidates: list[SearchResult]
    ) -> list[SearchResult]: ...


class SentenceTransformerEncoder:
    """Loads the multilingual embedding model only when semantic search is first used."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL, *, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._model: object | None = None

    def encode(self, texts: list[str]) -> NDArray[np.float32]:
        try:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                try:
                    self._model = SentenceTransformer(
                        self.model_name,
                        device=self.device,
                        local_files_only=True,
                    )
                except OSError:
                    self._model = SentenceTransformer(self.model_name, device=self.device)

            vectors = self._model.encode(  # type: ignore[attr-defined]
                texts,
                batch_size=32,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        except Exception as exc:
            raise SemanticModelError(
                f"Could not load or run embedding model '{self.model_name}'"
            ) from exc
        return np.asarray(vectors, dtype=np.float32)


class InMemorySemanticRetriever:
    """Cosine-similarity retrieval using normalized sentence embeddings."""

    def __init__(self, encoder: TextEncoder | None = None) -> None:
        self._chunks: list[Chunk] = []
        self._embeddings: NDArray[np.float32] | None = None
        self._encoder = encoder or SentenceTransformerEncoder()
        self._query_embeddings: dict[str, NDArray[np.float32]] = {}
        self._lock = RLock()

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        with self._lock:
            self._chunks.extend(chunks)
            self._embeddings = None

    def _ensure_index(self) -> None:
        if self._embeddings is None and self._chunks:
            self._embeddings = self._encoder.encode(
                [retrieval_text(chunk) for chunk in self._chunks]
            )

    def search(
        self, query: str, limit: int = 5, document_id: str | None = None
    ) -> list[SearchResult]:
        if not query.strip() or not self._chunks:
            return []

        with self._lock:
            self._ensure_index()
            if self._embeddings is None:
                return []

            query_vector = self._query_embeddings.get(query)
            if query_vector is None:
                query_vector = self._encoder.encode([query])[0]
                self._query_embeddings[query] = query_vector
            scores = self._embeddings @ query_vector
            ranked = np.argsort(scores)[::-1]

            results: list[SearchResult] = []
            for index in ranked:
                chunk = self._chunks[index]
                if document_id is not None and chunk.document_id != document_id:
                    continue
                score = min(max(float(scores[index]), 0.0), 1.0)
                results.append(
                    SearchResult(
                        chunk_id=chunk.id,
                        document_id=chunk.document_id,
                        filename=chunk.filename,
                        page=chunk.page,
                        text=chunk.text,
                        method=SearchMethod.SEMANTIC,
                        score=score,
                        semantic_score=score,
                        chunk_concepts=chunk.concepts,
                    )
                )
                if len(results) >= limit:
                    break
            return results


class InMemoryHybridRetriever:
    """Combines BM25 and semantic ranks with Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        *,
        semantic_encoder: TextEncoder | None = None,
        ontology_service: OntologyService | None = None,
        cross_encoder_reranker: ResultReranker | None = None,
        rrf_k: int = 60,
        ontology_weight: float = 0.05,
        selective_ontology_threshold: float = 0.85,
        graph_candidate_weight: float = 1.0,
        graph_include_related: bool = False,
    ) -> None:
        self.bm25 = InMemoryBM25Retriever()
        self.semantic = InMemorySemanticRetriever(semantic_encoder)
        self.ontology = ontology_service
        self.cross_encoder_reranker = cross_encoder_reranker
        self.rrf_k = rrf_k
        self.ontology_weight = ontology_weight
        self.selective_ontology_threshold = selective_ontology_threshold
        self.graph_candidate_weight = graph_candidate_weight
        self.graph_include_related = graph_include_related
        self._chunks_by_id: dict[str, Chunk] = {}

    def add(self, chunks: list[Chunk]) -> None:
        self._chunks_by_id.update({chunk.id: chunk for chunk in chunks})
        self.bm25.add(chunks)
        self.semantic.add(chunks)

    def document_terms(self, document_id: str | None = None) -> set[str]:
        """Return original surface terms for conservative query typo review."""
        return {
            term
            for chunk in self._chunks_by_id.values()
            if document_id is None or chunk.document_id == document_id
            for term in _TOKEN.findall(chunk.text)
            if len(term) >= 5
        }

    def search(
        self,
        query: str,
        limit: int = 5,
        method: SearchMethod = SearchMethod.HYBRID,
        document_id: str | None = None,
    ) -> list[SearchResult]:
        if method == SearchMethod.BM25:
            return self.bm25.search(query, limit, document_id)
        if method == SearchMethod.SEMANTIC:
            return self.semantic.search(query, limit, document_id)

        if method == SearchMethod.HYBRID_ONTOLOGY_EXPANSION:
            return self._search_with_ontology(
                query,
                limit,
                method=method,
                use_expansion=True,
                use_reranking=False,
                document_id=document_id,
            )
        if method == SearchMethod.HYBRID_ONTOLOGY_RERANK:
            return self._search_with_ontology(
                query,
                limit,
                method=method,
                use_expansion=False,
                use_reranking=True,
                document_id=document_id,
            )
        if method == SearchMethod.HYBRID_ONTOLOGY:
            return self._search_with_ontology(
                query,
                limit,
                method=method,
                use_expansion=True,
                use_reranking=True,
                document_id=document_id,
            )
        if method == SearchMethod.HYBRID_SELECTIVE_ONTOLOGY:
            return self._search_with_ontology(
                query,
                limit,
                method=method,
                use_expansion=False,
                use_reranking=True,
                selective=True,
                document_id=document_id,
            )
        if method == SearchMethod.RESULT_GRAPH:
            return self._search_result_graph(
                query,
                limit,
                document_id,
                fuse_hybrid=False,
            )
        if method == SearchMethod.HYBRID_RESULT_GRAPH:
            return self._search_result_graph(
                query,
                limit,
                document_id,
                fuse_hybrid=True,
            )
        if method == SearchMethod.HYBRID_ONTOLOGY_GRAPH:
            return self._search_with_graph_candidates(query, limit, document_id)
        if method in (
            SearchMethod.HYBRID_CONFIDENCE_ONTOLOGY_GRAPH,
            SearchMethod.HYBRID_CONFIDENCE_RESULT_GRAPH,
        ):
            return self._search_confidence_graph(query, limit, document_id, method)
        if method in (
            SearchMethod.HYBRID_CROSS_ENCODER,
            SearchMethod.HYBRID_EVIDENCE_ONTOLOGY,
            SearchMethod.HYBRID_ROLE_EVIDENCE,
        ):
            baseline, ontology = self.rank_evidence_pair(
                query, limit, document_id,
                include_ontology=method != SearchMethod.HYBRID_CROSS_ENCODER,
                role_aware=method == SearchMethod.HYBRID_ROLE_EVIDENCE,
            )
            return baseline if method == SearchMethod.HYBRID_CROSS_ENCODER else ontology
        if method == SearchMethod.HYBRID_ONTOLOGY_CROSS_ENCODER:
            if self.cross_encoder_reranker is None:
                raise SemanticModelError("Cross-encoder reranker is not configured")
            candidate_limit = max(limit * 4, 20)
            candidates = self._search_with_ontology(
                query,
                candidate_limit,
                method=SearchMethod.HYBRID_ONTOLOGY_RERANK,
                use_expansion=False,
                use_reranking=True,
                document_id=document_id,
            )
            reranked = self.cross_encoder_reranker.rerank(query, candidates)
            return [
                result.model_copy(update={"method": method})
                for result in reranked[:limit]
            ]

        return self._search_hybrid(query, limit, document_id)

    def _search_result_graph(
        self,
        query: str,
        limit: int,
        document_id: str | None,
        *,
        fuse_hybrid: bool,
    ) -> list[SearchResult]:
        method = (
            SearchMethod.HYBRID_RESULT_GRAPH
            if fuse_hybrid
            else SearchMethod.RESULT_GRAPH
        )
        if self.ontology is None:
            return (
                [
                    result.model_copy(update={"method": method})
                    for result in self._search_hybrid(query, limit, document_id)
                ]
                if fuse_hybrid
                else []
            )

        candidate_limit = max(limit * 4, 20)
        graph = self.ontology.result_evidence_candidates(
            query,
            document_id=document_id,
            limit=candidate_limit,
        )
        graph_by_id = {candidate.chunk_id: candidate for candidate in graph}
        if not fuse_hybrid:
            results = []
            for candidate in graph[:limit]:
                chunk = self._chunks_by_id.get(candidate.chunk_id)
                if chunk is None:
                    continue
                results.append(
                    SearchResult(
                        chunk_id=chunk.id,
                        document_id=chunk.document_id,
                        filename=chunk.filename,
                        page=chunk.page,
                        text=chunk.text,
                        method=method,
                        score=candidate.score,
                        ontology_score=candidate.score,
                        query_concepts=candidate.query_concepts,
                        chunk_concepts=chunk.concepts,
                        ontology_explanation=candidate.explanation,
                        evidence_path=candidate.evidence_path,
                    )
                )
            return results

        hybrid = self._rank_hybrid_candidates(query, candidate_limit, document_id)
        if not graph:
            return [
                result.model_copy(update={"method": method})
                for result in hybrid[:limit]
            ]

        by_id = {result.chunk_id: result for result in hybrid}
        fused = {
            result.chunk_id: 1.0 / (self.rrf_k + rank)
            for rank, result in enumerate(hybrid, start=1)
        }
        for rank, candidate in enumerate(graph, start=1):
            chunk = self._chunks_by_id.get(candidate.chunk_id)
            if chunk is None:
                continue
            by_id.setdefault(
                chunk.id,
                SearchResult(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    filename=chunk.filename,
                    page=chunk.page,
                    text=chunk.text,
                    method=method,
                    score=0.0,
                    chunk_concepts=chunk.concepts,
                ),
            )
            fused[chunk.id] = fused.get(chunk.id, 0.0) + (
                self.graph_candidate_weight / (self.rrf_k + rank)
            )

        ranked_ids = sorted(fused, key=fused.get, reverse=True)[:limit]
        results = []
        for chunk_id in ranked_ids:
            candidate = graph_by_id.get(chunk_id)
            update: dict[str, object] = {
                "method": method,
                "score": fused[chunk_id],
            }
            if candidate is not None:
                update.update(
                    {
                        "ontology_score": candidate.score,
                        "query_concepts": candidate.query_concepts,
                        "ontology_explanation": candidate.explanation,
                        "evidence_path": candidate.evidence_path,
                    }
                )
            results.append(by_id[chunk_id].model_copy(update=update))
        return results

    def _search_with_graph_candidates(
        self,
        query: str,
        limit: int,
        document_id: str | None,
    ) -> list[SearchResult]:
        if self.ontology is None:
            return self._search_hybrid(query, limit, document_id)

        candidate_limit = max(limit * 4, 20)
        hybrid = self._rank_hybrid_candidates(query, candidate_limit, document_id)
        graph = self.ontology.graph_chunk_candidates(
            query,
            document_id=document_id,
            include_related=self.graph_include_related,
            limit=candidate_limit,
        )
        if not graph:
            return [
                result.model_copy(update={"method": SearchMethod.HYBRID_ONTOLOGY_GRAPH})
                for result in hybrid[:limit]
            ]

        by_id = {result.chunk_id: result for result in hybrid}
        fused = {
            result.chunk_id: 1.0 / (self.rrf_k + rank)
            for rank, result in enumerate(hybrid, start=1)
        }
        graph_by_id = {candidate.chunk_id: candidate for candidate in graph}
        for rank, candidate in enumerate(graph, start=1):
            chunk = self._chunks_by_id.get(candidate.chunk_id)
            if chunk is None:
                continue
            if document_id is not None and chunk.document_id != document_id:
                continue
            by_id.setdefault(
                candidate.chunk_id,
                SearchResult(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    filename=chunk.filename,
                    page=chunk.page,
                    text=chunk.text,
                    method=SearchMethod.HYBRID_ONTOLOGY_GRAPH,
                    score=0.0,
                    chunk_concepts=chunk.concepts,
                ),
            )
            fused[candidate.chunk_id] = fused.get(candidate.chunk_id, 0.0) + (
                self.graph_candidate_weight
                / (self.rrf_k + rank)
            )

        ranked_ids = sorted(fused, key=lambda chunk_id: fused[chunk_id], reverse=True)
        results: list[SearchResult] = []
        for chunk_id in ranked_ids[:limit]:
            candidate = graph_by_id.get(chunk_id)
            update: dict[str, object] = {
                "method": SearchMethod.HYBRID_ONTOLOGY_GRAPH,
                "score": fused[chunk_id],
            }
            if candidate is not None:
                update.update(
                    {
                        "ontology_score": candidate.score,
                        "query_concepts": candidate.query_concepts,
                        "ontology_explanation": candidate.explanation,
                    }
                )
            results.append(by_id[chunk_id].model_copy(update=update))
        return results

    def rank_evidence_pair(
        self, query: str, limit: int = 5, document_id: str | None = None,
        *, include_ontology: bool = True, role_aware: bool = False,
    ) -> tuple[list[SearchResult], list[SearchResult]]:
        """Same Hybrid pool and cross-encoder scores for a paired ontology ablation."""
        if self.cross_encoder_reranker is None:
            raise SemanticModelError("Cross-encoder reranker is not configured")
        depth = max(limit * 4, 20)
        candidates = self._rank_hybrid_candidates(query, depth, document_id)
        if not candidates:
            return [], []
        ranked = self.cross_encoder_reranker.rerank(query, candidates)
        low = min(item.score for item in ranked)
        high = max(item.score for item in ranked)
        spread = high - low
        baseline = [
            item.model_copy(update={
                "method": SearchMethod.HYBRID_CROSS_ENCODER,
                "score": (item.score - low) / spread if spread > 0 else 1.0,
            })
            for item in ranked
        ]
        if role_aware:
            return baseline[:limit], self.rank_dataset_role_evidence(query, baseline, limit)
        if self.ontology is None or not include_ontology:
            return baseline[:limit], [
                item.model_copy(update={"method": SearchMethod.HYBRID_EVIDENCE_ONTOLOGY})
                for item in baseline[:limit]
            ]

        expansion = self.ontology.expand_query(query, document_id=document_id)
        graph_by_id = {}
        for path in self.ontology.result_evidence_candidates(
            query, document_id=document_id, limit=max(len(self._chunks_by_id), 1)
        ):
            previous = graph_by_id.get(path.chunk_id)
            if previous is None or path.score > previous.score:
                graph_by_id[path.chunk_id] = path
        enhanced = []
        for item in baseline:
            match = self.ontology.score_context(
                query, item.text, query_concepts=expansion.query_concepts,
                chunk_concepts=item.chunk_concepts, chunk_id=item.chunk_id,
            )
            path = graph_by_id.get(item.chunk_id)
            graph_score = path.score if path else 0.0
            signal = min(max(match.score, graph_score, 0.0), 1.0)
            # Ontology can distinguish near-tied evidence but cannot rescue
            # a passage scored irrelevant by the question-passage model alone.
            score = item.score * (1.0 + 0.10 * signal)
            enhanced.append(item.model_copy(update={
                "method": SearchMethod.HYBRID_EVIDENCE_ONTOLOGY,
                "score": score, "ontology_score": signal,
                "query_concepts": match.query_concepts,
                "evidence_path": path.evidence_path if path else [],
                "ontology_explanation": (
                    f"{match.explanation} Result path score={graph_score:.3f}; "
                    f"normalized cross-encoder={item.score:.3f}."
                ),
            }))
        return baseline[:limit], sorted(enhanced, key=lambda item: item.score, reverse=True)[:limit]

    @staticmethod
    def rank_dataset_role_evidence(
        query: str, baseline: list[SearchResult], limit: int,
    ) -> list[SearchResult]:
        """Use explicitly named dataset evidence only when Dataset is the target role."""
        targeted = asks_for_dataset(query)
        enhanced = []
        for item in baseline:
            evidence = dataset_evidence(item) if targeted else None
            signal = evidence.score if evidence else 0.0
            enhanced.append(item.model_copy(update={
                "method": SearchMethod.HYBRID_ROLE_EVIDENCE,
                "score": item.score * (1.0 + 0.10 * signal),
                "ontology_score": signal,
                "query_concepts": ["Dataset"] if targeted else [],
                "evidence_path": list(evidence.path) if evidence else [],
                "ontology_explanation": (
                    "Named dataset evidence: " + ", ".join(evidence.names)
                    if evidence else "No supported target-role evidence."
                ),
            }))
        return sorted(enhanced, key=lambda item: item.score, reverse=True)[:limit]

    def _search_confidence_graph(
        self,
        query: str,
        limit: int,
        document_id: str | None,
        method: SearchMethod,
    ) -> list[SearchResult]:
        """Experimental bounded graph bonus with independent text relevance."""
        depth = max(limit * 4, 20)
        hybrid = self._rank_hybrid_candidates(query, depth, document_id)
        if self.ontology is None or not hybrid:
            return [item.model_copy(update={"method": method}) for item in hybrid[:limit]]

        scoped_count = sum(
            document_id is None or chunk.document_id == document_id
            for chunk in self._chunks_by_id.values()
        )
        if method == SearchMethod.HYBRID_CONFIDENCE_RESULT_GRAPH:
            graph = self.ontology.result_evidence_candidates(
                query, document_id=document_id, limit=max(scoped_count, 1)
            )
        else:
            graph = self.ontology.graph_chunk_candidates(
                query, document_id=document_id,
                include_related=self.graph_include_related,
                limit=max(scoped_count, 1),
            )
        if not graph:
            return [item.model_copy(update={"method": method}) for item in hybrid[:limit]]

        # Query similarity breaks graph-score ties independently of chunk IDs.
        lexical = self.bm25.search(query, scoped_count, document_id)
        semantic = self.semantic.search(query, scoped_count, document_id)
        bm25 = {item.chunk_id: item.score for item in lexical}
        cosine = {item.chunk_id: item.score for item in semantic}
        full_rrf: dict[str, float] = {}
        for ranking in (lexical, semantic):
            for rank, item in enumerate(ranking, 1):
                full_rrf[item.chunk_id] = (
                    full_rrf.get(item.chunk_id, 0.0) + 1 / (self.rrf_k + rank)
                )
        max_bm25 = max(bm25.values(), default=0.0) or 1.0
        max_cosine = max(cosine.values(), default=0.0) or 1.0
        max_rrf = hybrid[0].score
        pool_floor = hybrid[-1].score
        # One graph contribution per chunk, choosing the strongest path.
        best = {}
        for candidate in graph:
            prior = best.get(candidate.chunk_id)
            if prior is None or candidate.score > prior.score:
                best[candidate.chunk_id] = candidate

        results = {item.chunk_id: item.model_copy(update={"method": method}) for item in hybrid}
        for chunk_id, candidate in best.items():
            chunk = self._chunks_by_id.get(chunk_id)
            if chunk is None or (document_id is not None and chunk.document_id != document_id):
                continue
            relevance = 0.5 * (
                bm25.get(chunk_id, 0.0) / max_bm25
                + cosine.get(chunk_id, 0.0) / max_cosine
            )
            confidence = min(max(candidate.score, 0.0), 1.0)
            bonus = 0.15 * max_rrf * confidence * relevance
            if bonus == 0:
                continue
            previous = results.get(chunk_id)
            # An outside-pool candidate must earn promotion through graph evidence.
            base = previous.score if previous else min(full_rrf.get(chunk_id, 0.0), pool_floor)
            if previous is None:
                previous = SearchResult(
                    chunk_id=chunk_id, document_id=chunk.document_id,
                    filename=chunk.filename, page=chunk.page, text=chunk.text,
                    method=method, score=base, chunk_concepts=chunk.concepts,
                    bm25_score=bm25.get(chunk_id), semantic_score=cosine.get(chunk_id),
                )
            results[chunk_id] = previous.model_copy(update={
                "score": base + bonus,
                "ontology_score": confidence,
                "query_concepts": candidate.query_concepts,
                "evidence_path": getattr(candidate, "evidence_path", []),
                "ontology_explanation": (
                    f"{candidate.explanation} Text relevance={relevance:.3f}; "
                    f"graph bonus={bonus:.6f}; base RRF={base:.6f}."
                ),
            })
        return sorted(results.values(), key=lambda item: item.score, reverse=True)[:limit]

    def _search_hybrid(
        self, query: str, limit: int, document_id: str | None = None
    ) -> list[SearchResult]:
        candidate_limit = max(limit * 4, 20)
        return self._rank_hybrid_candidates(query, candidate_limit, document_id)[:limit]

    def _rank_hybrid_candidates(
        self,
        query: str,
        candidate_limit: int,
        document_id: str | None = None,
    ) -> list[SearchResult]:
        bm25_results = self.bm25.search(query, candidate_limit, document_id)
        semantic_results = self.semantic.search(query, candidate_limit, document_id)

        by_id: dict[str, SearchResult] = {}
        fused_scores: dict[str, float] = {}
        bm25_scores = {result.chunk_id: result.score for result in bm25_results}
        semantic_scores = {result.chunk_id: result.score for result in semantic_results}

        for results in (bm25_results, semantic_results):
            for rank, result in enumerate(results, start=1):
                by_id.setdefault(result.chunk_id, result)
                fused_scores[result.chunk_id] = fused_scores.get(result.chunk_id, 0.0) + (
                    1.0 / (self.rrf_k + rank)
                )

        ranked_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)[
            :candidate_limit
        ]
        return [
            by_id[chunk_id].model_copy(
                update={
                    "method": SearchMethod.HYBRID,
                    "score": fused_scores[chunk_id],
                    "bm25_score": bm25_scores.get(chunk_id),
                    "semantic_score": semantic_scores.get(chunk_id),
                }
            )
            for chunk_id in ranked_ids
        ]

    def _search_with_ontology(
        self,
        query: str,
        limit: int,
        *,
        method: SearchMethod,
        use_expansion: bool,
        use_reranking: bool,
        selective: bool = False,
        document_id: str | None,
        candidate_budget: int | None = None,
    ) -> list[SearchResult]:
        if self.ontology is None:
            return self._search_hybrid(query, limit, document_id)

        expansion = self.ontology.expand_query(query, document_id=document_id)
        retrieval_query = expansion.expanded_query if use_expansion else query
        candidate_limit = max(limit * 4, 20) if candidate_budget is None else candidate_budget
        if candidate_limit < limit:
            raise ValueError("Candidate budget must be at least the result limit")
        candidates = self._rank_hybrid_candidates(
            retrieval_query, candidate_limit, document_id
        )
        if not candidates:
            return []

        if not use_reranking:
            return [
                candidate.model_copy(
                    update={
                        "method": method,
                        "query_concepts": expansion.query_concepts,
                        "expanded_query": expansion.expanded_query,
                        "ontology_explanation": "Ontology query expansion only.",
                    }
                )
                for candidate in candidates[:limit]
            ]

        max_rrf = max(candidate.score for candidate in candidates) or 1.0
        query_concepts = expansion.query_concepts
        candidate_matches = []
        for candidate in candidates:
            if candidate.chunk_concepts or self.ontology.is_chunk_indexed(
                candidate.chunk_id
            ):
                match = self.ontology.score_context(
                    query,
                    candidate.text,
                    query_concepts=query_concepts,
                    chunk_concepts=candidate.chunk_concepts,
                    chunk_id=candidate.chunk_id,
                )
            else:
                # Raw chunks added directly to the retriever may not have gone
                # through ontology indexing yet. Keep that supported while the
                # normal ingestion path reuses its prelinked concepts.
                match = self.ontology.score_context(
                    query,
                    candidate.text,
                    chunk_id=candidate.chunk_id,
                )
            candidate_matches.append((candidate, match))

        gate_features: dict[str, float] = {}
        ontology_confidence = 1.0
        gate_applied = True
        effective_weight = self.ontology_weight
        if selective:
            links = self.ontology.link_query_concepts(
                query,
                document_id=document_id,
            )
            best_link = links[0] if links else None
            second_score = links[1].score if len(links) > 1 else 0.0
            link_confidence = best_link.score if best_link is not None else 0.0
            if best_link is None:
                ambiguity_margin = 0.0
                source_reliability = 0.0
            elif best_link.source == ConceptLinkingMethod.ALIAS:
                # Exact aliases are deterministic matches. Multiple accepted
                # aliases can represent different concepts in the same query
                # (for example QA and NLP), so they are not competing
                # candidates and must not reduce the ambiguity margin.
                ambiguity_margin = 1.0
                source_reliability = 1.0
            else:
                ambiguity_margin = (
                    max(best_link.score - second_score, 0.0)
                    if len(links) > 1
                    else max(
                        (best_link.score - self.ontology.query_linking_threshold)
                        / max(1.0 - self.ontology.query_linking_threshold, 1e-9),
                        0.0,
                    )
                )
                source_reliability = 0.75

            specificity = max(
                (match.specificity for _, match in candidate_matches),
                default=0.0,
            )
            relation_strength = max(
                (match.relation_score for _, match in candidate_matches),
                default=0.0,
            )
            result_context = max(
                (match.result_context_score for _, match in candidate_matches),
                default=0.0,
            )
            gate_features = {
                "link_confidence": link_confidence,
                "ambiguity_margin": ambiguity_margin,
                "source_reliability": source_reliability,
                "specificity": specificity,
                "relation_strength": relation_strength,
                "result_context": result_context,
            }
            ontology_confidence = min(
                max(
                    (0.30 * link_confidence)
                    + (0.15 * ambiguity_margin)
                    + (0.15 * source_reliability)
                    + (0.15 * specificity)
                    + (0.15 * relation_strength)
                    + (0.10 * result_context),
                    0.0,
                ),
                1.0,
            )
            gate_applied = ontology_confidence >= self.selective_ontology_threshold
            effective_weight = self.ontology_weight if gate_applied else 0.0

        reranked: list[SearchResult] = []
        for candidate, match in candidate_matches:
            normalized_rrf = candidate.score / max_rrf
            # Ontology is a context-dependent bonus on top of retrieval evidence.
            # Multiplicative fusion prevents a weak candidate from jumping to the
            # top solely because it mentions a broad ontology concept.
            final_score = normalized_rrf * (
                1.0 + (effective_weight * match.score)
            )
            reranked.append(
                candidate.model_copy(
                    update={
                        "method": method,
                        "score": final_score,
                        "ontology_score": match.score,
                        "ontology_confidence": ontology_confidence if selective else None,
                        "ontology_gate_applied": gate_applied if selective else None,
                        "effective_ontology_weight": effective_weight if selective else None,
                        "ontology_gate_features": gate_features if selective else {},
                        "query_concepts": match.query_concepts,
                        "chunk_concepts": match.chunk_concepts,
                        "expanded_query": expansion.expanded_query if use_expansion else None,
                        "ontology_explanation": (
                            (
                                f"Selective gate {'applied' if gate_applied else 'skipped'} "
                                f"(confidence={ontology_confidence:.3f}, "
                                f"threshold={self.selective_ontology_threshold:.3f}, "
                                f"lambda={effective_weight:.3f}). "
                            )
                            if selective
                            else ""
                        )
                        + match.explanation,
                    }
                )
            )

        return sorted(reranked, key=lambda result: result.score, reverse=True)[:limit]
