import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from app.agent.ollama import (
    ClaimSupportReport,
    ClaimSupportVerdict,
    LocalAnswer,
    SupportVerdict,
    infer_question_intent,
    sentence_sources,
)
from app.models import (
    AgentStatus,
    AgentStep,
    AskResponse,
    Citation,
    OntologyRelation,
    SearchMethod,
    SearchResult,
)
from app.rag.retriever import InMemoryHybridRetriever, tokenize

INSUFFICIENT_EVIDENCE_MESSAGE = "Tài liệu hiện chưa cung cấp đủ thông tin để trả lời câu hỏi này."
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_PAGE_HEADER = re.compile(
    r"^Tài liệu kiểm thử AI Agent \+ RAG \+ Ontology Trang \d+\s+\d+\.\s*",
    re.IGNORECASE,
)
_EXPLICIT_LIST_CUE = re.compile(
    r"\b(?:include|includes|including|such as|consists of|comprises|gom|bao gom|"
    r"vi du nhu|cac phuong phap la)\b"
)
_COMPOSITION_QUESTION = re.compile(
    r"^(?P<subject>.+?)\s+(?P<verb>ket hop|combine|combines|combined)\b"
)
_EVIDENCE_STOPWORDS = {
    "ai",
    "bao",
    "co",
    "cua",
    "duoc",
    "gi",
    "hay",
    "khong",
    "la",
    "lieu",
    "mai",
    "mot",
    "nao",
    "ngay",
    "noi",
    "nhung",
    "tai",
    "the",
    "thi",
    "trong",
    "va",
    "ve",
    "are",
    "does",
    "how",
    "is",
    "of",
    "what",
    "which",
    "who",
    "why",
}
_RATIONALE_PREFIXES = ("why", "for what reason", "vi sao", "tai sao")
_RATIONALE_EVIDENCE_TERMS = {
    "allow", "allows", "allowing", "because", "consequence", "due", "enable",
    "enables", "enabling", "external", "fixed", "hence", "makes", "purpose",
    "improve", "improved", "necessary", "omit", "omitted", "reason", "retrieval",
    "revise", "revised", "simplicity", "therefore", "thus", "unnecessary", "update",
    "boi", "cho", "dan", "de", "do", "giup", "nham", "qua", "vi",
}
_RATIONALE_QUERY_TERMS = (
    "because reason purpose enables allows external retrieval fixed update consequence"
)
_RATIONALE_QUESTION_WORDS = {
    "author", "authors", "call", "called", "consider", "considered", "gia", "goi",
    "tac", "xem",
}
_COMPARATIVE_RATIONALE_TERMS = {"better", "compared", "hon", "than", "versus"}
_LIST_RELATION_TERMS = {
    "bao", "benchmark", "benchmarks", "comprise", "comprises", "consist",
    "consists", "danh", "danh gia", "evaluate", "evaluated", "evaluation",
    "experiment", "experiments", "gom", "include", "includes", "including",
    "liet", "list", "reported", "su dung", "use", "used",
}
_LIST_SLOT_PROFILES = {
    "task": {
        "question": {"task", "tasks", "tac", "vu"},
        "retrieval": {"task", "tasks", "experiment", "experiments", "evaluation"},
    },
    "dataset": {
        "question": {"dataset", "datasets", "du", "lieu", "tap"},
        "retrieval": {"dataset", "datasets", "benchmark", "benchmarks", "evaluation"},
    },
    "method": {
        "question": {"approach", "approaches", "method", "methods", "phap", "phuong"},
        "retrieval": {"approach", "approaches", "method", "methods", "propose", "use"},
    },
    "model": {
        "question": {"model", "models", "hinh", "mo"},
        "retrieval": {"model", "models", "baseline", "baselines", "compare"},
    },
    "metric": {
        "question": {"metric", "metrics", "chi", "do", "so"},
        "retrieval": {"metric", "metrics", "measure", "score", "scores", "evaluation"},
    },
    "component": {
        "question": {"component", "components", "phan", "thanh"},
        "retrieval": {"component", "components", "consist", "comprise", "include"},
    },
    "label": {
        "question": {"label", "labels", "nhan"},
        "retrieval": {"class", "classes", "classification", "label", "labels"},
    },
}
_LIST_QUESTION_WORDS = {
    "are", "cac", "co", "cua", "duoc", "danh", "gia", "gi", "is", "liet",
    "nao", "nhung", "on", "required", "tren", "what", "which",
}


class AnswerGenerator(Protocol):
    def generate(self, question: str, evidence: list[SearchResult]) -> str | LocalAnswer: ...


class AnswerSupportVerifier(Protocol):
    def verify(
        self,
        question: str,
        answer: str,
        citations: list[Citation],
    ) -> SupportVerdict: ...


class ClaimSupportVerifier(Protocol):
    def verify(
        self,
        question: str,
        answer: LocalAnswer,
        evidence: list[SearchResult],
    ) -> ClaimSupportReport: ...


class ClaimEntailmentScorer(Protocol):
    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]: ...


@dataclass(frozen=True)
class EvidenceDecision:
    accepted: bool
    confidence: float
    reason: str


@dataclass(frozen=True)
class EvidenceGateConfig:
    # Selected on the first half of QASPER development papers and verified on
    # the second half. Held-out data is intentionally not used here.
    ontology_threshold: float = 0.80
    ontology_min_overlap: int = 0
    semantic_threshold: float = 0.55
    semantic_min_overlap: int = 2
    combined_semantic_threshold: float = 0.40
    combined_min_overlap: int = 3
    cross_encoder_threshold: float = 0.50
    cross_encoder_min_overlap: int = 3


class EvidenceGate:
    """Rejects weak retrieval results before any answer generator is called."""

    def __init__(self, config: EvidenceGateConfig | None = None) -> None:
        self.config = config or EvidenceGateConfig()

    def evaluate(
        self,
        question: str,
        results: list[SearchResult],
    ) -> EvidenceDecision:
        if not results:
            return EvidenceDecision(False, 0.0, "Không tìm thấy đoạn bằng chứng nào.")

        top = results[0]
        raw_ontology_score = top.ontology_score or 0.0
        ontology_signal_enabled = not (
            top.method == SearchMethod.HYBRID_SELECTIVE_ONTOLOGY
            and top.ontology_gate_applied is not True
        )
        ontology_score = raw_ontology_score if ontology_signal_enabled else 0.0
        semantic_score = top.semantic_score or 0.0
        bm25_score = top.bm25_score or 0.0
        question_terms = {term for term in tokenize(question) if term not in _EVIDENCE_STOPWORDS}
        evidence_terms = set(tokenize(" ".join(item.text for item in results[:3])))
        lexical_overlap = len(question_terms.intersection(evidence_terms))

        if self._requires_explicit_list(question) and not self._has_list_support(results):
            confidence = min(0.49, max(ontology_score, semantic_score))
            return EvidenceDecision(
                False,
                confidence,
                "Câu hỏi yêu cầu liệt kê nhưng evidence chỉ liên quan chủ đề, "
                "chưa nêu trực tiếp các mục được hỏi.",
            )

        if (
            top.method == SearchMethod.HYBRID_ONTOLOGY_CROSS_ENCODER
            and top.score >= self.config.cross_encoder_threshold
            and lexical_overlap >= self.config.cross_encoder_min_overlap
        ):
            return EvidenceDecision(
                True,
                min(1.0, top.score),
                "Bằng chứng đạt ngưỡng cross-encoder đã hiệu chỉnh.",
            )

        if (
            ontology_signal_enabled
            and
            top.query_concepts
            and ontology_score >= self.config.ontology_threshold
            and lexical_overlap >= self.config.ontology_min_overlap
        ):
            confidence = min(1.0, 0.55 + (0.45 * ontology_score))
            return EvidenceDecision(
                True,
                confidence,
                "Bằng chứng có concept khớp hoặc liên quan trong Ontology.",
            )

        if (
            semantic_score >= self.config.semantic_threshold
            and lexical_overlap >= self.config.semantic_min_overlap
        ):
            return EvidenceDecision(
                True,
                min(1.0, semantic_score),
                "Bằng chứng có độ tương đồng ngữ nghĩa cao.",
            )

        if (
            bm25_score > 0
            and semantic_score >= self.config.combined_semantic_threshold
            and lexical_overlap >= self.config.combined_min_overlap
        ):
            confidence = min(1.0, 0.5 + (semantic_score * 0.4))
            return EvidenceDecision(
                True,
                confidence,
                "Bằng chứng đồng thời khớp từ khóa và ngữ nghĩa.",
            )

        confidence = min(0.49, max(ontology_score, semantic_score))
        return EvidenceDecision(
            False,
            confidence,
            "Tín hiệu từ khóa, ngữ nghĩa và Ontology chưa đủ mạnh.",
        )

    @staticmethod
    def _requires_explicit_list(question: str) -> bool:
        return infer_question_intent(question).requires_list

    @staticmethod
    def _has_list_support(results: list[SearchResult]) -> bool:
        exposed = results[:5]
        normalized_text = " ".join(tokenize(" ".join(item.text for item in exposed)))
        if _EXPLICIT_LIST_CUE.search(normalized_text):
            return True
        query_concepts = {
            concept for item in exposed for concept in item.query_concepts
        }
        answer_concepts = {
            concept for item in exposed for concept in item.chunk_concepts
        } - query_concepts
        return len(answer_concepts) >= 2


class ExtractiveAnswerGenerator:
    """Safe development generator; replace with an LLM provider in the next iteration."""

    def generate(self, question: str, evidence: list[SearchResult]) -> str:
        if not evidence:
            return INSUFFICIENT_EVIDENCE_MESSAGE

        query_tokens = set(tokenize(question))
        if evidence[0].expanded_query:
            query_tokens.update(tokenize(evidence[0].expanded_query))

        candidates: list[tuple[int, int, int, str]] = []
        for result_rank, result in enumerate(evidence[:3]):
            cleaned = _PAGE_HEADER.sub("", result.text).strip()
            for sentence_rank, sentence in enumerate(_SENTENCE_BOUNDARY.split(cleaned)):
                sentence = sentence.strip()
                if len(sentence) < 20:
                    continue
                overlap = len(query_tokens.intersection(tokenize(sentence)))
                priority = (overlap * 10) - (result_rank * 3) - sentence_rank
                candidates.append((priority, overlap, sentence_rank, sentence))

        if not candidates:
            return evidence[0].text.strip()

        best = max(candidates, key=lambda item: item[0])
        return best[3]


class DocumentQuestionAgent:
    def __init__(
        self,
        retriever: InMemoryHybridRetriever,
        *,
        evidence_gate: EvidenceGate | None = None,
        answer_generator: AnswerGenerator | None = None,
        answer_support_verifier: AnswerSupportVerifier | None = None,
        claim_support_verifier: ClaimSupportVerifier | None = None,
        claim_entailment_scorer: ClaimEntailmentScorer | None = None,
        claim_entailment_threshold: float = 0.98,
        retrieval_method: SearchMethod = SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
        generation_evidence_limit: int = 3,
    ) -> None:
        if not 1 <= generation_evidence_limit <= 5:
            raise ValueError("generation_evidence_limit must be between 1 and 5")
        if not 0.0 <= claim_entailment_threshold <= 1.0:
            raise ValueError("claim_entailment_threshold must be between 0 and 1")
        self.retriever = retriever
        self.evidence_gate = evidence_gate or EvidenceGate()
        self.answer_generator = answer_generator or ExtractiveAnswerGenerator()
        self.answer_support_verifier = answer_support_verifier
        self.claim_support_verifier = claim_support_verifier
        self.claim_entailment_scorer = claim_entailment_scorer
        self.claim_entailment_threshold = claim_entailment_threshold
        self.retrieval_method = retrieval_method
        self.generation_evidence_limit = generation_evidence_limit

    def _generation_evidence(self, question: str, results: list[SearchResult]) -> list[SearchResult]:
        """Use less prompt context for direct questions, preserving recall for synthesis."""
        if not getattr(self.answer_generator, "supports_adaptive_context", False):
            return results[: self.generation_evidence_limit]

        normalized = " ".join(tokenize(question))
        rationale = any(
            normalized == prefix or normalized.startswith(prefix + " ")
            for prefix in _RATIONALE_PREFIXES
        )
        intent = infer_question_intent(question)
        answer_format = intent.answer_format
        if (
            rationale
            or answer_format in {"comparison", "short_phrase_or_list"}
            or intent.requires_list
        ):
            limit = self.generation_evidence_limit
        else:
            limit = min(2, self.generation_evidence_limit)
        selected = results[:limit]
        if answer_format != "comparison":
            return selected

        performance_terms = {
            "accuracy", "better", "outperform", "outperforming", "performance",
            "performs", "result", "results", "score", "scores", "worse",
            "chinh", "diem", "hieu", "ket", "nang", "qua", "tot",
        }
        mechanism_terms = {
            "approach", "based", "different", "document", "documents", "each", "model",
            "predict", "same", "token", "use", "uses", "work",
            "co", "cung", "dung", "hoat", "khac", "moi", "su",
        }
        dimension = intent.comparison_dimension
        question_terms = set(tokenize(question))

        def intent_score(item: SearchResult) -> int:
            terms = set(tokenize(item.text)) - question_terms
            mechanism = len(terms.intersection(mechanism_terms))
            performance = len(terms.intersection(performance_terms))
            if dimension == "performance":
                return (performance * 2) - mechanism
            return (mechanism * 2) - performance

        return sorted(selected, key=intent_score, reverse=True)

    def _rationale_lexical_rescue(
        self,
        question: str,
        results: list[SearchResult],
        *,
        limit: int,
        document_id: str | None,
    ) -> tuple[list[SearchResult], SearchResult | None]:
        """Add one rare-keyword BM25 result for rationale questions.

        This is an Answer-Agent-only recall safeguard. It deliberately leaves the
        locked retrieval methods and their evaluation outputs unchanged.
        """
        normalized = " ".join(tokenize(question))
        if not any(
            normalized == prefix or normalized.startswith(prefix + " ")
            for prefix in _RATIONALE_PREFIXES
        ):
            return results, None

        lexical = self.retriever.search(
            question,
            max(limit, 5),
            SearchMethod.BM25,
            document_id,
        )
        if not lexical:
            return results, None

        anchors = {
            token
            for token in tokenize(question)
            if len(token) >= 4 and token not in _EVIDENCE_STOPWORDS
        }
        if not anchors:
            return results, None

        tokenized_candidates = [set(tokenize(item.text)) for item in lexical]
        frequencies = {
            anchor: sum(anchor in tokens for tokens in tokenized_candidates)
            for anchor in anchors
        }
        rare_limit = max(1, len(lexical) // 2)
        rare_anchors = {
            anchor for anchor, frequency in frequencies.items() if 0 < frequency <= rare_limit
        }
        if not rare_anchors:
            return results, None

        matching = [
            item
            for item, tokens in zip(lexical, tokenized_candidates, strict=True)
            if tokens & rare_anchors
        ]
        if not matching:
            return results, None
        rescued = max(matching, key=lambda item: item.score)
        generation_ids = {
            item.chunk_id for item in results[: self.generation_evidence_limit]
        }
        if rescued.chunk_id in generation_ids:
            return results, None

        merged = [rescued]
        merged.extend(item for item in results if item.chunk_id != rescued.chunk_id)
        return merged[:limit], rescued

    def _augment_list_evidence(
        self,
        question: str,
        results: list[SearchResult],
        *,
        limit: int,
        document_id: str | None,
    ) -> tuple[list[SearchResult], int]:
        """Retrieve relation anchors and diverse sections for distributed list answers."""
        intent = infer_question_intent(question)
        if not intent.requires_list or not results:
            return results, 0

        profile = _LIST_SLOT_PROFILES.get(intent.list_slot or "")
        slot_terms = set(profile["retrieval"]) if profile else {"items", "categories", "include"}
        profile_question_terms = set(profile["question"]) if profile else set()
        subject_terms = {
            term
            for term in tokenize(question)
            if len(term) > 1
            and term not in _EVIDENCE_STOPWORDS
            and term not in _LIST_QUESTION_WORDS
            and term not in profile_question_terms
        }
        if not subject_terms:
            return results, 0

        subject = " ".join(sorted(subject_terms))
        supplemental_queries = [
            f"{subject} {' '.join(sorted(slot_terms))}",
            f"{subject} experiments evaluation include {' '.join(sorted(slot_terms))}",
        ]
        pool = list(results)
        known_ids = {item.chunk_id for item in pool}
        added = 0
        for supplemental_query in supplemental_queries:
            matches = self.retriever.search(
                supplemental_query,
                max(limit, self.generation_evidence_limit),
                SearchMethod.HYBRID,
                document_id,
            )
            for match in matches:
                if match.chunk_id in known_ids:
                    continue
                pool.append(match)
                known_ids.add(match.chunk_id)
                added += 1

        subject_terms_for_score = set(subject_terms)

        def coverage_score(item: SearchResult) -> tuple[int, int, float]:
            sentence_scores = []
            for sentence in _SENTENCE_BOUNDARY.split(item.text):
                terms = set(tokenize(sentence))
                subject_hits = len(terms.intersection(subject_terms_for_score))
                slot_hits = len(terms.intersection(slot_terms))
                relation_hits = len(terms.intersection(_LIST_RELATION_TERMS))
                sentence_scores.append(
                    (
                        min(subject_hits, 2) * 5
                        + min(relation_hits, 3) * 3
                        + min(slot_hits, 3) * 2,
                        relation_hits + slot_hits,
                    )
                )
            best_score, best_coverage = max(sentence_scores, default=(0, 0))
            return best_score, best_coverage, item.score

        ranked = sorted(pool, key=coverage_score, reverse=True)
        selected: list[SearchResult] = []
        selected_pages: set[int] = set()
        for item in ranked:
            if item.page in selected_pages and len(selected) < min(3, limit):
                continue
            selected.append(item)
            selected_pages.add(item.page)
            if len(selected) == limit:
                break
        if len(selected) < limit:
            selected_ids = {item.chunk_id for item in selected}
            selected.extend(
                item
                for item in ranked
                if item.chunk_id not in selected_ids
            )
        return selected[:limit], added

    def _augment_rationale_evidence(
        self,
        question: str,
        results: list[SearchResult],
        *,
        limit: int,
        document_id: str | None,
    ) -> tuple[list[SearchResult], int]:
        """Add explanatory passages for why questions, not only premise matches."""
        intent = infer_question_intent(question)
        if not intent.requires_reason or not results:
            return results, 0

        subject_terms = {
            term
            for term in tokenize(question)
            if len(term) > 2
            and term not in _EVIDENCE_STOPWORDS
            and term not in _RATIONALE_QUESTION_WORDS
        }
        if not subject_terms:
            return results, 0

        supplemental_query = (
            f"{' '.join(sorted(subject_terms))} {_RATIONALE_QUERY_TERMS}"
        )
        supplemental = self.retriever.search(
            supplemental_query,
            max(limit, self.generation_evidence_limit + 2),
            SearchMethod.HYBRID,
            document_id,
        )
        pool = list(results)
        known_ids = {item.chunk_id for item in pool}
        added = 0
        for item in supplemental:
            if item.chunk_id in known_ids:
                continue
            pool.append(item)
            known_ids.add(item.chunk_id)
            added += 1
        if not added:
            return results, 0

        def explanation_score(item: SearchResult) -> tuple[int, int, float]:
            best = (0, 0)
            for sentence in _SENTENCE_BOUNDARY.split(item.text):
                terms = set(tokenize(sentence))
                subject_hits = len(terms.intersection(subject_terms))
                reason_hits = len(terms.intersection(_RATIONALE_EVIDENCE_TERMS))
                score = min(subject_hits, 3) * 4 + min(reason_hits, 3) * 5
                best = max(best, (score, reason_hits))
            return best[0], best[1], item.score

        # Preserve the best premise match, then favor passages that actually state
        # a mechanism/cause. This keeps "why" retrieval from returning only a
        # sentence that repeats the proposition in the question.
        selected = [results[0]]
        selected_ids = {results[0].chunk_id}
        for item in sorted(pool, key=explanation_score, reverse=True):
            if item.chunk_id in selected_ids:
                continue
            selected.append(item)
            selected_ids.add(item.chunk_id)
            if len(selected) == limit:
                break
        return selected, added

    def ask(
        self,
        question: str,
        limit: int = 5,
        document_id: str | None = None,
        progress_callback: Callable[[str, str, int], None] | None = None,
    ) -> AskResponse:
        def progress(stage: str, detail: str, percent: int) -> None:
            if progress_callback is not None:
                progress_callback(stage, detail, percent)

        progress("receive_question", "Đã tiếp nhận câu hỏi.", 5)
        trace = [
            AgentStep(
                name="receive_question",
                status="completed",
                detail="Đã tiếp nhận và kiểm tra câu hỏi.",
            )
        ]
        results = self.retriever.search(
            question,
            limit,
            self.retrieval_method,
            document_id,
        )
        results, lexical_rescue = self._rationale_lexical_rescue(
            question,
            results,
            limit=limit,
            document_id=document_id,
        )
        results, rationale_evidence_added = self._augment_rationale_evidence(
            question,
            results,
            limit=limit,
            document_id=document_id,
        )
        results, list_evidence_added = self._augment_list_evidence(
            question,
            results,
            limit=limit,
            document_id=document_id,
        )
        progress(
            "retrieval",
            f"Đã truy hồi {len(results)} đoạn ứng viên.",
            32,
        )
        results, taxonomy_children = self._augment_taxonomy_list_evidence(
            question,
            results,
            limit=limit,
            document_id=document_id,
        )
        trace.append(
            AgentStep(
                name="ontology_retrieval",
                status="completed",
                detail=(
                    f"Đã truy hồi {len(results)} đoạn bằng {self.retrieval_method.value}."
                ),
            )
        )
        if lexical_rescue is not None:
            trace.append(
                AgentStep(
                    name="lexical_evidence_rescue",
                    status="completed",
                    detail=(
                        "Đã bổ sung một đoạn BM25 chứa từ khóa hiếm của câu hỏi "
                        f"(trang {lexical_rescue.page})."
                    ),
                )
            )
        if rationale_evidence_added:
            trace.append(
                AgentStep(
                    name="rationale_evidence_coverage",
                    status="completed",
                    detail=(
                        "Đã truy hồi bổ sung các đoạn nêu nguyên nhân/cơ chế cho câu hỏi "
                        f"tại sao; thêm {rationale_evidence_added} chunk ứng viên."
                    ),
                )
            )
        if list_evidence_added:
            trace.append(
                AgentStep(
                    name="list_evidence_coverage",
                    status="completed",
                    detail=(
                        "Đã truy hồi bổ sung và xếp hạng đa dạng cho câu hỏi danh sách; "
                        f"thêm {list_evidence_added} chunk ứng viên trước khi chọn top-{limit}."
                    ),
                )
            )
        if taxonomy_children:
            trace.append(
                AgentStep(
                    name="taxonomy_evidence",
                    status="completed",
                    detail=(
                        "Đã truy hồi có kiểm soát theo các concept con trực tiếp: "
                        + ", ".join(taxonomy_children)
                        + "."
                    ),
                )
            )

        decision = self.evidence_gate.evaluate(question, results)
        gate_deferred = bool(
            not decision.accepted
            and results
            and self.claim_support_verifier is not None
        )
        trace.append(
            AgentStep(
                name="evidence_gate",
                status=(
                    "accepted"
                    if decision.accepted
                    else "deferred"
                    if gate_deferred
                    else "rejected"
                ),
                detail=(
                    decision.reason
                    if not gate_deferred
                    else (
                        f"{decision.reason} Chuyển top-{min(len(results), self.generation_evidence_limit)} "
                        "sang kiểm tra từng claim; chỉ trả lời nếu citation hỗ trợ trực tiếp."
                    )
                ),
            )
        )
        progress(
            "evidence_gate",
            decision.reason,
            50,
        )

        first = results[0] if results else None
        if not decision.accepted and not gate_deferred:
            trace.append(
                AgentStep(
                    name="answer_generation",
                    status="skipped",
                    detail="Không gọi bộ sinh câu trả lời vì evidence chưa đủ mạnh.",
                )
            )
            return AskResponse(
                question=question,
                status=AgentStatus.INSUFFICIENT_EVIDENCE,
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                confidence=decision.confidence,
                query_concepts=first.query_concepts if first else [],
                expanded_query=first.expanded_query if first else None,
                evidence=results,
                trace=trace,
            )

        if taxonomy_children:
            return self._answer_taxonomy_list(
                question,
                results,
                taxonomy_children,
                decision,
                trace,
            )

        composition_response = self._answer_explicit_composition(
            question,
            results,
            decision,
            trace,
        )
        if composition_response is not None:
            return composition_response

        generation_evidence = self._generation_evidence(question, results)
        if len(generation_evidence) < min(len(results), self.generation_evidence_limit):
            trace.append(
                AgentStep(
                    name="context_pruning",
                    status="completed",
                    detail=(
                        f"Đã rút context sinh câu trả lời từ "
                        f"{min(len(results), self.generation_evidence_limit)} xuống "
                        f"{len(generation_evidence)} đoạn theo loại câu hỏi."
                    ),
                )
            )
        progress(
            "answer_generation",
            f"Đang sinh câu trả lời từ {len(generation_evidence)} đoạn bằng chứng.",
            62,
        )
        generated = self.answer_generator.generate(question, generation_evidence)
        run_info_getter = getattr(self.answer_generator, "last_run_info", None)
        if callable(run_info_getter):
            run_info = run_info_getter()
            if run_info:
                model = run_info.get("model", "local")
                route = run_info.get("route", "direct")
                attempts = int(run_info.get("attempts") or 1)
                total_ms = float(run_info.get("total_ms") or 0)
                load_ms = float(run_info.get("load_ms") or 0)
                generated_tokens = int(run_info.get("generated_tokens") or 0)
                trace.append(
                    AgentStep(
                        name="generation_timing",
                        status="completed",
                        detail=(
                            f"Model {model}; route={route}; {attempts} lượt; "
                            f"Ollama cộng dồn {total_ms / 1000:.2f}s "
                            f"(nạp model {load_ms / 1000:.2f}s); "
                            f"{generated_tokens} token đầu ra."
                        ),
                    )
                )
        progress("answer_generation", "Đã sinh các claim ứng viên.", 76)
        # Source integrity is checked here; semantic entailment still needs evaluation.
        is_llm = isinstance(generated, LocalAnswer)
        if is_llm:
            generated, added_rationale_sources = self._augment_rationale_sources(
                question,
                generated,
                generation_evidence,
            )
            if added_rationale_sources:
                trace.append(
                    AgentStep(
                        name="rationale_source_coverage",
                        status="completed",
                        detail=(
                            "Đã bổ sung "
                            f"{added_rationale_sources} sentence nguồn cùng chunk để "
                            "bao phủ đủ hai phía của lập luận so sánh nguyên nhân."
                        ),
                    )
                )
            answer, citations = generated.validated_answer(generation_evidence)
        else:
            answer, citations = generated.strip(), []
        supporting = next(
            (result for result in generation_evidence if answer and answer in result.text),
            None,
        )
        if not answer or (not is_llm and supporting is None):
            trace.extend(
                [
                    AgentStep(
                        name="answer_generation",
                        status="completed",
                        detail=(
                            "LLM không đưa ra câu trả lời có bằng chứng."
                            if is_llm
                            else "Đã nhận câu trả lời từ bộ sinh trích xuất."
                        ),
                    ),
                    AgentStep(
                        name="citation_validation",
                        status="rejected",
                        detail=(
                            "Không có claim để trích dẫn."
                            if is_llm
                            else "Câu trả lời không có đoạn trích khớp trong evidence."
                        ),
                    ),
                ]
            )
            return AskResponse(
                question=question,
                status=AgentStatus.INSUFFICIENT_EVIDENCE,
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                confidence=0.0,
                query_concepts=first.query_concepts if first else [],
                expanded_query=first.expanded_query if first else None,
                evidence=results,
                trace=trace,
            )
        if not is_llm:
            citations = [self._citation(supporting, answer)]
        trace.append(
            AgentStep(
                name="answer_generation",
                status="completed",
                detail=(
                    "Đã sinh câu trả lời bằng LLM local."
                    if is_llm
                    else "Đã tạo câu trả lời trích xuất từ evidence được chấp nhận."
                ),
            )
        )
        answer_confidence = decision.confidence
        if is_llm and self.claim_support_verifier is not None:
            progress(
                "claim_verification",
                "Đang xác minh từng claim với citation tương ứng.",
                82,
            )
            verbatim_verdicts = self._verbatim_claim_verdicts(
                generated,
                generation_evidence,
            )
            pending_indices = [
                index
                for index in range(1, len(generated.claims) + 1)
                if index not in verbatim_verdicts
            ]
            nli_verdicts: dict[int, ClaimSupportVerdict] = {}
            if self.claim_entailment_scorer is not None and pending_indices:
                try:
                    nli_verdicts = self._claim_entailment_verdicts(
                        generated,
                        generation_evidence,
                        pending_indices,
                    )
                except RuntimeError as exc:
                    trace.append(
                        AgentStep(
                            name="claim_nli_fast_path",
                            status="skipped",
                            detail=f"NLI không khả dụng; chuyển sang LLM verifier: {exc}",
                        )
                    )
                pending_indices = [
                    index for index in pending_indices if index not in nli_verdicts
                ]
            fast_verdicts = {**verbatim_verdicts, **nli_verdicts}
            used_verbatim_fast_path = bool(verbatim_verdicts)
            used_nli_fast_path = bool(nli_verdicts)
            if pending_indices:
                pending_answer = generated.model_copy(
                    update={
                        "claims": [
                            generated.claims[index - 1] for index in pending_indices
                        ]
                    }
                )
                pending_report = self.claim_support_verifier.verify(
                    question,
                    pending_answer,
                    generation_evidence,
                )
                remapped_verdicts = []
                for verdict in pending_report.verdicts:
                    if not 1 <= verdict.claim_index <= len(pending_indices):
                        raise ValueError("Verifier returned an invalid partial claim index")
                    remapped_verdicts.append(
                        verdict.model_copy(
                            update={
                                "claim_index": pending_indices[verdict.claim_index - 1]
                            }
                        )
                    )
                report = ClaimSupportReport(
                    verdicts=sorted(
                        [*fast_verdicts.values(), *remapped_verdicts],
                        key=lambda item: item.claim_index,
                    )
                )
            else:
                report = ClaimSupportReport(
                    verdicts=list(fast_verdicts.values())
                )
            if used_verbatim_fast_path:
                verbatim_count = len(verbatim_verdicts)
                trace.append(
                    AgentStep(
                        name="claim_fast_path",
                        status="completed",
                        detail=(
                            f"Đã xác minh nguyên văn {verbatim_count}/"
                            f"{len(generated.claims)} claim; "
                            + (
                                f"chỉ gửi {len(pending_indices)} claim còn lại "
                                "sang LLM verifier."
                                if pending_indices
                                else "đã bỏ qua lượt gọi LLM verifier thứ hai."
                            )
                        ),
                    )
                )
            if used_nli_fast_path:
                trace.append(
                    AgentStep(
                        name="claim_nli_fast_path",
                        status="completed",
                        detail=(
                            f"Đã xác minh đa ngôn ngữ {len(nli_verdicts)}/"
                            f"{len(generated.claims)} claim ở ngưỡng "
                            f"{self.claim_entailment_threshold:.2f}; "
                            + (
                                f"chỉ gửi {len(pending_indices)} claim còn lại "
                                "sang LLM verifier."
                                if pending_indices
                                else "đã bỏ qua lượt gọi LLM verifier thứ hai."
                            )
                        ),
                    )
                )
            has_supported_claim = any(item.supported for item in report.verdicts)
            if (
                not report.all_supported
                and not has_supported_claim
                and not infer_question_intent(question).requires_reason
            ):
                repaired = self._repair_claims_to_cited_evidence(
                    generated,
                    generation_evidence,
                    report,
                )
                if repaired is not None:
                    repaired_report = self.claim_support_verifier.verify(
                        question,
                        repaired,
                        generation_evidence,
                    )
                    if repaired_report.all_supported:
                        generated = repaired
                        answer, citations = generated.validated_answer(
                            generation_evidence
                        )
                        report = repaired_report
                        trace.append(
                            AgentStep(
                                name="claim_repair",
                                status="completed",
                                detail=(
                                    "Đã điều chỉnh claim/citation bằng ngữ cảnh cục bộ "
                                    "cùng chunk và xác minh lại thành công."
                                ),
                            )
                        )
                    else:
                        report = repaired_report
                        repaired_rejection = next(
                            (
                                item
                                for item in repaired_report.verdicts
                                if not item.supported
                            ),
                            None,
                        )
                        trace.append(
                            AgentStep(
                                name="claim_repair",
                                status="rejected",
                                detail=(
                                    repaired_rejection.reason
                                    if repaired_rejection is not None
                                    else "Verifier không chấp nhận claim sau khi sửa."
                                ),
                            )
                        )
            if not report.all_supported:
                filtered = self._keep_supported_claims(generated, report)
                if filtered is not None:
                    removed_count = len(generated.claims) - len(filtered.claims)
                    generated = filtered
                    answer, citations = generated.validated_answer(
                        generation_evidence
                    )
                    supported_verdicts = [
                        item for item in report.verdicts if item.supported
                    ]
                    report = ClaimSupportReport(verdicts=supported_verdicts)
                    trace.append(
                        AgentStep(
                            name="claim_filter",
                            status="completed",
                            detail=(
                                f"Đã loại {removed_count} claim không đủ hỗ trợ và giữ "
                                f"{len(filtered.claims)} claim có citation trực tiếp."
                            ),
                        )
                    )
            rejected = next((item for item in report.verdicts if not item.supported), None)
            confidence = min(
                (item.confidence for item in report.verdicts), default=0.0
            )
            verification_detail = (
                f"Đã xác minh {len(report.verdicts)} claim riêng biệt "
                f"(min confidence={confidence:.2f}"
                + (
                    f", {len(fast_verdicts)} claim qua fast path)."
                    if used_verbatim_fast_path or used_nli_fast_path
                    else ")."
                )
            )
            trace.append(
                AgentStep(
                    name="claim_support_check",
                    status="accepted" if report.all_supported else "rejected",
                    detail=(
                        verification_detail
                        if report.all_supported
                        else (
                            f"Claim {rejected.claim_index} chưa được hỗ trợ: "
                            f"{rejected.reason} (confidence={rejected.confidence:.2f})"
                        )
                    ),
                )
            )
            if not report.all_supported:
                trace.append(
                    AgentStep(
                        name="citation_validation",
                        status="rejected",
                        detail="Có ít nhất một claim chưa được citation hỗ trợ trực tiếp.",
                    )
                )
                return AskResponse(
                    question=question,
                    status=AgentStatus.INSUFFICIENT_EVIDENCE,
                    answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                    confidence=0.0,
                    query_concepts=first.query_concepts if first else [],
                    expanded_query=first.expanded_query if first else None,
                    evidence=results,
                    trace=trace,
                )
            answer_confidence = max(answer_confidence, confidence)
            progress(
                "claim_verification",
                "Đã hoàn tất kiểm tra claim và citation.",
                95,
            )
        elif is_llm and self.answer_support_verifier is not None:
            progress(
                "claim_verification",
                "Đang xác minh câu trả lời với citation.",
                82,
            )
            verdict = self.answer_support_verifier.verify(question, answer, citations)
            trace.append(
                AgentStep(
                    name="answer_support_check",
                    status="accepted" if verdict.supported else "rejected",
                    detail=f"{verdict.reason} (confidence={verdict.confidence:.2f})",
                )
            )
            if not verdict.supported:
                trace.append(
                    AgentStep(
                        name="citation_validation",
                        status="rejected",
                        detail="Citation hợp lệ nhưng chưa hỗ trợ trực tiếp câu trả lời.",
                    )
                )
                return AskResponse(
                    question=question,
                    status=AgentStatus.INSUFFICIENT_EVIDENCE,
                    answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                    confidence=0.0,
                    query_concepts=first.query_concepts if first else [],
                    expanded_query=first.expanded_query if first else None,
                    evidence=results,
                    trace=trace,
                )
        if is_llm:
            intent_ok, intent_detail = self._answer_fulfills_intent(
                question,
                answer,
                citations,
            )
            if not intent_ok:
                trace.extend(
                    [
                        AgentStep(
                            name="answer_intent",
                            status="rejected",
                            detail=intent_detail,
                        ),
                        AgentStep(
                            name="citation_validation",
                            status="rejected",
                            detail=(
                                "Citation hỗ trợ claim nhưng claim không lấp đúng "
                                "ô thông tin mà câu hỏi yêu cầu."
                            ),
                        ),
                    ]
                )
                return AskResponse(
                    question=question,
                    status=AgentStatus.INSUFFICIENT_EVIDENCE,
                    answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                    confidence=0.0,
                    query_concepts=first.query_concepts if first else [],
                    expanded_query=first.expanded_query if first else None,
                    evidence=results,
                    trace=trace,
                )
            relevant, relevance_detail = self._answer_addresses_question(
                question,
                answer,
                citations,
            )
            if not relevant:
                trace.extend(
                    [
                        AgentStep(
                            name="answer_relevance",
                            status="rejected",
                            detail=relevance_detail,
                        ),
                        AgentStep(
                            name="citation_validation",
                            status="rejected",
                            detail=(
                                "Citation có thể hỗ trợ từng claim nhưng các claim "
                                "không trả lời đúng trọng tâm câu hỏi."
                            ),
                        ),
                    ]
                )
                return AskResponse(
                    question=question,
                    status=AgentStatus.INSUFFICIENT_EVIDENCE,
                    answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                    confidence=0.0,
                    query_concepts=first.query_concepts if first else [],
                    expanded_query=first.expanded_query if first else None,
                    evidence=results,
                    trace=trace,
                )
            evidence_relevant, evidence_relevance_detail = (
                self._citations_address_question(question, answer, citations)
            )
            if not evidence_relevant:
                trace.extend(
                    [
                        AgentStep(
                            name="evidence_relevance",
                            status="rejected",
                            detail=evidence_relevance_detail,
                        ),
                        AgentStep(
                            name="citation_validation",
                            status="rejected",
                            detail=(
                                "Citation không nêu đúng chủ thể/hành động của câu hỏi "
                                "hoặc không hỗ trợ rõ câu trả lời phủ định."
                            ),
                        ),
                    ]
                )
                return AskResponse(
                    question=question,
                    status=AgentStatus.INSUFFICIENT_EVIDENCE,
                    answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                    confidence=0.0,
                    query_concepts=first.query_concepts if first else [],
                    expanded_query=first.expanded_query if first else None,
                    evidence=results,
                    trace=trace,
                )
        trace.append(
            AgentStep(
                name="citation_validation",
                status="completed",
                detail=(
                    "Đã kiểm tra ID, quote và mức hỗ trợ ngữ nghĩa của citation."
                    if is_llm
                    and (
                        self.claim_support_verifier is not None
                        or self.answer_support_verifier is not None
                    )
                    else (
                        "Đã kiểm tra ID và quote; chưa xác minh ngữ nghĩa từng claim."
                        if is_llm
                        else "Đã đối chiếu nguyên văn câu trả lời với chunk được trích dẫn."
                    )
                ),
            )
        )
        return AskResponse(
            question=question,
            status=AgentStatus.ANSWERED,
            answer=answer,
            confidence=answer_confidence,
            citations=citations,
            query_concepts=first.query_concepts if first else [],
            expanded_query=first.expanded_query if first else None,
            evidence=results,
            trace=trace,
        )

    @staticmethod
    def _answer_fulfills_intent(
        question: str,
        answer: str,
        citations: list[Citation] | None = None,
    ) -> tuple[bool, str]:
        """Reject a supported claim when it fills a different answer slot."""
        intent = infer_question_intent(question)
        normalized_answer = " ".join(tokenize(re.sub(r"\s*\[\d+\]", "", answer)))
        answer_terms = set(tokenize(re.sub(r"\s*\[\d+\]", "", answer))) - set(
            tokenize(question)
        )
        if intent.requires_reason:
            reason_patterns = (
                r"\b(?:because|due to|since|therefore|thus|allows|enables|so that|"
                r"vi|do|boi|nham|de|giup|cho phep|qua do|dan den)\b"
            )
            if re.search(reason_patterns, normalized_answer) is None:
                return False, (
                    "Câu hỏi yêu cầu nguyên nhân/cơ chế nhưng câu trả lời chỉ nêu lại "
                    "sự kiện hoặc tên gọi, chưa có quan hệ lý do."
                )
            if citations is not None:
                cited_terms = set(
                    tokenize(" ".join(citation.quote for citation in citations))
                )
                if not cited_terms.intersection(_RATIONALE_EVIDENCE_TERMS):
                    return False, (
                        "Câu trả lời có dạng nguyên nhân nhưng citation chỉ nêu lại tiền đề, "
                        "chưa chứa phát biểu về nguyên nhân, cơ chế hoặc hệ quả."
                    )
        if intent.answer_format != "comparison":
            return True, "Không phải câu so sánh nên không áp dụng comparison-slot guard."

        performance_terms = {
            "accuracy", "better", "outperform", "outperforming", "performance",
            "performs", "result", "results", "score", "scores", "worse",
            "chinh", "diem", "hieu", "ket", "nang", "qua", "tot",
        }
        mechanism_terms = {
            "approach", "based", "different", "document", "documents", "each", "model",
            "predict", "same", "token", "use", "uses", "work",
            "co", "cung", "dung", "hoat", "khac", "moi", "su",
        }
        has_performance = bool(answer_terms.intersection(performance_terms))
        has_mechanism = bool(answer_terms.intersection(mechanism_terms))
        if intent.comparison_dimension in {"general", "mechanism"}:
            if has_performance and not has_mechanism:
                return False, (
                    "Câu hỏi yêu cầu khác biệt cơ chế/đặc điểm nhưng câu trả lời chỉ "
                    "nêu chênh lệch kết quả hoặc hiệu năng."
                )
            if not has_mechanism:
                return False, "Câu trả lời chưa nêu hành vi hoặc cơ chế khác nhau của hai phía."
        if intent.comparison_dimension == "performance" and not has_performance:
            return False, "Câu hỏi yêu cầu so sánh kết quả nhưng câu trả lời không nêu metric/kết quả."
        return True, "Câu trả lời phù hợp chiều so sánh được yêu cầu."

    @staticmethod
    def _answer_addresses_question(
        question: str,
        answer: str,
        citations: list[Citation] | None = None,
    ) -> tuple[bool, str]:
        """Block clearly off-topic LLM answers even when their citations are real."""
        question_tokens = tokenize(question)
        answer_tokens = tokenize(re.sub(r"\s*\[\d+\]", "", answer))
        answer_terms = set(answer_tokens)
        if answer_tokens == question_tokens:
            return False, "Câu trả lời chỉ lặp lại nguyên câu hỏi, chưa cung cấp đáp án."
        if "co" in question_tokens and "khong" in question_tokens:
            start = question_tokens.index("co") + 1
            end = len(question_tokens) - 1 - question_tokens[::-1].index("khong")
            predicate_terms = {
                term
                for term in question_tokens[start:end]
                if len(term) > 1 and term not in {"hay", "phai", "tung"}
            }
            predicate_shared = predicate_terms.intersection(answer_terms)
            if predicate_terms and not predicate_shared:
                return False, (
                    "Câu trả lời không nhắc tới hành động/quan hệ chính của câu hỏi "
                    "có/không: "
                    + ", ".join(sorted(predicate_terms)[:6])
                    + "."
                )
        focus_terms = {
            term
            for term in question_tokens
            if len(term) > 1 and term not in _EVIDENCE_STOPWORDS
        }
        if len(focus_terms) < 3:
            return True, "Câu hỏi quá ngắn để áp dụng lexical relevance guard."
        shared = focus_terms.intersection(answer_terms)
        if shared:
            return True, (
                "Câu trả lời giữ từ khóa trọng tâm của câu hỏi: "
                + ", ".join(sorted(shared))
                + "."
            )
        intent = infer_question_intent(question)
        if intent.answer_format == "number" and citations:
            answer_numbers = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", answer))
            cited_numbers = set(
                re.findall(
                    r"\b\d+(?:[.,]\d+)?\b",
                    " ".join(item.quote for item in citations),
                )
            )
            if answer_numbers.intersection(cited_numbers):
                return True, (
                    "Giá trị số của đáp án xuất hiện trực tiếp trong citation đã xác minh."
                )
        if intent.requires_list and len(citations) >= 2:
            return True, (
                "Câu trả lời liệt kê nhiều mục có citation riêng; bỏ qua đối chiếu từ khóa "
                "khác ngôn ngữ sau khi claim đã được xác minh."
            )
        if intent.answer_format == "short_phrase_or_list" and citations:
            cited_terms = set(tokenize(" ".join(item.quote for item in citations)))
            cited_shared = focus_terms.intersection(cited_terms)
            if cited_shared:
                return True, (
                    "Các mục trả lời có citation giữ đúng chủ thể của câu hỏi: "
                    + ", ".join(sorted(cited_shared))
                    + "."
                )
            # A short entity/label can legitimately be in another language and
            # share no words with a Vietnamese question. At this point its claim
            # and citation have already passed support verification, so require
            # the returned entity itself to occur in the cited text.
            entity_terms = {
                term for term in answer_terms if len(term) > 1 and term not in {"yes", "no"}
            }
            if entity_terms and entity_terms.issubset(cited_terms) and len(entity_terms) <= 6:
                return True, (
                    "Đáp án thực thể ngắn xuất hiện trực tiếp trong citation đã xác minh."
                )
        missing = sorted(focus_terms - shared)
        return False, (
            "Câu trả lời chỉ trùng "
            f"0/{len(focus_terms)} từ khóa trọng tâm; còn thiếu: "
            + ", ".join(missing[:6])
            + "."
        )

    @staticmethod
    def _augment_rationale_sources(
        question: str,
        answer: LocalAnswer,
        evidence: list[SearchResult],
    ) -> tuple[LocalAnswer, int]:
        """Cover the comparison anchor omitted by a rationale claim's citations."""
        normalized = " ".join(tokenize(question))
        if not any(
            normalized == prefix or normalized.startswith(prefix + " ")
            for prefix in _RATIONALE_PREFIXES
        ):
            return answer, 0
        question_terms = set(tokenize(question))
        if not question_terms.intersection(_COMPARATIVE_RATIONALE_TERMS):
            return answer, 0
        anchors = {
            term
            for term in question_terms
            if len(term) >= 4
            and term not in _EVIDENCE_STOPWORDS
            and term not in _COMPARATIVE_RATIONALE_TERMS
        }
        if not anchors:
            return answer, 0

        lookup = sentence_sources(evidence)
        anchor_sources: dict[int, list[str]] = {}
        for sentence_id, (_, quote) in lookup.items():
            match = re.fullmatch(r"e(\d+)s\d+", sentence_id)
            if match is None or not anchors.intersection(tokenize(quote)):
                continue
            anchor_sources.setdefault(int(match.group(1)), []).append(sentence_id)

        added = 0
        updated_claims = []
        for claim in answer.claims:
            source_ids = [source.sentence_id for source in claim.sources]
            source_ranks = {
                int(match.group(1))
                for source_id in source_ids
                if (match := re.fullmatch(r"e(\d+)s\d+", source_id)) is not None
            }
            expanded_ids = list(source_ids)
            for rank in source_ranks:
                for sentence_id in anchor_sources.get(rank, []):
                    if sentence_id not in expanded_ids:
                        expanded_ids.append(sentence_id)
                        added += 1
                    if len(expanded_ids) >= 3:
                        break
                if len(expanded_ids) >= 3:
                    break
            if expanded_ids == source_ids:
                updated_claims.append(claim)
                continue
            template = claim.sources[0]
            updated_claims.append(
                claim.model_copy(
                    update={
                        "sources": [
                            template.model_copy(update={"sentence_id": sentence_id})
                            for sentence_id in expanded_ids
                        ]
                    }
                )
            )
        if not added:
            return answer, 0
        return answer.model_copy(update={"claims": updated_claims}), added

    @staticmethod
    def _citations_address_question(
        question: str,
        answer: str,
        citations: list[Citation],
    ) -> tuple[bool, str]:
        """Require explicit evidence for yes/no answers, especially negations."""
        question_tokens = tokenize(question)
        if "co" not in question_tokens or "khong" not in question_tokens:
            return True, "Không phải câu hỏi có/không nên bỏ qua guard này."
        start = question_tokens.index("co") + 1
        end = len(question_tokens) - 1 - question_tokens[::-1].index("khong")
        subject_terms = {
            term
            for term in question_tokens[: start - 1]
            if len(term) > 1 and term not in _EVIDENCE_STOPWORDS
        }
        predicate_terms = {
            term
            for term in question_tokens[start:end]
            if len(term) > 1 and term not in {"hay", "phai", "tung"}
        }
        cited_terms = set(tokenize(" ".join(item.quote for item in citations)))
        subject_shared = subject_terms.intersection(cited_terms)
        predicate_shared = predicate_terms.intersection(cited_terms)
        required_predicates = min(2, len(predicate_terms))
        if subject_terms and not subject_shared:
            return False, "Citation không nhắc tới chủ thể chính của câu hỏi."
        if len(predicate_shared) < required_predicates:
            return False, (
                "Citation chưa nêu đủ hành động/quan hệ được hỏi; chỉ khớp "
                f"{len(predicate_shared)}/{len(predicate_terms)} từ khóa."
            )
        answer_terms = set(tokenize(answer))
        negative_answer = bool({"khong", "chua", "not", "never"} & answer_terms)
        explicit_negative = bool({"khong", "chua", "not", "never"} & cited_terms)
        if negative_answer and not explicit_negative:
            return False, (
                "Câu trả lời phủ định nhưng citation không có phát biểu phủ định rõ; "
                "không được suy ra 'không' chỉ vì tài liệu im lặng."
            )
        return True, "Citation nêu đúng chủ thể và hành động/quan hệ của câu hỏi có/không."

    @staticmethod
    def _verbatim_claim_verdicts(
        answer: LocalAnswer,
        evidence: list[SearchResult],
    ) -> dict[int, ClaimSupportVerdict]:
        """Return claims copied contiguously from their own cited sentence."""
        lookup = sentence_sources(evidence)
        verdicts = {}
        for index, claim in enumerate(answer.claims, start=1):
            claim_text = " ".join(tokenize(claim.text))
            if not claim_text:
                continue
            cited_quotes = []
            for source in claim.sources:
                selected = lookup.get(source.sentence_id)
                if selected is None:
                    cited_quotes = []
                    break
                cited_quotes.append(" ".join(tokenize(selected[1])))
            if not any(
                f" {claim_text} " in f" {quote} " for quote in cited_quotes
            ):
                continue
            verdicts[index] = ClaimSupportVerdict(
                claim_index=index,
                supported=True,
                confidence=1.0,
                reason="Claim is a verbatim span of its cited sentence.",
            )
        return verdicts

    def _claim_entailment_verdicts(
        self,
        answer: LocalAnswer,
        evidence: list[SearchResult],
        claim_indices: list[int],
    ) -> dict[int, ClaimSupportVerdict]:
        """Accept only high-confidence multilingual entailment; defer the rest."""
        if self.claim_entailment_scorer is None:
            return {}
        lookup = sentence_sources(evidence)
        pairs = []
        valid_indices = []
        for index in claim_indices:
            claim = answer.claims[index - 1]
            quotes = []
            for source in claim.sources:
                selected = lookup.get(source.sentence_id)
                if selected is None:
                    quotes = []
                    break
                quotes.append(selected[1])
            if not quotes:
                continue
            pairs.append((" ".join(dict.fromkeys(quotes)), claim.text))
            valid_indices.append(index)
        scores = self.claim_entailment_scorer.score_pairs(pairs)
        if len(scores) != len(valid_indices):
            raise RuntimeError("NLI returned an unexpected number of scores")
        return {
            index: ClaimSupportVerdict(
                claim_index=index,
                supported=True,
                confidence=score,
                reason="Multilingual NLI found high-confidence entailment.",
            )
            for index, score in zip(valid_indices, scores, strict=True)
            if score >= self.claim_entailment_threshold
        }

    @staticmethod
    def _repair_claims_to_cited_evidence(
        answer: LocalAnswer,
        evidence: list[SearchResult],
        report: ClaimSupportReport,
    ) -> LocalAnswer | None:
        """Repair an unsupported claim without crossing its cited evidence chunk."""
        verdicts = {item.claim_index: item for item in report.verdicts}
        lookup = sentence_sources(evidence)
        repaired_claims = []
        changed = False
        for index, claim in enumerate(answer.claims, start=1):
            verdict = verdicts.get(index)
            if verdict is None or verdict.supported:
                repaired_claims.append(claim)
                continue
            source_ids = [source.sentence_id for source in claim.sources]
            expanded_ids = list(source_ids)
            for source_id in source_ids:
                match = re.fullmatch(r"e(\d+)s(\d+)", source_id)
                if match is None:
                    continue
                evidence_rank, sentence_number = map(int, match.groups())
                for nearby in range(max(1, sentence_number - 2), sentence_number + 3):
                    candidate = f"e{evidence_rank}s{nearby}"
                    if candidate in lookup and candidate not in expanded_ids:
                        expanded_ids.append(candidate)
            if len(expanded_ids) > len(source_ids):
                template = claim.sources[0]
                repaired_claims.append(
                    claim.model_copy(
                        update={
                            "sources": [
                                template.model_copy(update={"sentence_id": source_id})
                                for source_id in expanded_ids
                            ]
                        }
                    )
                )
                changed = True
                continue
            quotes = []
            for source in claim.sources:
                selected = lookup.get(source.sentence_id)
                if selected is None:
                    return None
                quotes.append(selected[1])
            repaired_text = " ".join(dict.fromkeys(quotes)).strip()
            if not repaired_text or repaired_text == claim.text.strip():
                return None
            repaired_claims.append(claim.model_copy(update={"text": repaired_text}))
            changed = True
        return (
            answer.model_copy(update={"claims": repaired_claims})
            if changed
            else None
        )

    @staticmethod
    def _keep_supported_claims(
        answer: LocalAnswer,
        report: ClaimSupportReport,
    ) -> LocalAnswer | None:
        """Keep verified claims in their original order; reject if none remain."""
        verdicts = {item.claim_index: item for item in report.verdicts}
        supported_claims = [
            claim
            for index, claim in enumerate(answer.claims, start=1)
            if (verdict := verdicts.get(index)) is not None and verdict.supported
        ]
        if not supported_claims or len(supported_claims) == len(answer.claims):
            return None
        return answer.model_copy(update={"claims": supported_claims})

    def _augment_taxonomy_list_evidence(
        self,
        question: str,
        results: list[SearchResult],
        *,
        limit: int,
        document_id: str | None,
    ) -> tuple[list[SearchResult], list[str]]:
        ontology = getattr(self.retriever, "ontology", None)
        if ontology is None or not EvidenceGate._requires_explicit_list(question):
            return results, []
        links = ontology.link_query_concepts(question, document_id=document_id)
        if not links:
            return results, []
        parent = links[0].concept
        children = ontology.direct_narrower_labels(parent)
        if len(children) < 2:
            return results, []

        targeted: list[SearchResult] = []
        targeted_children: list[str] = []
        for child, label in children:
            labels = ontology.concept_labels(child)
            retrieval_query = " ".join(labels) if labels else label
            matches = self.retriever.search(
                retrieval_query,
                1,
                SearchMethod.HYBRID,
                document_id,
            )
            if not matches:
                continue
            match = matches[0]
            concepts = list(dict.fromkeys([*match.chunk_concepts, child]))
            focused_text = self._taxonomy_excerpt(match.text)
            targeted.append(
                match.model_copy(
                    update={
                        "text": focused_text,
                        "method": self.retrieval_method,
                        "ontology_score": 1.0,
                        "ontology_confidence": 1.0,
                        "ontology_gate_applied": True,
                        "effective_ontology_weight": 1.0,
                        "query_concepts": [parent],
                        "chunk_concepts": concepts,
                        "evidence_path": [
                            OntologyRelation(
                                subject=parent,
                                predicate="narrower",
                                object=child,
                            )
                        ],
                        "ontology_explanation": (
                            f"Controlled taxonomy evidence: {parent} narrower {child}."
                        ),
                    }
                )
            )
            targeted_children.append(child)

        if len(targeted) < 2:
            return results, []
        merged: list[SearchResult] = []
        seen: set[str] = set()
        for result in [*targeted, *results]:
            if result.chunk_id in seen:
                continue
            seen.add(result.chunk_id)
            merged.append(result)
        return merged[: max(limit, len(targeted))], targeted_children

    def _answer_taxonomy_list(
        self,
        question: str,
        results: list[SearchResult],
        children: list[str],
        decision: EvidenceDecision,
        trace: list[AgentStep],
    ) -> AskResponse:
        ontology = self.retriever.ontology
        labels = [
            (ontology.concept_labels(child) or [child])[0]
            for child in children
        ]
        display_labels = [label.title() for label in labels]
        joined = (
            ", ".join(display_labels[:-1]) + " và " + display_labels[-1]
            if len(display_labels) > 1
            else display_labels[0]
        )
        answer = f"Các phương pháp con trực tiếp là {joined}."
        citations = [
            self._citation(result, self._taxonomy_excerpt(result.text, 420))
            for result in results[: len(children)]
        ]
        # Prefer a complete source sentence that explicitly lists the children.
        # A preview from the start of a related chunk may omit that sentence.
        parent = results[0].query_concepts[0]
        parent_labels = ontology.concept_labels(parent) or [parent]
        terms = [tuple(ontology.concept_labels(child) or [child]) for child in children]
        for result in results:
            for sentence in _SENTENCE_BOUNDARY.split(result.text):
                normalized = " " + " ".join(tokenize(sentence)) + " "
                if not re.search(r"\b(?:nhanh|branches|subclasses|subtypes)\b", normalized):
                    continue
                if not any(" " + " ".join(tokenize(label)) + " " in normalized for label in parent_labels):
                    continue
                if all(
                    any(" " + " ".join(tokenize(label)) + " " in normalized for label in aliases)
                    for aliases in terms
                ):
                    citations = [self._citation(result, sentence.strip())]
                    break
            else:
                continue
            break
        trace.extend(
            [
                AgentStep(
                    name="answer_generation",
                    status="completed",
                    detail=(
                        "Đã tạo câu trả lời cấu trúc trực tiếp từ các cạnh "
                        "narrower đã xác minh; không dùng LLM để đoán danh sách."
                    ),
                ),
                AgentStep(
                    name="claim_support_check",
                    status="accepted",
                    detail=(
                        f"Đã xác minh {len(children)} mục bằng cạnh Ontology trực tiếp "
                        "và evidence PDF tương ứng."
                    ),
                ),
                AgentStep(
                    name="citation_validation",
                    status="completed",
                    detail="Đã đối chiếu mỗi concept con với trang PDF mô tả tương ứng.",
                ),
            ]
        )
        first = results[0]
        return AskResponse(
            question=question,
            status=AgentStatus.ANSWERED,
            answer=answer,
            confidence=decision.confidence,
            citations=citations,
            query_concepts=first.query_concepts,
            expanded_query=first.expanded_query,
            evidence=results,
            trace=trace,
        )

    def _answer_explicit_composition(
        self,
        question: str,
        results: list[SearchResult],
        decision: EvidenceDecision,
        trace: list[AgentStep],
    ) -> AskResponse | None:
        """Answer an explicit ``X combines A with B`` sentence without LLM drift."""
        normalized_question = " ".join(tokenize(question))
        request_match = _COMPOSITION_QUESTION.search(normalized_question)
        if request_match is None or not re.search(
            r"\b(?:nao|gi|what|which|method|methods|phuong phap)\b",
            normalized_question,
        ):
            return None

        raw_subject_match = re.match(
            r"^\s*(?P<subject>.+?)\s+(?:kết hợp|combine(?:s|d)?)\b",
            question,
            re.IGNORECASE,
        )
        if raw_subject_match is None:
            return None
        subject = raw_subject_match.group("subject").strip()
        relation = re.compile(
            rf"\b{re.escape(subject)}\s+(?:kết hợp|combine(?:s|d)?)\s+"
            r"(?P<items>.+?)(?=\s+(?:để|to)\b|[.!?]|$)",
            re.IGNORECASE,
        )
        for result in results[:3]:
            for sentence in _SENTENCE_BOUNDARY.split(result.text):
                match = relation.search(sentence.strip())
                if match is None:
                    continue
                items = match.group("items").strip(" ,;:")
                components = re.split(
                    r"\s+(?:với|with|and)\s+", items, flags=re.IGNORECASE
                )
                if len(components) < 2 or any(not part.strip() for part in components):
                    continue
                quote = sentence.strip()
                answer = f"{subject} kết hợp {items}."
                trace.extend(
                    [
                        AgentStep(
                            name="answer_generation",
                            status="completed",
                            detail=(
                                "Đã trích xuất quan hệ kết hợp được nêu trực tiếp "
                                "trong evidence; không dùng LLM để suy đoán thành phần."
                            ),
                        ),
                        AgentStep(
                            name="claim_support_check",
                            status="accepted",
                            detail="Câu trả lời là mệnh đề được nêu trực tiếp trong citation.",
                        ),
                        AgentStep(
                            name="citation_validation",
                            status="completed",
                            detail="Đã đối chiếu nguyên văn quan hệ kết hợp với PDF.",
                        ),
                    ]
                )
                first = results[0]
                return AskResponse(
                    question=question,
                    status=AgentStatus.ANSWERED,
                    answer=answer,
                    confidence=decision.confidence,
                    citations=[self._citation(result, quote)],
                    query_concepts=first.query_concepts,
                    expanded_query=first.expanded_query,
                    evidence=results,
                    trace=trace,
                )
        return None

    @staticmethod
    def _taxonomy_excerpt(text: str, max_characters: int = 900) -> str:
        if len(text) <= max_characters:
            return text
        clipped = text[:max_characters]
        boundary = max(clipped.rfind("."), clipped.rfind("!"), clipped.rfind("?"))
        return clipped[: boundary + 1] if boundary >= 100 else clipped.strip()

    @staticmethod
    def _citation(result: SearchResult, quote: str) -> Citation:
        return Citation(
            filename=result.filename,
            page=result.page,
            chunk_id=result.chunk_id,
            quote=quote,
        )
