import numpy as np
import pytest

from app.agent.ollama import (
    ClaimSupportReport,
    ClaimSupportVerdict,
    LocalAnswer,
    SupportVerdict,
)
from app.agent.service import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    DocumentQuestionAgent,
    EvidenceDecision,
    EvidenceGate,
    EvidenceGateConfig,
)
from app.models import AgentStatus, Chunk, Citation, SearchMethod, SearchResult
from app.ontology.service import OntologyService
from app.rag.retriever import InMemoryHybridRetriever


class AgentTestEncoder:
    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            lowered = text.lower()
            if "question answering" in lowered or "qa " in lowered:
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])
        return np.asarray(vectors, dtype=np.float32)


def make_agent() -> DocumentQuestionAgent:
    retriever = InMemoryHybridRetriever(
        semantic_encoder=AgentTestEncoder(),
        ontology_service=OntologyService(),
    )
    return DocumentQuestionAgent(retriever)


def test_agent_answers_with_valid_citation_when_evidence_is_strong() -> None:
    agent = make_agent()
    agent.retriever.add(
        [
            Chunk(
                id="paper:p1:c1",
                document_id="paper",
                filename="paper.pdf",
                page=1,
                text=(
                    "Question Answering is a branch of Natural Language Processing. "
                    "It answers questions using supporting evidence."
                ),
                concepts=["QuestionAnswering", "NaturalLanguageProcessing"],
            )
        ]
    )

    response = agent.ask("QA thuộc lĩnh vực NLP như thế nào?")

    assert response.status == AgentStatus.ANSWERED
    assert response.citations[0].filename == "paper.pdf"
    assert response.citations[0].page == 1
    assert response.citations[0].chunk_id == "paper:p1:c1"
    assert "Natural Language Processing" in response.answer
    assert response.confidence >= 0.8
    assert response.evidence[0].chunk_id == "paper:p1:c1"
    assert response.trace[-1].name == "citation_validation"


def test_agent_refuses_when_no_evidence_exists() -> None:
    response = make_agent().ask("Tài liệu nói gì về vật lý lượng tử?")

    assert response.status == AgentStatus.INSUFFICIENT_EVIDENCE
    assert response.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert response.citations == []
    assert response.evidence == []
    assert any(step.status == "rejected" for step in response.trace)


def test_agent_reports_real_progress_from_pipeline() -> None:
    events: list[tuple[str, str, int]] = []

    make_agent().ask(
        "Tài liệu nói gì về vật lý lượng tử?",
        progress_callback=lambda stage, detail, percent: events.append(
            (stage, detail, percent)
        ),
    )

    assert [stage for stage, _, _ in events] == [
        "receive_question",
        "retrieval",
        "evidence_gate",
    ]
    assert [percent for _, _, percent in events] == [5, 32, 50]


def test_agent_rejects_llm_answer_that_only_repeats_question() -> None:
    class AcademicRetriever:
        ontology = None

        def search(self, *args):
            return [
                SearchResult(
                    chunk_id="paper:p3:c1",
                    document_id="paper",
                    filename="paper.pdf",
                    page=3,
                    text="Mô hình được đánh giá trên bộ dữ liệu QASPER.",
                    method=SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
                    score=1.0,
                    semantic_score=1.0,
                )
            ]

    class EchoGenerator:
        def generate(self, question, evidence):
            return LocalAnswer.model_validate(
                {
                    "answerable": True,
                    "claims": [
                        {
                            "text": "Mô hình dùng tập dữ liệu nào",
                            "sources": [{"sentence_id": "e1s1"}],
                        }
                    ],
                }
            )

    class PermissiveVerifier:
        def verify(self, question, answer, evidence):
            return ClaimSupportReport(
                verdicts=[
                    ClaimSupportVerdict(
                        claim_index=1,
                        supported=True,
                        confidence=1.0,
                        reason="Incorrectly accepted echo.",
                    )
                ]
            )

    response = DocumentQuestionAgent(
        AcademicRetriever(),
        answer_generator=EchoGenerator(),
        claim_support_verifier=PermissiveVerifier(),
    ).ask("Mô hình dùng tập dữ liệu nào?")

    assert response.status == AgentStatus.INSUFFICIENT_EVIDENCE
    assert response.citations == []
    relevance = next(step for step in response.trace if step.name == "answer_relevance")
    assert relevance.status == "rejected"
    assert "lặp lại" in relevance.detail


def test_agent_rejects_supported_but_off_topic_llm_claim() -> None:
    class AcademicRetriever:
        ontology = None

        def search(self, *args):
            return [
                SearchResult(
                    chunk_id="paper:p2:c1",
                    document_id="paper",
                    filename="paper.pdf",
                    page=2,
                    text="Mô hình được đánh giá trên bộ dữ liệu QASPER.",
                    method=SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
                    score=1.0,
                    semantic_score=1.0,
                )
            ]

    class OffTopicGenerator:
        def generate(self, question, evidence):
            return LocalAnswer.model_validate(
                {
                    "answerable": True,
                    "claims": [
                        {
                            "text": "Mô hình được đánh giá trên bộ dữ liệu QASPER.",
                            "sources": [{"sentence_id": "e1s1"}],
                        }
                    ],
                }
            )

    class PermissiveVerifier:
        def verify(self, question, answer, evidence):
            return ClaimSupportReport(
                verdicts=[
                    ClaimSupportVerdict(
                        claim_index=1,
                        supported=True,
                        confidence=1.0,
                        reason="The citation supports the claim itself.",
                    )
                ]
            )

    response = DocumentQuestionAgent(
        AcademicRetriever(),
        answer_generator=OffTopicGenerator(),
        claim_support_verifier=PermissiveVerifier(),
    ).ask("Mô hình có sử dụng cross encoder không?")

    assert response.status == AgentStatus.INSUFFICIENT_EVIDENCE
    assert response.citations == []
    relevance = next(step for step in response.trace if step.name == "answer_relevance")
    assert relevance.status == "rejected"
    assert "hành động/quan hệ" in relevance.detail


def test_agent_rejects_negative_yes_no_answer_inferred_from_silence() -> None:
    class UnrelatedAcademicRetriever:
        ontology = None

        def search(self, *args):
            return [
                SearchResult(
                    chunk_id="paper:p4:c1",
                    document_id="paper",
                    filename="paper.pdf",
                    page=4,
                    text="Mô hình được đánh giá trên bộ dữ liệu QASPER.",
                    method=SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
                    score=1.0,
                    semantic_score=1.0,
                )
            ]

    class UnsupportedNegativeGenerator:
        def generate(self, question, evidence):
            return LocalAnswer.model_validate(
                {
                    "answerable": True,
                    "claims": [
                        {
                            "text": "Mô hình không sử dụng cross encoder.",
                            "sources": [{"sentence_id": "e1s1"}],
                        }
                    ],
                }
            )

    class PermissiveVerifier:
        def verify(self, question, answer, evidence):
            return ClaimSupportReport(
                verdicts=[
                    ClaimSupportVerdict(
                        claim_index=1,
                        supported=True,
                        confidence=0.9,
                        reason="Accepted incorrectly by a permissive verifier.",
                    )
                ]
            )

    response = DocumentQuestionAgent(
        UnrelatedAcademicRetriever(),
        answer_generator=UnsupportedNegativeGenerator(),
        claim_support_verifier=PermissiveVerifier(),
    ).ask("Mô hình có sử dụng cross encoder không?")

    assert response.status == AgentStatus.INSUFFICIENT_EVIDENCE
    assert response.citations == []
    relevance = next(
        step for step in response.trace if step.name == "evidence_relevance"
    )
    assert relevance.status == "rejected"
    assert "chủ thể" in relevance.detail or "hành động" in relevance.detail


class FixedRetriever:
    def search(self, *args):
        return [
            SearchResult(
                chunk_id=f"paper:p{page}:c1", document_id="paper",
                filename="paper.pdf", page=page, text=text,
                method=SearchMethod.HYBRID_ONTOLOGY, score=1.0,
                ontology_score=1.0, query_concepts=["QuestionAnswering"],
            )
            for page, text in enumerate([
                "This paragraph discusses a different research method.",
                "Question answering uses evidence to answer questions.",
            ], start=1)
        ]


class FixedGenerator:
    def __init__(self, answer):
        self.answer = answer

    def generate(self, question, evidence):
        return self.answer


def test_citation_points_only_to_actual_answer_source():
    answer = "Question answering uses evidence to answer questions."
    agent = DocumentQuestionAgent(
        FixedRetriever(), answer_generator=FixedGenerator(answer),
    )
    response = agent.ask("What is question answering?")
    assert response.status == AgentStatus.ANSWERED
    assert len(response.citations) == 1
    assert response.citations[0].page == 2
    assert response.citations[0].quote == answer


@pytest.mark.parametrize("answer", ["", "   ", "An unsupported invented answer."])
def test_agent_rejects_empty_or_ungrounded_generated_answer(answer):
    agent = DocumentQuestionAgent(
        FixedRetriever(), answer_generator=FixedGenerator(answer),
    )
    response = agent.ask("What is question answering?")
    assert response.status == AgentStatus.INSUFFICIENT_EVIDENCE
    assert response.citations == []
    assert response.trace[-1].status == "rejected"


def test_empty_retrieval_never_calls_generator():
    class MustNotRun:
        def generate(self, question, evidence):
            raise AssertionError("Generator must not run without evidence")

    agent = make_agent()
    agent.answer_generator = MustNotRun()
    assert agent.ask("Missing evidence?").status == AgentStatus.INSUFFICIENT_EVIDENCE


def test_rationale_question_rescues_rare_bm25_evidence_for_generation():
    target = (
        "Providing provenance remains difficult for parametric-only models. "
        "RAG gives models access to explicit non-parametric memory."
    )

    class RationaleRetriever:
        def search(self, query, limit, method, document_id=None):
            if method == SearchMethod.BM25:
                return [
                    SearchResult(
                        chunk_id="paper:p17:c1",
                        document_id="paper",
                        filename="paper.pdf",
                        page=17,
                        text="RAG implementation details and model parameters.",
                        method=method,
                        score=9.0,
                    ),
                    SearchResult(
                        chunk_id="paper:p1:c1",
                        document_id="paper",
                        filename="paper.pdf",
                        page=1,
                        text=target,
                        method=method,
                        score=8.0,
                    ),
                ]
            return [
                SearchResult(
                    chunk_id=f"paper:p{page}:c1",
                    document_id="paper",
                    filename="paper.pdf",
                    page=page,
                    text="This passage discusses an unrelated RAG experiment.",
                    method=method,
                    score=1.0,
                )
                for page in range(5, 10)
            ]

    class AcceptingGate:
        def evaluate(self, question, results):
            assert results[0].page == 1
            return EvidenceDecision(True, 0.9, "Rare lexical evidence found.")

    response = DocumentQuestionAgent(
        RationaleRetriever(),
        evidence_gate=AcceptingGate(),
        answer_generator=FixedGenerator(target),
    ).ask("Vì sao RAG cung cấp provenance tốt hơn mô hình tham số?")

    assert response.status == AgentStatus.ANSWERED
    assert response.citations[0].page == 1
    assert any(step.name == "lexical_evidence_rescue" for step in response.trace)


def test_rationale_evidence_adds_explanatory_passage_not_only_premise() -> None:
    premise = SearchResult(
        chunk_id="paper:p3:premise",
        document_id="paper",
        filename="paper.pdf",
        page=3,
        text="We call the document index non-parametric memory.",
        method=SearchMethod.HYBRID,
        score=1.0,
    )
    explanation = SearchResult(
        chunk_id="paper:p9:reason",
        document_id="paper",
        filename="paper.pdf",
        page=9,
        text=(
            "The memory uses raw text, enabling the document index to be updated "
            "without changing model parameters."
        ),
        method=SearchMethod.HYBRID,
        score=0.8,
    )

    class RationaleCoverageRetriever:
        def search(self, query, limit, method, document_id=None):
            assert "because reason purpose" in query
            return [explanation]

    agent = DocumentQuestionAgent(RationaleCoverageRetriever())
    augmented, added = agent._augment_rationale_evidence(
        "Tại sao tác giả gọi document index là bộ nhớ phi tham số?",
        [premise],
        limit=3,
        document_id="paper",
    )

    assert added == 1
    assert [item.chunk_id for item in augmented] == [
        "paper:p3:premise",
        "paper:p9:reason",
    ]


def test_list_answer_can_keep_english_item_names_when_citation_matches_subject():
    citation = Citation(
        filename="paper.pdf",
        page=2,
        chunk_id="paper:p2:c1",
        quote="RAG achieves strong results on open-domain question answering.",
    )

    relevant, detail = DocumentQuestionAgent._answer_addresses_question(
        "RAG đạt kết quả nổi bật trên những tác vụ nào?",
        "Open-domain Question Answering. [1]",
        [citation],
    )

    assert relevant is True
    assert "citation" in detail


def test_short_entity_answer_is_relevant_when_it_appears_in_verified_citation() -> None:
    citation = Citation(
        filename="paper.pdf",
        page=3,
        chunk_id="paper:p3:c1",
        quote="We use BART-large, a pre-trained seq2seq transformer.",
    )

    relevant, detail = DocumentQuestionAgent._answer_addresses_question(
        "Tác giả sử dụng mô hình nào làm generator cho RAG?",
        "BART-large. [1]",
        [citation],
    )

    assert relevant is True
    assert "thực thể" in detail


def test_number_answer_is_relevant_when_value_appears_in_verified_citation() -> None:
    citation = Citation(
        filename="paper.pdf",
        page=6,
        chunk_id="paper:p6:c1",
        quote="RAG-Sequence outperforms BART by 2.6 Bleu points.",
    )

    relevant, detail = DocumentQuestionAgent._answer_addresses_question(
        "RAG-Sequence vượt BART bao nhiêu điểm BLEU?",
        "2.6. [1]",
        [citation],
    )

    assert relevant is True
    assert "Giá trị số" in detail


def test_comparative_rationale_adds_same_chunk_anchor_sentence_to_sources():
    evidence = [
        SearchResult(
            chunk_id="paper:p1:c1",
            document_id="paper",
            filename="paper.pdf",
            page=1,
            text=(
                "Providing provenance remains an open problem for parametric models. "
                "RAG combines parametric and explicit non-parametric memory."
            ),
            method=SearchMethod.BM25,
            score=1.0,
        )
    ]
    answer = LocalAnswer.model_validate(
        {
            "answerable": True,
            "claims": [
                {
                    "text": "RAG can provide better provenance through explicit memory.",
                    "sources": [{"sentence_id": "e1s2"}],
                }
            ],
        }
    )

    augmented, added = DocumentQuestionAgent._augment_rationale_sources(
        "Vì sao RAG cung cấp provenance tốt hơn mô hình tham số?",
        answer,
        evidence,
    )

    assert added == 1
    assert [source.sentence_id for source in augmented.claims[0].sources] == [
        "e1s2",
        "e1s1",
    ]


def test_agent_forwards_document_scope_to_retriever():
    class ScopedRetriever:
        def __init__(self):
            self.document_id = None
            self.method = None

        def search(self, query, limit, method, document_id):
            self.document_id = document_id
            self.method = method
            return []

    retriever = ScopedRetriever()
    agent = DocumentQuestionAgent(retriever)

    agent.ask("What does this paper report?", document_id="paper-123")

    assert retriever.document_id == "paper-123"
    assert retriever.method == SearchMethod.HYBRID_SELECTIVE_ONTOLOGY


def test_agent_accepts_a_separate_retrieval_method():
    class RecordingRetriever:
        def __init__(self):
            self.method = None

        def search(self, query, limit, method, document_id):
            self.method = method
            return []

    retriever = RecordingRetriever()
    agent = DocumentQuestionAgent(
        retriever,
        retrieval_method=SearchMethod.HYBRID_ONTOLOGY_CROSS_ENCODER,
    )

    agent.ask("What does this paper report?")

    assert retriever.method == SearchMethod.HYBRID_ONTOLOGY_CROSS_ENCODER


def test_agent_can_expose_five_retrieved_chunks_to_generator():
    class FiveResultRetriever:
        def search(self, *args):
            return [
                SearchResult(
                    chunk_id=f"paper:p{page}:c1",
                    document_id="paper",
                    filename="paper.pdf",
                    page=page,
                    text=f"Question answering evidence from passage {page}.",
                    method=SearchMethod.HYBRID_ONTOLOGY_RERANK,
                    score=1.0,
                    ontology_score=1.0,
                    query_concepts=["QuestionAnswering"],
                )
                for page in range(1, 6)
            ]

    class LastEvidenceGenerator:
        seen = 0

        def generate(self, question, evidence):
            self.seen = len(evidence)
            return evidence[-1].text

    generator = LastEvidenceGenerator()
    agent = DocumentQuestionAgent(
        FiveResultRetriever(),
        answer_generator=generator,
        generation_evidence_limit=5,
    )

    response = agent.ask("What question answering evidence is reported?")

    assert generator.seen == 5
    assert response.status == AgentStatus.ANSWERED
    assert response.citations[0].page == 5


def test_agent_prunes_direct_question_context_for_adaptive_generator():
    class FiveResultRetriever:
        def search(self, *args):
            return [
                SearchResult(
                    chunk_id=f"paper:p{page}:c1",
                    document_id="paper",
                    filename="paper.pdf",
                    page=page,
                    text=f"Retrieval collapse evidence from passage {page}.",
                    method=SearchMethod.HYBRID_ONTOLOGY_RERANK,
                    score=1.0,
                    ontology_score=1.0,
                    query_concepts=["InformationRetrieval"],
                )
                for page in range(1, 6)
            ]

    class AdaptiveGenerator:
        supports_adaptive_context = True
        seen = 0

        def generate(self, question, evidence):
            self.seen = len(evidence)
            return evidence[0].text

    generator = AdaptiveGenerator()
    response = DocumentQuestionAgent(
        FiveResultRetriever(),
        answer_generator=generator,
        generation_evidence_limit=5,
    ).ask("Retrieval collapse là hiện tượng gì?")

    assert generator.seen == 2
    assert response.status == AgentStatus.ANSWERED
    assert any(step.name == "context_pruning" for step in response.trace)


def test_agent_keeps_full_context_for_generic_list_question():
    class AdaptiveGenerator:
        supports_adaptive_context = True

        def generate(self, question, evidence):
            return evidence[0].text

    agent = DocumentQuestionAgent(
        FixedRetriever(),
        answer_generator=AdaptiveGenerator(),
        generation_evidence_limit=5,
    )
    rows = FixedRetriever().search()
    while len(rows) < 5:
        rows.append(rows[-1].model_copy(update={"chunk_id": f"extra-{len(rows)}"}))

    selected = agent._generation_evidence(
        "Hệ thống được đánh giá trên những tác vụ nào?",
        rows,
    )

    assert len(selected) == 5


def test_agent_keeps_full_context_for_vietnamese_entity_question() -> None:
    class AdaptiveGenerator:
        supports_adaptive_context = True

        def generate(self, question, evidence):
            return evidence[0].text

    agent = DocumentQuestionAgent(
        FixedRetriever(),
        answer_generator=AdaptiveGenerator(),
        generation_evidence_limit=5,
    )
    rows = FixedRetriever().search()
    while len(rows) < 5:
        rows.append(rows[-1].model_copy(update={"chunk_id": f"entity-{len(rows)}"}))

    selected = agent._generation_evidence(
        "Tác giả sử dụng mô hình nào làm generator cho RAG?",
        rows,
    )

    assert len(selected) == 5


def test_list_evidence_augmentation_adds_relation_anchor_and_diverse_pages() -> None:
    class ListRetriever:
        ontology = None

        def search(self, query, limit, method, document_id):
            if method == SearchMethod.HYBRID:
                return [
                    SearchResult(
                        chunk_id="paper:p4:anchor",
                        document_id="paper",
                        filename="paper.pdf",
                        page=4,
                        text=(
                            "We evaluate the system in a range of tasks. "
                            "The experiments include question answering."
                        ),
                        method=method,
                        score=0.8,
                    ),
                    SearchResult(
                        chunk_id="paper:p7:item",
                        document_id="paper",
                        filename="paper.pdf",
                        page=7,
                        text="Fact verification is another evaluation task.",
                        method=method,
                        score=0.7,
                    ),
                ]
            return []

    initial = [
        SearchResult(
            chunk_id="paper:p6:result",
            document_id="paper",
            filename="paper.pdf",
            page=6,
            text="The system reports strong results on a benchmark.",
            method=SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
            score=1.0,
        )
    ]
    agent = DocumentQuestionAgent(ListRetriever(), generation_evidence_limit=5)

    augmented, added = agent._augment_list_evidence(
        "Hệ thống được đánh giá trên những tác vụ nào?",
        initial,
        limit=5,
        document_id="paper",
    )

    assert added == 2
    assert augmented[0].chunk_id == "paper:p4:anchor"
    assert {item.page for item in augmented} >= {4, 6, 7}


def test_comparison_intent_rejects_performance_fact_for_general_difference() -> None:
    accepted, detail = DocumentQuestionAgent._answer_fulfills_intent(
        "Method A và Method B khác nhau như thế nào?",
        "Method A performs better than Method B on accuracy. [1]",
    )

    assert accepted is False
    assert "hiệu năng" in detail or "kết quả" in detail


def test_comparison_intent_does_not_treat_entity_name_as_mechanism() -> None:
    accepted, _ = DocumentQuestionAgent._answer_fulfills_intent(
        "Model-Token và Model-Sequence khác nhau như thế nào?",
        "Model-Token performs better than Model-Sequence on accuracy. [1]",
    )

    assert accepted is False


def test_comparison_intent_accepts_mechanism_contrast() -> None:
    accepted, _ = DocumentQuestionAgent._answer_fulfills_intent(
        "Method A và Method B khác nhau như thế nào?",
        "Method A uses one document, while Method B can use a different document. [1]",
    )

    assert accepted is True


def test_reason_intent_rejects_supported_restatement_without_reason() -> None:
    accepted, detail = DocumentQuestionAgent._answer_fulfills_intent(
        "Tại sao tác giả gọi chỉ mục là bộ nhớ phi tham số?",
        "Tác giả gọi chỉ mục là bộ nhớ phi tham số. [1]",
    )

    assert accepted is False
    assert "nguyên nhân" in detail


def test_reason_intent_accepts_explicit_mechanism() -> None:
    accepted, _ = DocumentQuestionAgent._answer_fulfills_intent(
        "Tại sao tác giả gọi chỉ mục là bộ nhớ phi tham số?",
        "Vì chỉ mục không chứa tham số có thể huấn luyện. [1]",
    )

    assert accepted is True


def test_reason_intent_rejects_citation_that_only_repeats_premise() -> None:
    citation = Citation(
        filename="paper.pdf",
        page=3,
        chunk_id="paper:p3:c1",
        quote="We refer to the document index as non-parametric memory.",
    )

    accepted, detail = DocumentQuestionAgent._answer_fulfills_intent(
        "Tại sao tác giả gọi document index là bộ nhớ phi tham số?",
        "Vì document index không chứa tham số có thể huấn luyện. [1]",
        [citation],
    )

    assert accepted is False
    assert "citation" in detail.lower()


def test_reason_intent_accepts_citation_with_explicit_mechanism() -> None:
    citation = Citation(
        filename="paper.pdf",
        page=9,
        chunk_id="paper:p9:c1",
        quote="Raw text enables the document index to be updated independently.",
    )

    accepted, _ = DocumentQuestionAgent._answer_fulfills_intent(
        "Tại sao tác giả gọi document index là bộ nhớ phi tham số?",
        "Vì tri thức nằm trong chỉ mục có thể cập nhật độc lập. [1]",
        [citation],
    )

    assert accepted is True


def test_reason_intent_accepts_no_improvement_and_simplicity_evidence() -> None:
    citation = Citation(
        filename="paper.pdf",
        page=18,
        chunk_id="paper:p18:c1",
        quote=(
            "We did not find that these improved performance, so in the interests "
            "of simplicity, we omit them."
        ),
    )

    accepted, _ = DocumentQuestionAgent._answer_fulfills_intent(
        "Vì sao tác giả loại bỏ cơ chế null document?",
        "Vì cơ chế này không cải thiện hiệu năng nên tác giả loại bỏ để đơn giản hóa. [1]",
        [citation],
    )

    assert accepted is True


@pytest.mark.parametrize("limit", [0, 6])
def test_agent_rejects_invalid_generation_evidence_limit(limit):
    with pytest.raises(ValueError):
        DocumentQuestionAgent(FixedRetriever(), generation_evidence_limit=limit)


def test_agent_rejects_llm_answer_when_support_verifier_rejects_it():
    class StructuredGenerator:
        def generate(self, question, evidence):
            return LocalAnswer.model_validate(
                {
                    "answerable": True,
                    "claims": [
                        {
                            "text": "The paper has a different disadvantage.",
                            "sources": [{"sentence_id": "e1s1"}],
                        }
                    ],
                }
            )

    class RejectingVerifier:
        def verify(self, question, answer, citations):
            return SupportVerdict(
                supported=False,
                confidence=0.96,
                reason="The evidence is only topically related.",
            )

    agent = DocumentQuestionAgent(
        FixedRetriever(),
        answer_generator=StructuredGenerator(),
        answer_support_verifier=RejectingVerifier(),
    )

    response = agent.ask("What disadvantage does the paper report?")

    assert response.status == AgentStatus.INSUFFICIENT_EVIDENCE
    assert response.citations == []
    assert response.trace[-2].name == "answer_support_check"
    assert response.trace[-2].status == "rejected"


def test_agent_keeps_llm_answer_when_support_verifier_accepts_it():
    class StructuredGenerator:
        def generate(self, question, evidence):
            return LocalAnswer.model_validate(
                {
                    "answerable": True,
                    "claims": [
                        {
                            "text": "Question answering uses evidence.",
                            "sources": [{"sentence_id": "e2s1"}],
                        }
                    ],
                }
            )

    class AcceptingVerifier:
        def verify(self, question, answer, citations):
            return SupportVerdict(
                supported=True,
                confidence=0.92,
                reason="The citation directly supports the answer.",
            )

    agent = DocumentQuestionAgent(
        FixedRetriever(),
        answer_generator=StructuredGenerator(),
        answer_support_verifier=AcceptingVerifier(),
    )

    response = agent.ask("What does question answering use?")

    assert response.status == AgentStatus.ANSWERED
    assert response.citations[0].page == 2
    assert response.trace[-2].name == "answer_support_check"
    assert response.trace[-2].status == "accepted"


def test_agent_skips_llm_verifier_for_verbatim_cited_claim():
    class VerbatimGenerator:
        def generate(self, question, evidence):
            return LocalAnswer.model_validate(
                {
                    "answerable": True,
                    "claims": [
                        {
                            "text": "Question answering uses evidence",
                            "sources": [{"sentence_id": "e2s1"}],
                        }
                    ],
                }
            )

    class MustNotRun:
        def verify(self, question, answer, evidence):
            raise AssertionError("Verbatim claims must not call the LLM verifier")

    response = DocumentQuestionAgent(
        FixedRetriever(),
        answer_generator=VerbatimGenerator(),
        claim_support_verifier=MustNotRun(),
    ).ask("What does question answering use?")

    assert response.status == AgentStatus.ANSWERED
    assert response.confidence == 1.0
    fast_path = next(step for step in response.trace if step.name == "claim_fast_path")
    assert fast_path.status == "completed"


def test_agent_skips_llm_verifier_for_high_confidence_multilingual_entailment():
    class VietnameseGenerator:
        def generate(self, question, evidence):
            return LocalAnswer.model_validate(
                {
                    "answerable": True,
                    "claims": [
                        {
                            "text": "Hỏi đáp sử dụng bằng chứng để trả lời câu hỏi.",
                            "sources": [{"sentence_id": "e2s1"}],
                        }
                    ],
                }
            )

    class HighConfidenceNli:
        def score_pairs(self, pairs):
            assert pairs == [
                (
                    "Question answering uses evidence to answer questions.",
                    "Hỏi đáp sử dụng bằng chứng để trả lời câu hỏi.",
                )
            ]
            return [0.995]

    class MustNotRun:
        def verify(self, question, answer, evidence):
            raise AssertionError("High-confidence NLI must skip the LLM verifier")

    response = DocumentQuestionAgent(
        FixedRetriever(),
        answer_generator=VietnameseGenerator(),
        claim_support_verifier=MustNotRun(),
        claim_entailment_scorer=HighConfidenceNli(),
    ).ask("Hỏi đáp sử dụng bằng chứng gì?")

    assert response.status == AgentStatus.ANSWERED
    assert response.confidence == 1.0
    assert any(step.name == "claim_nli_fast_path" for step in response.trace)
    fast_path = next(
        step for step in response.trace if step.name == "claim_nli_fast_path"
    )
    assert fast_path.status == "completed"
    assert "bỏ qua lượt gọi LLM" in fast_path.detail


def test_agent_falls_back_to_llm_when_multilingual_entailment_is_uncertain():
    class VietnameseGenerator:
        def generate(self, question, evidence):
            return LocalAnswer.model_validate(
                {
                    "answerable": True,
                    "claims": [
                        {
                            "text": "Hỏi đáp sử dụng bằng chứng để trả lời câu hỏi.",
                            "sources": [{"sentence_id": "e2s1"}],
                        }
                    ],
                }
            )

    class UncertainNli:
        def score_pairs(self, pairs):
            return [0.7]

    class AcceptingVerifier:
        def __init__(self):
            self.calls = 0

        def verify(self, question, answer, evidence):
            self.calls += 1
            return ClaimSupportReport(
                verdicts=[
                    ClaimSupportVerdict(
                        claim_index=1,
                        supported=True,
                        confidence=0.94,
                        reason="The citation supports the translated claim.",
                    )
                ]
            )

    verifier = AcceptingVerifier()
    response = DocumentQuestionAgent(
        FixedRetriever(),
        answer_generator=VietnameseGenerator(),
        claim_support_verifier=verifier,
        claim_entailment_scorer=UncertainNli(),
    ).ask("Hỏi đáp sử dụng bằng chứng gì?")

    assert response.status == AgentStatus.ANSWERED
    assert response.confidence == 1.0
    assert verifier.calls == 1
    assert not any(step.name == "claim_nli_fast_path" for step in response.trace)
    assert not any(
        step.name == "claim_nli_fast_path" for step in response.trace
    )


def test_agent_rejects_when_any_claim_level_verdict_is_unsupported():
    class StructuredGenerator:
        def generate(self, question, evidence):
            return LocalAnswer.model_validate(
                {
                    "answerable": True,
                    "claims": [
                        {
                            "text": "Question answering relies on evidence.",
                            "sources": [{"sentence_id": "e2s1"}],
                        }
                    ],
                }
            )

    class RejectingClaimVerifier:
        def verify(self, question, answer, evidence):
            return ClaimSupportReport(
                verdicts=[
                    ClaimSupportVerdict(
                        claim_index=1,
                        supported=False,
                        confidence=0.94,
                        reason="The citation discusses a different use.",
                    )
                ]
            )

    agent = DocumentQuestionAgent(
        FixedRetriever(),
        answer_generator=StructuredGenerator(),
        claim_support_verifier=RejectingClaimVerifier(),
    )
    response = agent.ask("What does question answering use?")

    assert response.status == AgentStatus.INSUFFICIENT_EVIDENCE
    assert response.trace[-2].name == "claim_support_check"
    assert response.trace[-2].status == "rejected"


def test_agent_keeps_supported_claims_when_another_claim_is_rejected():
    class MixedClaimGenerator:
        def generate(self, question, evidence):
            return LocalAnswer.model_validate(
                {
                    "answerable": True,
                    "claims": [
                        {
                            "text": "Question answering uses evidence.",
                            "sources": [{"sentence_id": "e2s1"}],
                        },
                        {
                            "text": "It completely eliminates hallucination.",
                            "sources": [{"sentence_id": "e2s1"}],
                        },
                    ],
                }
            )

    class MixedClaimVerifier:
        def __init__(self):
            self.calls = 0

        def verify(self, question, answer, evidence):
            self.calls += 1
            assert len(answer.claims) == 1
            assert "hallucination" in answer.claims[0].text
            return ClaimSupportReport(
                verdicts=[
                    ClaimSupportVerdict(
                        claim_index=1,
                        supported=False,
                        confidence=0.98,
                        reason="The citation does not support this guarantee.",
                    ),
                ]
            )

    verifier = MixedClaimVerifier()
    response = DocumentQuestionAgent(
        FixedRetriever(),
        answer_generator=MixedClaimGenerator(),
        claim_support_verifier=verifier,
    ).ask("What does question answering use?")

    assert response.status == AgentStatus.ANSWERED
    assert response.answer.startswith("Question answering uses evidence.")
    assert "hallucination" not in response.answer
    assert len(response.citations) == 1
    assert response.citations[0].page == 2
    assert response.confidence >= 0.96
    assert verifier.calls == 1
    fast_path = next(step for step in response.trace if step.name == "claim_fast_path")
    assert "1/2 claim" in fast_path.detail
    assert "chỉ gửi 1 claim" in fast_path.detail
    filter_step = next(step for step in response.trace if step.name == "claim_filter")
    assert filter_step.status == "completed"
    assert "Đã loại 1 claim" in filter_step.detail


def test_agent_defers_weak_heuristic_gate_to_claim_verifier_over_top_five():
    class FiveCandidateRetriever:
        ontology = None

        def search(self, *args):
            rows = [
                "Đoạn nền không trả lời câu hỏi.",
                "Một đoạn liên quan chung đến hệ thống.",
                "Tài liệu mô tả một bộ dữ liệu hỏi đáp.",
                "Đoạn này nói về tìm kiếm nhưng không nói về kiểm tra bằng chứng.",
                (
                    "Agent kiểm tra evidence có hỗ trợ kết luận hay không và từ chối "
                    "khi evidence không đủ để hạn chế hallucination."
                ),
            ]
            return [
                SearchResult(
                    chunk_id=f"paper:p{page}:c1",
                    document_id="paper",
                    filename="paper.pdf",
                    page=page,
                    text=text,
                    method=SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
                    score=0.3,
                    semantic_score=0.3,
                )
                for page, text in enumerate(rows, start=1)
            ]

    class FifthEvidenceGenerator:
        def generate(self, question, evidence):
            assert len(evidence) == 5
            return LocalAnswer.model_validate(
                {
                    "answerable": True,
                    "claims": [
                        {
                            "text": (
                                "Evidence Gate giúp từ chối khi bằng chứng không đủ, "
                                "qua đó hạn chế hallucination."
                            ),
                            "sources": [{"sentence_id": "e5s1"}],
                        }
                    ],
                }
            )

    class AcceptingClaimVerifier:
        def verify(self, question, answer, evidence):
            return ClaimSupportReport(
                verdicts=[
                    ClaimSupportVerdict(
                        claim_index=1,
                        supported=True,
                        confidence=0.93,
                        reason="The fifth passage directly states the purpose.",
                    )
                ]
            )

    response = DocumentQuestionAgent(
        FiveCandidateRetriever(),
        answer_generator=FifthEvidenceGenerator(),
        claim_support_verifier=AcceptingClaimVerifier(),
        generation_evidence_limit=5,
    ).ask("Tại sao hệ thống cần Evidence Gate?")

    assert response.status == AgentStatus.ANSWERED
    assert response.citations[0].page == 5
    assert response.confidence == 0.93
    gate_step = next(step for step in response.trace if step.name == "evidence_gate")
    assert gate_step.status == "deferred"
    assert "kiểm tra từng claim" in gate_step.detail


def test_agent_repairs_overclaimed_answer_to_exact_cited_sentence():
    class OneResultRetriever:
        ontology = None

        def search(self, *args):
            return [
                SearchResult(
                    chunk_id="paper:p7:c1",
                    document_id="paper",
                    filename="paper.pdf",
                    page=7,
                    text=(
                        "Agent kiểm tra evidence có hỗ trợ kết luận hay không trước "
                        "khi trả lời."
                    ),
                    method=SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
                    score=0.3,
                    semantic_score=0.3,
                )
            ]

    class OverclaimingGenerator:
        def generate(self, question, evidence):
            return LocalAnswer.model_validate(
                {
                    "answerable": True,
                    "claims": [
                        {
                            "text": (
                                "Evidence Gate kiểm tra bằng chứng và loại bỏ hoàn toàn "
                                "hallucination."
                            ),
                            "sources": [{"sentence_id": "e1s1"}],
                        }
                    ],
                }
            )

    class RepairAwareVerifier:
        def __init__(self):
            self.calls = 0

        def verify(self, question, answer, evidence):
            self.calls += 1
            exact = answer.claims[0].text == evidence[0].text
            return ClaimSupportReport(
                verdicts=[
                    ClaimSupportVerdict(
                        claim_index=1,
                        supported=exact,
                        confidence=0.91,
                        reason=(
                            "Exact cited sentence."
                            if exact
                            else "The claim adds an unsupported guarantee."
                        ),
                    )
                ]
            )

    verifier = RepairAwareVerifier()
    response = DocumentQuestionAgent(
        OneResultRetriever(),
        answer_generator=OverclaimingGenerator(),
        claim_support_verifier=verifier,
    ).ask("Hệ thống làm gì trước khi trả lời?")

    assert response.status == AgentStatus.ANSWERED
    assert response.answer.startswith("Agent kiểm tra evidence")
    assert response.citations[0].page == 7
    assert verifier.calls == 2
    assert any(step.name == "claim_repair" for step in response.trace)


def test_evidence_gate_can_require_lexical_support_for_ontology_match():
    result = SearchResult(
        chunk_id="paper:1",
        document_id="paper",
        filename="paper.pdf",
        page=1,
        text="This passage discusses an unrelated experiment.",
        method=SearchMethod.HYBRID_ONTOLOGY_RERANK,
        score=1.0,
        ontology_score=1.0,
        query_concepts=["QuestionAnswering"],
    )
    gate = EvidenceGate(EvidenceGateConfig(ontology_min_overlap=2))

    decision = gate.evaluate("How does question answering use evidence?", [result])

    assert decision.accepted is False


def test_evidence_gate_ignores_ontology_score_when_selective_gate_is_skipped():
    result = SearchResult(
        chunk_id="paper:1",
        document_id="paper",
        filename="paper.pdf",
        page=1,
        text="This passage discusses an unrelated experiment.",
        method=SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
        score=1.0,
        semantic_score=0.1,
        ontology_score=0.95,
        ontology_gate_applied=False,
        effective_ontology_weight=0.0,
        query_concepts=["QuestionAnswering"],
    )

    skipped = EvidenceGate().evaluate(
        "How does question answering use evidence?", [result]
    )
    applied = EvidenceGate().evaluate(
        "How does question answering use evidence?",
        [
            result.model_copy(
                update={
                    "ontology_gate_applied": True,
                    "effective_ontology_weight": 0.05,
                }
            )
        ],
    )

    assert skipped.accepted is False
    assert skipped.confidence == 0.1
    assert applied.accepted is True
    assert "Ontology" in applied.reason


def test_evidence_gate_rejects_topic_only_evidence_for_list_question():
    result = SearchResult(
        chunk_id="paper:1",
        document_id="paper",
        filename="paper.pdf",
        page=1,
        text=(
            "Mô hình ngôn ngữ không có truy hồi. Một mô hình ngôn ngữ có thể "
            "tạo câu trả lời mà không đọc tài liệu của người dùng."
        ),
        method=SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
        score=1.0,
        semantic_score=0.8,
        ontology_score=0.9,
        query_concepts=["InformationRetrieval"],
        chunk_concepts=["InformationRetrieval", "RetrievalAugmentedGeneration"],
    )

    decision = EvidenceGate().evaluate(
        "Truy hồi thông tin có các phương pháp con nào?", [result]
    )

    assert decision.accepted is False
    assert "yêu cầu liệt kê" in decision.reason


def test_agent_extracts_explicit_composition_without_llm_verifier_drift():
    class CompositionRetriever:
        def search(self, *args):
            return [
                SearchResult(
                    chunk_id="paper:p3:c1",
                    document_id="paper",
                    filename="paper.pdf",
                    page=3,
                    text=(
                        "Hybrid Search kết hợp BM25 với Semantic Search để tận dụng "
                        "cả từ khóa chính xác và sự tương đồng về ý nghĩa."
                    ),
                    method=SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
                    score=1.0,
                    ontology_score=1.0,
                    query_concepts=["HybridSearch"],
                    chunk_concepts=["HybridSearch", "KeywordSearch", "SemanticSearch"],
                )
            ]

    class MustNotRun:
        def generate(self, question, evidence):
            raise AssertionError("Explicit composition must not call the LLM")

        def verify(self, question, answer, evidence):
            raise AssertionError("Explicit composition must not call the LLM verifier")

    response = DocumentQuestionAgent(
        CompositionRetriever(),
        answer_generator=MustNotRun(),
        claim_support_verifier=MustNotRun(),
    ).ask("Hybrid Search kết hợp những phương pháp nào?")

    assert response.status == AgentStatus.ANSWERED
    assert response.answer == "Hybrid Search kết hợp BM25 với Semantic Search."
    assert response.citations[0].page == 3
    assert "Hybrid Search kết hợp BM25 với Semantic Search" in response.citations[0].quote
    assert response.trace[-2].name == "claim_support_check"
    assert response.trace[-2].status == "accepted"


def test_evidence_gate_accepts_explicit_list_answer():
    result = SearchResult(
        chunk_id="paper:1",
        document_id="paper",
        filename="paper.pdf",
        page=1,
        text=(
            "Các phương pháp truy hồi thông tin bao gồm Keyword Search, "
            "Semantic Search và Hybrid Search."
        ),
        method=SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
        score=1.0,
        semantic_score=0.8,
        ontology_score=0.9,
        query_concepts=["InformationRetrieval"],
        chunk_concepts=["KeywordSearch", "SemanticSearch", "HybridSearch"],
    )

    decision = EvidenceGate().evaluate(
        "Truy hồi thông tin có các phương pháp con nào?", [result]
    )

    assert decision.accepted is True


def test_agent_collects_direct_taxonomy_child_evidence_for_list_question():
    agent = make_agent()
    agent.retriever.add(
        [
            Chunk(
                id=f"paper:p{page}:c1",
                document_id="paper",
                filename="paper.pdf",
                page=page,
                text=text,
                concepts=[concept],
            )
            for page, concept, text in [
                (1, "KeywordSearch", "Keyword search uses BM25 lexical ranking."),
                (2, "SemanticSearch", "Semantic search uses vector embeddings."),
                (3, "HybridSearch", "Hybrid search combines lexical and semantic ranks."),
            ]
        ]
    )
    question = "Truy hồi thông tin có các phương pháp con nào?"
    original = agent.retriever.search(
        question,
        5,
        SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
        "paper",
    )

    augmented, children = agent._augment_taxonomy_list_evidence(
        question,
        original,
        limit=5,
        document_id="paper",
    )

    assert children == ["HybridSearch", "KeywordSearch", "SemanticSearch"]
    assert {item.page for item in augmented[:3]} == {1, 2, 3}

    response = agent.ask(question, document_id="paper")

    assert response.status == AgentStatus.ANSWERED
    assert response.answer == (
        "Các phương pháp con trực tiếp là Hybrid Search, Keyword Search "
        "và Semantic Search."
    )
    assert {citation.page for citation in response.citations} == {1, 2, 3}
    assert any(step.name == "taxonomy_evidence" for step in response.trace)


def test_taxonomy_prefers_explicit_list_sentence_over_chunk_preview():
    agent = make_agent()
    sentence = "Information Retrieval có các nhánh Keyword Search, Semantic Search và Hybrid Search."
    agent.retriever.add([
        Chunk(
            id="paper:p1:c1",
            document_id="paper",
            filename="paper.pdf",
            page=1,
            text=("A research document describes related topics. " * 10) + sentence,
            concepts=["InformationRetrieval", "KeywordSearch", "SemanticSearch", "HybridSearch"],
        )
    ])
    response = agent.ask("Information Retrieval gồm những nhánh nào?", document_id="paper")
    assert response.status == AgentStatus.ANSWERED
    assert [citation.quote for citation in response.citations] == [sentence]


def test_default_evidence_gate_uses_development_selected_thresholds():
    config = EvidenceGate().config

    assert config.ontology_threshold == 0.80
    assert config.semantic_threshold == 0.55
    assert config.combined_semantic_threshold == 0.40
    assert config.combined_min_overlap == 3
    assert config.cross_encoder_threshold == 0.50
    assert config.cross_encoder_min_overlap == 3


def test_evidence_gate_can_use_calibrated_cross_encoder_score():
    result = SearchResult(
        chunk_id="paper:1",
        document_id="paper",
        filename="paper.pdf",
        page=1,
        text="The tested embedding models include GloVe and Word2vec.",
        method=SearchMethod.HYBRID_ONTOLOGY_CROSS_ENCODER,
        score=0.9,
    )
    gate = EvidenceGate(
        EvidenceGateConfig(
            cross_encoder_threshold=0.8,
            cross_encoder_min_overlap=1,
        )
    )

    accepted = gate.evaluate("What embedding models are tested?", [result])
    rejected = gate.evaluate(
        "What embedding models are tested?",
        [result.model_copy(update={"score": 0.7})],
    )

    assert accepted.accepted is True
    assert rejected.accepted is False
