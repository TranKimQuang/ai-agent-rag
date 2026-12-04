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
    EvidenceGate,
    EvidenceGateConfig,
)
from app.models import AgentStatus, Chunk, SearchMethod, SearchResult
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
    assert response.trace[-1].name == "citation_validation"


def test_agent_refuses_when_no_evidence_exists() -> None:
    response = make_agent().ask("Tài liệu nói gì về vật lý lượng tử?")

    assert response.status == AgentStatus.INSUFFICIENT_EVIDENCE
    assert response.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert response.citations == []
    assert any(step.status == "rejected" for step in response.trace)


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


def test_agent_rejects_when_any_claim_level_verdict_is_unsupported():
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
