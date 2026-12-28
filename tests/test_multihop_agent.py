import json

import httpx
import numpy as np

from app.agent.multihop import (
    CoverageVerdict,
    MultiHopQuestionAgent,
    OllamaMultiHopSynthesis,
    SynthesisCoverage,
    VerifiedCondition,
)
from app.agent.ollama import (
    Claim,
    ClaimSupportReport,
    ClaimSupportVerdict,
    LocalAnswer,
    SourceReference,
    sentence_sources,
)
from app.models import AgentStatus, Chunk
from app.ontology.service import OntologyService
from app.rag.multihop import EvidenceCondition
from app.rag.multihop_runtime import MultiHopMode, MultiHopRetriever
from app.rag.retriever import InMemoryHybridRetriever


class Encoder:
    def encode(self, texts):
        return np.asarray([[1., 0.] for _ in texts], dtype=np.float32)


class Scorer:
    def score_pairs(self, pairs):
        return [3.0 if ("Model A" in q and "Model A" in text) or ("Model B" in q and "Model B" in text) else 0.0 for q, text in pairs]


class Decomposer:
    def decompose(self, question):
        return [EvidenceCondition("a", "What is the accuracy of Model A?"), EvidenceCondition("b", "What is the accuracy of Model B?")], "fixture"


class Generator:
    def generate(self, question, evidence):
        target = "Model A" if "Model A" in question else "Model B"
        for sid, (_, quote) in sentence_sources(evidence).items():
            if target in quote:
                return LocalAnswer(answerable=True, claims=[Claim(text=quote, sources=[SourceReference(sentence_id=sid)])])
        return LocalAnswer(answerable=False, claims=[])


class Verifier:
    def __init__(self, reject_question=None):
        self.questions = []
        self.reject_question = reject_question

    def verify(self, question, answer, evidence):
        self.questions.append(question)
        return ClaimSupportReport(verdicts=[ClaimSupportVerdict(claim_index=i, supported=question != self.reject_question, confidence=0.9, reason="fixture verdict") for i, _ in enumerate(answer.claims, 1)])


class Synthesis:
    def __init__(self, omit=False):
        self.calls = 0
        self.omit = omit

    def synthesize(self, question, evidence, conditions):
        self.calls += 1
        return LocalAnswer(answerable=True, claims=[c for item in conditions for c in item.answer.claims])

    def check_coverage(self, question, answer, conditions):
        return SynthesisCoverage(conditions=[CoverageVerdict(condition_id=condition.condition.id, covered=not (self.omit and i == 1), reason="fixture coverage") for i, condition in enumerate(conditions)], consistent=True, reason="fixture summary")


QUESTION = "What are the accuracy values of Model A and Model B?"


def build_agent(*, include_b=True, reject_question=None, omit=False):
    ontology = OntologyService()
    retriever = InMemoryHybridRetriever(semantic_encoder=Encoder(), ontology_service=ontology)
    chunks = [Chunk(id="a", document_id="paper", filename="paper.pdf", page=1, text="Model A accuracy is 91%."),
              Chunk(id="outside", document_id="other", filename="other.pdf", page=1, text="Model B accuracy is 99%.")]
    if include_b:
        chunks.append(Chunk(id="b", document_id="paper", filename="paper.pdf", page=2, text="Model B accuracy is 88%."))
    indexed, _ = ontology.index_chunks(chunks)
    retriever.add(indexed)
    verifier = Verifier(reject_question)
    synthesis = Synthesis(omit)
    return MultiHopQuestionAgent(MultiHopRetriever(retriever, Scorer(), Decomposer()), Generator(), verifier, synthesis), verifier, synthesis


def test_multihop_verifies_each_condition_then_synthesis_and_scopes_citations():
    agent, verifier, synthesis = build_agent()
    response = agent.ask(QUESTION, "paper")
    assert response.status == AgentStatus.ANSWERED
    assert response.evidence_coverage == 1
    assert response.missing_condition_ids == []
    assert {c.chunk_id for c in response.citations} == {"a", "b"}
    assert len(verifier.questions) == 3 and synthesis.calls == 1
    assert "outside" not in response.candidate_ids
    assert all(edge.source_chunk_id in {e.chunk_id for e in response.evidence} for path in response.paths.values() for edge in path)


def test_multihop_refuses_and_reports_missing_condition_without_synthesis():
    agent, verifier, synthesis = build_agent(include_b=False)
    response = agent.ask(QUESTION, "paper")
    assert response.status == AgentStatus.INSUFFICIENT_EVIDENCE
    assert response.missing_condition_ids == ["b"]
    assert response.evidence_coverage == 0.5
    assert response.conditions[0].citations[0].chunk_id == "a"
    assert not response.citations and synthesis.calls == 0
    assert len(verifier.questions) == 1


def test_multihop_rejects_unsupported_condition_and_incomplete_synthesis():
    agent, _, synthesis = build_agent(reject_question="What is the accuracy of Model B?")
    assert agent.ask(QUESTION, "paper").missing_condition_ids == ["b"]
    assert synthesis.calls == 0
    agent, _, _ = build_agent(omit=True)
    result = agent.ask(QUESTION, "paper")
    assert result.status == AgentStatus.INSUFFICIENT_EVIDENCE
    assert result.conditions[1].status == "synthesis_incomplete"
    assert result.missing_condition_ids == ["b"]
    assert result.evidence_coverage == 1


def test_single_question_falls_back_without_synthesis():
    agent, _, synthesis = build_agent()
    result = agent.ask("What is the accuracy of Model A?", "paper", MultiHopMode.CONSTRAINED)
    assert result.effective_mode == MultiHopMode.HYBRID_CE
    assert result.status == AgentStatus.ANSWERED
    assert synthesis.calls == 0


def test_experimental_ablation_modes_reuse_identical_candidate_pool():
    agent, _, _ = build_agent()
    results = [agent.retriever.retrieve(QUESTION, "paper", mode) for mode in MultiHopMode]
    assert all(result.candidate_ids == results[0].candidate_ids for result in results)
    assert all(len(result.evidence) <= 5 for result in results)
    assert all(all(item.document_id == "paper" for item in result.evidence) for result in results)


def test_synthesis_resolves_condition_ids_to_original_citations():
    def handler(request):
        payload = json.loads(request.content)
        assert "condition_ids" in json.dumps(payload["format"])
        reply = {"answerable": True, "claims": [{"text": "Model A outperforms Model B.", "condition_ids": ["a", "b"]}]}
        return httpx.Response(200, json={"done": True, "message": {"content": json.dumps(reply)}})

    verified = [VerifiedCondition(EvidenceCondition(cid, f"Question {cid}"), LocalAnswer(answerable=True,
        claims=[Claim(text="verified", sources=[SourceReference(sentence_id=sid)])])) for cid, sid in (("a", "e1s1"), ("b", "e2s1"))]
    answer = OllamaMultiHopSynthesis(transport=httpx.MockTransport(handler)).synthesize(QUESTION, [], verified)
    assert [citation.sentence_id for citation in answer.claims[0].sources] == ["e1s1", "e2s1"]
