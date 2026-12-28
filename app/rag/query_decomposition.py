"""Question-only local decomposition for the experimental multi-hop retriever."""
from __future__ import annotations

import json
import re

import httpx
from pydantic import BaseModel, Field

from app.rag.multihop import EvidenceCondition, decompose_question
from app.rag.retriever import tokenize


class QueryDecomposition(BaseModel):
    conditions: list[str] = Field(min_length=1, max_length=4)


# Only split when the question itself requests more than one semantic target.
# Mere co-occurrence of method, dataset and metric words is not enough.
_MULTI_INTENT = re.compile(
    r"\b(?:outperform\w*|better|worse|difference|versus|vs|compared to|relative to|"
    r"compare|comparison|than|between|both|and|as well as|so sanh|va|hon)\b"
)
_COMPARE_EXISTENCE = re.compile(r"^(?:do|did|does|is|are|was|were)\b.*\bcompare\b")
_TECHNICAL_ANCHOR = re.compile(r"\b(?:[A-Z][A-Z0-9-]{1,}|[A-Za-z][A-Za-z0-9-]*\d[A-Za-z0-9-]*)\b")
_STOP = {"what", "which", "how", "who", "where", "when", "why", "is", "are", "was", "were", "do", "does", "did", "the", "a", "an", "to", "for", "of", "in", "on", "by", "with", "from", "their", "they", "it", "this", "that", "reported", "described", "presented", "paper", "study", "authors", "research", "results", "result", "evidence", "method", "technique", "approach", "using", "used", "use"}
_EQUIVALENT = {
    "phenomena": "phenomenon", "phenomenons": "phenomenon", "incorporating": "add",
    "adding": "add", "enriching": "add", "enrich": "add", "embeddings": "embedding",
    "metrics": "metric", "datasets": "dataset", "models": "model", "judgements": "judgment",
    "judgments": "judgment", "judgement": "judgment",
}
_SCOPE_GROUPS = (
    {"dataset", "datasets", "corpus", "corpora", "benchmark", "benchmarks"},
    {"accuracy"}, {"precision"}, {"recall"}, {"f1"}, {"bleu"}, {"rouge"}, {"mrr"}, {"ndcg"},
)


def _anchors(text: str) -> set[str]:
    anchors = set(_TECHNICAL_ANCHOR.findall(text))
    anchors.update(re.findall(r"(?i)\b(?:model|baseline|dataset|system)\s+([A-Z])\b", text))
    return {anchor.casefold() for anchor in anchors}


def _signature(text: str) -> set[str]:
    return {_EQUIVALENT.get(word, word) for word in tokenize(text) if word not in _STOP}


def guard_conditions(question: str, clauses: list[str]) -> tuple[list[str], str]:
    """Keep independent requested conditions; reject invented technical anchors.

    Conservative question-only filter. It is not a semantic entailment judge.
    """
    normalized = " ".join(tokenize(question))
    if not _MULTI_INTENT.search(normalized) or _COMPARE_EXISTENCE.search(normalized):
        return [question], "single_target"
    original_anchors = _anchors(question)
    original_words = set(tokenize(question))
    unique: list[str] = []
    for clause in clauses:
        anchors = _anchors(clause)
        if anchors - original_anchors:
            return [question], "invented_anchor"
        clause_words = set(tokenize(clause))
        if any(clause_words & group and not original_words & group for group in _SCOPE_GROUPS):
            return [question], "invented_scope"
        signature = _signature(clause)
        duplicate = False
        for previous in unique:
            other = _signature(previous)
            # Never merge two distinct named model or dataset targets.
            if _anchors(previous) != anchors:
                continue
            overlap = len(signature & other) / max(1, len(signature | other))
            if signature == other or overlap >= 0.8:
                duplicate = True
                break
        if not duplicate:
            unique.append(clause)
    if len(unique) < 2:
        return [question], "duplicate_or_single"
    if not original_anchors <= set().union(*(_anchors(c) for c in unique)):
        return [question], "missing_anchor"
    return unique, "distinct_conditions"


class OllamaQueryDecomposer:
    def __init__(self, model: str = "qwen3:4b", *, transport=None, guarded: bool = True) -> None:
        self.model = model
        self.transport = transport
        self.guarded = guarded
        self.last_guard: str | None = None
        self.last_error: str | None = None

    def decompose(self, question: str) -> tuple[list[EvidenceCondition], str]:
        self.last_error = None
        self.last_guard = None
        payload = {
            "model": self.model,
            "stream": False,
            "think": False,
            "format": QueryDecomposition.model_json_schema(),
            "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 220},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Decompose a scientific-paper question into the minimum set of "
                        "distinct evidence conditions that must jointly be supported. "
                        "Return one condition for a simple single-fact question. For a "
                        "comparison identify both compared sides and the stated dataset "
                        "or metric only when requested. Preserve named entities and "
                        "negation. Do not answer the question, invent entities, assume "
                        "a result, or use external knowledge. Each condition must be a complete "
                        "natural-language question of at least four words, not an isolated entity "
                        "or keyword. Example: Does model A outperform B on X? Conditions: "
                        "What is the reported result of A on X? What is the reported result "
                        "of B on X? Return JSON only."
                    ),
                },
                {"role": "user", "content": question},
            ],
        }
        try:
            with httpx.Client(timeout=90, trust_env=False, transport=self.transport) as client:
                response = client.post("http://127.0.0.1:11434/api/chat", json=payload)
                response.raise_for_status()
            parsed = QueryDecomposition.model_validate_json(response.json()["message"]["content"])
            clauses = list(dict.fromkeys(" ".join(s.split()) for s in parsed.conditions if s.strip()))
            if not clauses or any(len(clause) > 400 or len(clause.split()) < 4 for clause in clauses):
                raise ValueError("Invalid condition lengths")
        except (httpx.HTTPError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            self.last_error = type(exc).__name__ + ": " + str(exc)[:300]
            if self.guarded:
                self.last_guard = "fallback_original"
                return [EvidenceCondition("question", question)], "rule_fallback"
            return decompose_question(question), "rule_fallback"
        if self.guarded:
            clauses, self.last_guard = guard_conditions(question, clauses)
        if len(clauses) == 1:
            return [EvidenceCondition("question", question)], "ollama_simple"
        return [
            EvidenceCondition(f"condition_{i}", clause)
            for i, clause in enumerate(clauses, 1)
        ], "ollama"
