"""Experimental, source-backed input preparation for small result extractors."""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.ontology.result_extraction import (
    ExtractedResult,
    ExtractionAudit,
    RejectedExtraction,
    _sentence_spans,
    validate_result_for_context,
)

_METRIC = re.compile(r"\b(?:F[1-9](?:[- ]score)?|BLEU(?:-\d+)?|ROUGE(?:-[A-Za-z0-9]+)?|accuracy|precision|recall|MRR|nDCG|perplexity|AUC|RMSE|MAE|exact match)\b", re.IGNORECASE)
_NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?%?(?!\w|\.\d|%)")
_NAME = re.compile(r"\b(?:[A-Z][A-Z0-9]{1,}(?:[-+][A-Za-z0-9]+)*|[A-Z][a-z]+(?:[-+][A-Z][A-Za-z0-9]+)+|[A-Z][a-z]+[A-Z][A-Za-z0-9]+)\b")
_PLACEHOLDER = re.compile(r"(?:BIBREF|TABREF|FIGREF|UID)\d+", re.IGNORECASE)


@dataclass(frozen=True)
class ResultWindow:
    id: int
    first_sentence: int
    last_sentence: int
    quote: str
    metrics: tuple[str, ...]
    values: tuple[str, ...]
    names: tuple[str, ...]
    dataset_hints: tuple[str, ...]


def prepare_result_windows(context: str, ontology_labels: list[str] | None = None, dataset_labels: list[str] | None = None) -> list[ResultWindow]:
    """Select bounded windows anchored on numeric tokens near explicit metrics."""
    spans = _sentence_spans(context)
    windows = []
    for index, (start, end) in enumerate(spans):
        sentence = context[start:end]
        values = tuple(dict.fromkeys(match.group() for match in _NUMBER.finditer(sentence)))
        if not values:
            continue
        quote = context[spans[max(0, index - 2)][0]:end]
        metrics = tuple(dict.fromkeys(match.group() for match in _METRIC.finditer(quote)))
        if not metrics or len(quote) > 1200:
            continue
        names = [match.group() for match in _NAME.finditer(quote) if not _PLACEHOLDER.fullmatch(match.group())]
        for label in ontology_labels or []:
            match = re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", quote, re.IGNORECASE)
            if match and len(label) > 1:
                names.append(match.group())
        dataset_hints = []
        for name in dict.fromkeys([*names, *(dataset_labels or [])]):
            pattern = r"(?<!\w)" + re.escape(name) + r"(?!\w)"
            match = re.search(pattern, quote, re.IGNORECASE)
            if match and (name in (dataset_labels or []) or re.search(
                rf"(?:\b(?:dataset|corpus|benchmark)\s+{pattern}|{pattern}\s+(?:dataset|corpus|benchmark)\b)", quote, re.IGNORECASE
            )):
                dataset_hints.append(match.group())
        dataset_hints.extend(match.group() for match in re.finditer(r"\b(?:Dataset|Corpus|Benchmark)\s+[A-Z]\b", quote))
        windows.append(ResultWindow(len(windows) + 1, max(1, index - 1), index + 1, quote, metrics, values, tuple(dict.fromkeys(names)), tuple(dict.fromkeys(dataset_hints))))
    return windows


class CandidateChoice(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    window: int = Field(ge=1)
    metric_index: int = Field(ge=1)
    value_index: int = Field(ge=1)
    method: str | None
    model: str | None
    dataset: str


class CandidateChoices(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    results: list[CandidateChoice] = Field(max_length=12)


def resolve_candidate_choices(content: str, context: str, windows: list[ResultWindow]) -> ExtractionAudit:
    payload = json.loads(content)
    if not isinstance(payload, dict) or set(payload) != {"results"} or not isinstance(payload["results"], list) or len(payload["results"]) > 12:
        raise ValueError("invalid candidate response")
    lookup = {window.id: window for window in windows}
    accepted = []
    rejected = []
    for raw in payload["results"]:
        try:
            choice = CandidateChoice.model_validate(raw)
            window = lookup.get(choice.window)
            if window is None or choice.metric_index > len(window.metrics) or choice.value_index > len(window.values):
                raise ValueError("unknown window or candidate index")
            item = ExtractedResult(
                method=choice.method, model=choice.model, dataset=choice.dataset,
                metric=window.metrics[choice.metric_index - 1], value=window.values[choice.value_index - 1],
                evidence_quote=window.quote,
            )
            validate_result_for_context(item, context)
            if item.dataset.casefold() not in {name.casefold() for name in window.dataset_hints}:
                raise ValueError("dataset lacks an explicit role cue or typed ontology label")
            if item.dataset.casefold() in {item.metric.casefold(), (item.method or "").casefold(), (item.model or "").casefold()}:
                raise ValueError("dataset conflicts with another result role")
            if item not in accepted:
                accepted.append(item)
        except (ValueError, ValidationError) as exc:
            rejected.append(RejectedExtraction(raw=raw if isinstance(raw, dict) else {"raw_value": raw}, reason=str(exc)))
    return ExtractionAudit(results=accepted, rejected=rejected)


class CandidateResultExtractor:
    def __init__(self, model: str = "qwen3:4b", *, transport=None) -> None:
        self.model = model
        self.transport = transport

    def extract_with_audit(self, context: str, ontology_labels: list[str] | None = None, dataset_labels: list[str] | None = None) -> ExtractionAudit:
        windows = prepare_result_windows(context, ontology_labels, dataset_labels)
        if not windows:
            return ExtractionAudit(results=[], rejected=[])
        spans = _sentence_spans(context)
        sentence_ids = {i for window in windows for i in range(window.first_sentence, window.last_sentence + 1)}
        source = {i: context[spans[i - 1][0]:spans[i - 1][1]] for i in sorted(sentence_ids)}
        candidates = [{key: value for key, value in asdict(window).items() if key != "quote"} for window in windows]
        # One call per chunk; candidate lists are grounded in exact original text.
        payload = {
            "model": self.model, "stream": False, "think": False,
            "format": CandidateChoices.model_json_schema(),
            "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 1000},
            "messages": [{"role": "system", "content": (
                "Each numbered window references original paper sentences by first and last sentence IDs, with possible metrics, numeric values and name hints. "
                "For each actual experiment observation select window ID and 1-based metric_index and value_index. "
                "Determine explicit model or method and choose an evaluation dataset only from dataset_hints. Skip windows with no dataset_hints. Use null for an absent method or model, "
                "never use the string 'null'; at least one named role and a specific evaluation dataset are required. "
                "Name hints may be incomplete: copy exact labels from the window, including variant names if stated. "
                "Skip values that are not results, incomplete comparisons, prior work and missing datasets. "
                "Do not mistake a model name for a dataset or associate a value with the wrong comparison side. Return JSON only."
            )}, {"role": "user", "content": json.dumps({"sentences": source, "windows": candidates}, ensure_ascii=False)}],
        }
        with httpx.Client(base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"), timeout=240, trust_env=False, transport=self.transport) as client:
            response = client.post("/api/chat", json=payload)
            response.raise_for_status()
            body = response.json()
        if body.get("done") is not True or body.get("done_reason") == "length":
            raise ValueError("incomplete candidate extraction")
        return resolve_candidate_choices(body["message"]["content"], context, windows)
