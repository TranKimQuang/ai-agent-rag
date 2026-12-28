import json

import httpx
import pytest
from pyshacl import validate
from rdflib import Literal

from app.ontology.result_extraction import (
    QA,
    ExtractedResult,
    OllamaResultExtractor,
    ResultExtraction,
    expand_result_evidence,
    extraction_graph,
    load_shapes,
    normalize_result_fields,
    parse_extraction_with_audit,
    parse_sentence_extraction,
)

CONTEXT = "Model A obtains 91.2% accuracy on Dataset X."


def test_sentence_extraction_uses_original_span_and_rejects_invalid_ranges() -> None:
    context = "Model A is evaluated on Dataset X.\nThe accuracy is 91.2%. A separate observation follows."
    item = {"method": None, "model": "Model A", "dataset": "Dataset X", "metric": "accuracy", "value": "91.2%", "first_sentence": 1, "last_sentence": 2}
    audit = parse_sentence_extraction(json.dumps({"results": [item, {**item, "last_sentence": 8}, {**item, "first_sentence": 2}, {**item, "value": "99%"}]}), context)
    assert len(audit.results) == 2
    assert audit.results[0].evidence_quote == context[:context.index(" A separate")]
    assert audit.results[1].evidence_quote == audit.results[0].evidence_quote
    assert len(audit.rejected) == 2


def test_sentence_extractor_requests_numbered_source_and_returns_exact_quote() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        properties = payload["format"]["$defs"]["ExtractedResult"]["properties"]
        assert "evidence_quote" not in properties
        assert payload["messages"][1]["content"] == f"[1] {CONTEXT}"
        content = json.dumps({"results": [{"method": None, "model": "Model A", "dataset": "Dataset X", "metric": "accuracy", "value": "91.2%", "first_sentence": 1, "last_sentence": 1}]})
        return httpx.Response(200, json={"done": True, "done_reason": "stop", "message": {"content": content}})

    extractor = OllamaResultExtractor(transport=httpx.MockTransport(handler), sentence_evidence=True)
    assert extractor.extract(CONTEXT).results[0].evidence_quote == CONTEXT


def test_extraction_requires_exact_local_evidence() -> None:
    extraction = ResultExtraction(
        results=[
            ExtractedResult(
                model="Model A",
                dataset="Dataset X",
                metric="accuracy",
                value="91.2%",
                evidence_quote=CONTEXT,
            )
        ]
    )
    assert extraction.validated_for_context(CONTEXT) is extraction
    extraction.results[0].evidence_quote = "Model A gets 91.2%."
    with pytest.raises(ValueError, match="exact substring"):
        extraction.validated_for_context(CONTEXT)


def test_extractor_rejects_invented_quote_then_retries() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        quote = "Invented quote with 91.2%" if calls == 1 else CONTEXT
        content = json.dumps(
            {
                "results": [
                    {
                        "method": None,
                        "model": "Model A",
                        "dataset": "Dataset X",
                        "metric": "accuracy",
                        "value": "91.2%",
                        "evidence_quote": quote,
                    }
                ]
            }
        )
        return httpx.Response(
            200,
            json={"done": True, "done_reason": "stop", "message": {"content": content}},
        )

    extractor = OllamaResultExtractor(transport=httpx.MockTransport(handler))
    result = extractor.extract(CONTEXT)
    assert calls == 2
    assert result.results[0].model == "Model A"


def test_result_graph_conforms_to_shapes() -> None:
    record = {"paper_id": "paper-1", "context_id": "paper-1:s1:p1", "text": CONTEXT}
    extraction = ResultExtraction(
        results=[
            ExtractedResult(
                model="Model A",
                dataset="Dataset X",
                metric="accuracy",
                value="91.2%",
                evidence_quote=CONTEXT,
            )
        ]
    )
    graph = extraction_graph(record, extraction)
    conforms, _, report = validate(
        graph,
        shacl_graph=load_shapes("ontology/result_extraction_shapes.ttl"),
        inference="rdfs",
    )
    assert conforms, report

    result = next(graph.subjects(predicate=QA.metricValue))
    graph.set((result, QA.metricValue, Literal("not-a-number")))
    conforms, _, _ = validate(
        graph,
        shacl_graph=load_shapes("ontology/result_extraction_shapes.ttl"),
        inference="rdfs",
    )
    assert not conforms


def test_audit_rejects_placeholder_and_numeric_dataset_but_keeps_valid_item() -> None:
    content = json.dumps(
        {
            "results": [
                {
                    "method": None,
                    "model": "Model A",
                    "dataset": "Dataset X",
                    "metric": "accuracy",
                    "value": "91.2%",
                    "evidence_quote": CONTEXT,
                },
                {
                    "method": None,
                    "model": "BIBREF1",
                    "dataset": "100K",
                    "metric": "accuracy",
                    "value": "91.2%",
                    "evidence_quote": "BIBREF1 on 100K has accuracy 91.2%.",
                },
            ]
        }
    )
    audit = parse_extraction_with_audit(
        content, CONTEXT + " BIBREF1 on 100K has accuracy 91.2%."
    )
    assert len(audit.results) == 1
    assert len(audit.rejected) == 1
    assert "placeholder" in audit.rejected[0].reason


def test_audit_rejects_result_reported_by_cited_prior_work() -> None:
    quote = (
        "BIBREF24 also report 78.20 F1 with a model trained with Clark clusters "
        "induced using the Huge German Corpus (HGC)."
    )
    content = json.dumps(
        {
            "results": [
                {
                    "method": "Clark clusters induced",
                    "model": None,
                    "dataset": "Huge German Corpus (HGC)",
                    "metric": "F1",
                    "value": "78.20",
                    "evidence_quote": quote,
                }
            ]
        }
    )
    audit = parse_extraction_with_audit(content, quote)
    assert not audit.results
    assert "prior-work" in audit.rejected[0].reason


def test_evidence_expands_to_shortest_three_sentence_span() -> None:
    context = (
        "We evaluate Model A on Dataset X. "
        "All settings keep the same parameter count. "
        "The accuracy reaches 91.2%."
    )
    item = ExtractedResult(
        model="Model A",
        dataset="Dataset X",
        metric="accuracy",
        value="91.2%",
        evidence_quote="The accuracy reaches 91.2%.",
    )
    expanded = expand_result_evidence(item, context)
    assert expanded.evidence_quote == context
    assert ResultExtraction(results=[expanded]).validated_for_context(context)


def test_evidence_does_not_expand_beyond_three_sentences() -> None:
    context = (
        "We evaluate Model A on Dataset X. One filler sentence. "
        "Another filler sentence. A third filler sentence. "
        "The accuracy reaches 91.2%."
    )
    item = ExtractedResult(
        model="Model A",
        dataset="Dataset X",
        metric="accuracy",
        value="91.2%",
        evidence_quote="The accuracy reaches 91.2%.",
    )
    expanded = expand_result_evidence(item, context)
    assert expanded.evidence_quote == item.evidence_quote


def test_audit_rejects_prefixed_cited_result_after_expansion() -> None:
    context = (
        "In particular, BIBREF58 has reported improving F1 by around 6% "
        "through adaptation from the CoNLL to the ACE dataset."
    )
    content = json.dumps(
        {
            "results": [
                {
                    "method": "adaptation from the CoNLL to the ACE dataset",
                    "model": None,
                    "dataset": "ACE",
                    "metric": "F1",
                    "value": "6%",
                    "evidence_quote": "improving F1 by around 6%",
                }
            ]
        }
    )
    audit = parse_extraction_with_audit(content, context)
    assert not audit.results
    assert "prior-work" in audit.rejected[0].reason


def test_audit_rejects_threshold_as_accuracy_value() -> None:
    context = (
        "We use Logistic regression and unigrams on a test dataset of 5K tweets. "
        "We choose an optimal threshold value of 0.5 for our experiment. "
        "Figure 2 shows the variation of accuracy with the subjectivity threshold."
    )
    content = json.dumps(
        {
            "results": [
                {
                    "method": "Logistic regression",
                    "model": "unigrams",
                    "dataset": "5K tweets",
                    "metric": "accuracy",
                    "value": "0.5",
                    "evidence_quote": (
                        "We choose an optimal threshold value of 0.5 for our experiment."
                    ),
                }
            ]
        }
    )
    audit = parse_extraction_with_audit(content, context)
    assert not audit.results
    assert "hyperparameter" in audit.rejected[0].reason


def test_normalizer_separates_evaluation_dataset_from_metric() -> None:
    item = ExtractedResult(
        method="XLM-100 models",
        model="XLM-100",
        dataset="Wikipedia data",
        metric="XNLI average accuracy",
        value="2.8%",
        evidence_quote=(
            "We train XLM-100 models on Wikipedia data. "
            "We observe a 2.8% increase in XNLI average accuracy."
        ),
    )
    normalized = normalize_result_fields(item)
    assert normalized.method is None
    assert normalized.dataset == "XNLI"
    assert normalized.metric == "average accuracy"


def test_normalizer_recovers_explicit_feature_addition_method() -> None:
    item = ExtractedResult(
        method=None,
        model="best model",
        dataset="CoNLL 2003",
        metric="F1 score",
        value="91.36",
        evidence_quote=(
            "The best F1 score (91.36) is obtained by adding trigrams and "
            "character n-gram features to the best model (91.18)."
        ),
    )
    normalized = normalize_result_fields(item)
    assert normalized.method == "adding trigrams and character n-gram features"


def test_experimental_schema_requests_both_role_keys_without_changing_default() -> None:
    schemas = []

    def handler(request: httpx.Request) -> httpx.Response:
        schemas.append(json.loads(request.content)["format"]["$defs"]["ExtractedResult"])
        return httpx.Response(200, json={"done": True, "done_reason": "stop", "message": {"content": '{"results": []}'}})

    transport = httpx.MockTransport(handler)
    OllamaResultExtractor(transport=transport).extract(CONTEXT)
    OllamaResultExtractor(transport=transport, require_role_fields=True).extract(CONTEXT)
    assert "method" not in schemas[0]["required"]
    assert {"method", "model"} <= set(schemas[1]["required"])
