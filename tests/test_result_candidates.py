import json

import httpx

from app.ontology.result_candidates import (
    CandidateResultExtractor,
    prepare_result_windows,
    resolve_candidate_choices,
)

CONTEXT = "Model A uses Dataset X. The reported accuracy is 91.2%. TABREF27 describes the setup."


def test_candidate_windows_preserve_source_and_exclude_reference_numbers():
    windows = prepare_result_windows(CONTEXT, ["Model A", "Dataset X", "Invented Model"])
    assert len(windows) == 1
    assert windows[0].values == ("91.2%",)
    assert windows[0].metrics == ("accuracy",)
    assert {"Model A", "Dataset X"} <= set(windows[0].names)
    assert "Invented Model" not in windows[0].names
    assert windows[0].quote == CONTEXT.split(" TABREF27")[0]
    assert not prepare_result_windows("TABREF27 provides details. There are 100 participants.")


def test_candidate_indices_resolve_only_exact_local_fields():
    windows = prepare_result_windows(CONTEXT)
    choice = {"window": 1, "metric_index": 1, "value_index": 1, "method": None, "model": "Model A", "dataset": "Dataset X"}
    audit = resolve_candidate_choices(json.dumps({"results": [choice, {**choice, "value_index": 2}, {**choice, "dataset": "Dataset Y"}]}), CONTEXT, windows)
    assert len(audit.results) == 1
    assert audit.results[0].value == "91.2%"
    assert audit.results[0].evidence_quote in CONTEXT
    assert len(audit.rejected) == 2


def test_local_name_is_not_automatically_an_evaluation_dataset():
    context = "Model A achieves accuracy of 91.2%, compared with system B."
    windows = prepare_result_windows(context)
    choice = {"window": 1, "metric_index": 1, "value_index": 1, "method": None, "model": "Model A", "dataset": "B"}
    audit = resolve_candidate_choices(json.dumps({"results": [choice]}), context, windows)
    assert not audit.results
    assert "dataset lacks" in audit.rejected[0].reason


def test_candidate_extractor_sends_unique_source_sentences_and_skips_empty_input():
    calls = []

    def handler(request):
        calls.append(request)
        payload = json.loads(request.content)
        source = json.loads(payload["messages"][1]["content"])
        assert len(source["sentences"]) == 2
        assert "quote" not in source["windows"][0]
        result = {"window": 1, "metric_index": 1, "value_index": 1, "method": None, "model": "Model A", "dataset": "Dataset X"}
        return httpx.Response(200, json={"done": True, "message": {"content": json.dumps({"results": [result]})}})

    extractor = CandidateResultExtractor(transport=httpx.MockTransport(handler))
    assert not extractor.extract_with_audit("No experimental results.").results
    assert extractor.extract_with_audit(CONTEXT).results[0].metric == "accuracy"
    assert len(calls) == 1
