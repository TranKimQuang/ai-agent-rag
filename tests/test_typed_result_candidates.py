import json

import httpx

from app.ontology.typed_result_candidates import (
    TypedCandidateExtractor,
    TypedEntity,
    entity_candidates,
    ground_entities,
)

CONTEXT = "Model A uses Dataset X. The reported accuracy is 91.2%."


def test_ground_entities_rejects_unsubstantiated_dataset_and_wrong_sentence():
    context = "BERT outperforms baseline A. Dataset X is used."
    items = [TypedEntity(label="BERT", role="dataset", sentence=1), TypedEntity(label="Dataset X", role="dataset", sentence=1), TypedEntity(label="Dataset X", role="dataset", sentence=2)]
    accepted, rejected = ground_entities(items, context, {"Dataset X"})
    assert len(accepted) == 1
    assert accepted[0].label == "Dataset X"
    assert len(rejected) == 2


def test_two_stage_linking_blocks_entity_id_with_wrong_type():
    calls = []

    def handler(request):
        payload = json.loads(request.content)
        calls.append(payload)
        if len(calls) == 1:
            content = {"entities": [{"label": "Model A", "role": "model", "sentence": 1}, {"label": "Dataset X", "role": "dataset", "sentence": 1}]}
        else:
            correct = {"window": 1, "metric_index": 1, "value_index": 1, "method_id": None, "model_id": 1, "dataset_id": 2}
            content = {"results": [correct, {**correct, "model_id": 2, "dataset_id": 1}]}
        return httpx.Response(200, json={"done": True, "message": {"content": json.dumps(content)}})

    extractor = TypedCandidateExtractor(transport=httpx.MockTransport(handler))
    audit, diagnostics = extractor.extract_with_audit(CONTEXT)
    assert len(calls) == 2 and diagnostics["link_attempted"]
    assert audit.results[0].model == "Model A"
    assert audit.results[0].dataset == "Dataset X"
    assert len(audit.rejected) == 1
    assert "wrong role" in audit.rejected[0].reason


def test_two_stage_skips_linking_without_supported_dataset():
    calls = []

    def handler(request):
        calls.append(request)
        content = {"entities": [{"label": "BERT", "role": "model", "sentence": 1}]}
        return httpx.Response(200, json={"done": True, "message": {"content": json.dumps(content)}})

    extractor = TypedCandidateExtractor(transport=httpx.MockTransport(handler))
    audit, diagnostics = extractor.extract_with_audit("BERT obtains 91.2% accuracy.")
    assert len(calls) == 1
    assert not diagnostics["link_attempted"]
    assert not audit.results


def test_candidate_id_classification_uses_exact_source_labels():
    context = "BERT uses Gumbel-Softmax. InCar dataset is evaluated."
    candidates = entity_candidates(context, [], {"InCar"})
    wanted = {item["label"]: item["id"] for item in candidates}
    assert {"BERT", "Gumbel-Softmax", "InCar"} <= set(wanted)

    def handler(request):
        body = json.loads(request.content)
        sent = json.loads(body["messages"][1]["content"])["candidates"]
        assert sent == candidates
        content = {"entities": [{"id": wanted["BERT"], "role": "model"}, {"id": wanted["InCar"], "role": "dataset"}]}
        return httpx.Response(200, json={"done": True, "message": {"content": json.dumps(content)}})

    extractor = TypedCandidateExtractor(transport=httpx.MockTransport(handler), classify_ids=True)
    _, diagnostics = extractor.extract_with_audit(context)
    assert {item["label"] for item in diagnostics["entities"]} == {"BERT", "InCar"}


def test_linking_rejects_metric_from_previous_sentence_when_value_names_another():
    context = "Model A uses Dataset X and reports BLEU. The F1 achieves 91.2%."
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            content = {"entities": [{"label": "Model A", "role": "model", "sentence": 1}, {"label": "Dataset X", "role": "dataset", "sentence": 1}]}
        else:
            content = {"results": [{"window": 1, "metric_index": 1, "value_index": 1, "method_id": None, "model_id": 1, "dataset_id": 2}]}
        return httpx.Response(200, json={"done": True, "message": {"content": json.dumps(content)}})

    extractor = TypedCandidateExtractor(transport=httpx.MockTransport(handler))
    audit, _ = extractor.extract_with_audit(context)
    assert not audit.results
    assert "explicit metric" in audit.rejected[0].reason
