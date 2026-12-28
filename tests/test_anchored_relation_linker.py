import json

import httpx

from app.ontology.anchored_relation_linker import (
    AnchoredRelationLinker,
    RelationDecision,
    prepare_observations,
    resolve_observations,
)
from app.ontology.typed_result_candidates import TypedEntity


def entities():
    return [TypedEntity(label="Model A", role="model", sentence=1), TypedEntity(label="Dataset X", role="dataset", sentence=1)]


def test_observation_fixes_metric_to_value_sentence_and_holds_relative_values():
    context = "Model A uses Dataset X and reports BLEU. It achieves 2.5% improvement on F1."
    cards = prepare_observations(context, entities())
    assert [(c.metric, c.value, c.relative_cue) for c in cards] == [("F1", "2.5%", True)]
    choice = RelationDecision(observation_id=1, approach_id=1, dataset_id=2, kind="absolute", condition=None)
    audit, held = resolve_observations(context, entities(), cards, [choice])
    assert not audit.results
    assert held[0]["reason"] == "relative result not representable as absolute metric"


def test_observation_excludes_uncertainty_and_model_identifier_number():
    context = "Model A uses Dataset X. For XLM-7 accuracy reaches 91.2 ± 0.4%."
    cards = prepare_observations(context, entities())
    assert [c.value for c in cards] == ["91.2"]


def test_anchored_linker_maps_approach_type_without_model_selecting_role_field():
    context = "Model A uses Dataset X. The accuracy is 91.2%."

    def handler(request):
        payload = json.loads(request.content)
        data = json.loads(payload["messages"][1]["content"])
        assert data["observations"][0]["metric"] == "accuracy"
        assert data["observations"][0]["value"] == "91.2%"
        content = {"results": [{"observation_id": 1, "approach_id": 1, "dataset_id": 2, "kind": "absolute", "condition": None}]}
        return httpx.Response(200, json={"done": True, "message": {"content": json.dumps(content)}})

    extractor = AnchoredRelationLinker(transport=httpx.MockTransport(handler))
    audit, diagnostics = extractor.link(context, entities())
    assert diagnostics["link_attempted"]
    assert audit.results[0].model == "Model A"
    assert audit.results[0].method is None
    assert audit.results[0].dataset == "Dataset X"


def test_anchored_linker_rejects_wrong_or_unavailable_entity_ids():
    context = "Model A uses Dataset X. The accuracy is 91.2%."
    cards = prepare_observations(context, entities())
    choice = RelationDecision(observation_id=1, approach_id=2, dataset_id=1, kind="absolute", condition=None)
    audit, _ = resolve_observations(context, entities(), cards, [choice])
    assert not audit.results
    assert "unavailable" in audit.rejected[0].reason


def test_alignment_respects_ordered_model_comparison():
    text = "Accuracy on Dataset X changes from 80% to 90% as we go from Model A to Model B."
    items = [TypedEntity(label="Model A", role="model", sentence=1), TypedEntity(label="Model B", role="model", sentence=1), TypedEntity(label="Dataset X", role="dataset", sentence=1)]
    cards = prepare_observations(text, items, source_alignment=True)
    assert [(c.value, c.approach_ids) for c in cards] == [("80%", (1,)), ("90%", (2,))]


def test_alignment_pairs_postfix_and_respectively_datasets():
    text = "Model A obtains F1 of 80 on Dataset X, compared to 90 and 95 for Dataset Y and Dataset Z respectively."
    items = [TypedEntity(label="Model A", role="model", sentence=1)] + [TypedEntity(label=f"Dataset {x}", role="dataset", sentence=1) for x in "XYZ"]
    cards = prepare_observations(text, items, source_alignment=True)
    assert [(c.value, c.dataset_ids) for c in cards] == [("80", (2,)), ("90", (3,)), ("95", (4,))]


def test_alignment_quarantines_prior_comparison_value_and_model():
    text = "We evaluate Model A on Dataset X. Accuracy is 91%, compared with the previously reported accuracy of 80% from Model B."
    items = [*entities(), TypedEntity(label="Model B", role="model", sentence=2)]
    cards = prepare_observations(text, items, source_alignment=True)
    assert cards[0].approach_ids == (1,)
    assert cards[1].prior_cue
    choice = RelationDecision(observation_id=2, approach_id=3, dataset_id=2, kind="absolute", condition=None)
    audit, held = resolve_observations(text, items, cards, [choice])
    assert not audit.results
    assert "prior-work" in held[0]["reason"]
