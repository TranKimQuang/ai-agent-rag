"""Score reviewed Result tuples with exact tuple and slot-level P/R/F1."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

from app.ontology.result_extraction import ExtractedResult, validate_result_for_context

FIELDS = ("method", "model", "dataset", "metric", "value")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    return parser.parse_args()


def _text(value: str | None) -> str:
    return re.sub(r"\s+", " ", value or "").strip().casefold()


def _value(value: str) -> str:
    match = re.fullmatch(r"\s*([-+]?\d+(?:\.\d+)?)\s*(%)?\s*", value)
    if match is None:
        return _text(value)
    return f"{Decimal(match.group(1)).normalize()}{match.group(2) or ''}"


def _tuple_key(item: dict) -> tuple[str, ...]:
    return (
        _text(item.get("method")),
        _text(item.get("model")),
        _text(item.get("dataset")),
        _text(item.get("metric")),
        _value(item["value"]),
    )


def _slots(items: list[dict]) -> Counter[tuple[str, str]]:
    slots: Counter[tuple[str, str]] = Counter()
    for item in items:
        for field in FIELDS:
            value = item.get(field)
            if value not in (None, ""):
                normalized = _value(value) if field == "value" else _text(value)
                slots[(field, normalized)] += 1
    return slots


def _metrics(tp: int, predicted: int, gold: int) -> dict[str, float | int]:
    precision = tp / predicted if predicted else (1.0 if not gold else 0.0)
    recall = tp / gold if gold else (1.0 if not predicted else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_positive": tp,
        "predicted": predicted,
        "gold": gold,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def _load_gold(path: Path, contexts: dict[str, str]) -> dict[str, list[dict]]:
    gold: dict[str, list[dict]] = {}
    seen_contexts: set[str] = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row_number, row in enumerate(csv.DictReader(stream), start=2):
            context_id = row.get("context_id", "").strip()
            if context_id not in contexts:
                raise ValueError(f"Unknown context_id on gold row {row_number}: {context_id}")
            flag = row.get("gold_has_result_1_or_0", "").strip()
            if flag not in {"0", "1"}:
                raise ValueError(f"Gold row {row_number} needs gold_has_result_1_or_0")
            seen_contexts.add(context_id)
            gold.setdefault(context_id, [])
            if flag == "0":
                if any(row.get(field, "").strip() for field in FIELDS):
                    raise ValueError(f"No-result gold row {row_number} contains tuple fields")
                continue
            raw = {field: row.get(field, "").strip() or None for field in FIELDS}
            raw["dataset"] = raw["dataset"] or ""
            raw["metric"] = raw["metric"] or ""
            raw["value"] = raw["value"] or ""
            raw["evidence_quote"] = row.get("evidence_quote", "").strip()
            item = ExtractedResult.model_validate(raw)
            validate_result_for_context(item, contexts[context_id])
            gold[context_id].append(item.model_dump(mode="json"))
    missing = sorted(set(contexts) - seen_contexts)
    if missing:
        raise ValueError(f"Gold is incomplete; missing contexts: {missing}")
    return gold


def main() -> None:
    args = parse_args()
    if args.output_json.exists() or args.output_md.exists():
        raise FileExistsError("Refusing to overwrite score outputs")
    prediction_payload = json.loads(args.predictions.read_text(encoding="utf-8"))
    contexts = {
        record["context_id"]: record["context_text"]
        for record in prediction_payload["records"]
    }
    predictions = {
        record["context_id"]: record["results"]
        for record in prediction_payload["records"]
    }
    gold = _load_gold(args.gold, contexts)

    prediction_tuples: Counter[tuple[str, ...]] = Counter()
    gold_tuples: Counter[tuple[str, ...]] = Counter()
    all_predictions: list[dict] = []
    all_gold: list[dict] = []
    per_context: list[dict] = []
    for context_id in contexts:
        predicted_items = predictions[context_id]
        gold_items = gold.get(context_id, [])
        predicted_counter = Counter(_tuple_key(item) for item in predicted_items)
        gold_counter = Counter(_tuple_key(item) for item in gold_items)
        tp = sum((predicted_counter & gold_counter).values())
        per_context.append(
            {
                "context_id": context_id,
                "predicted": len(predicted_items),
                "gold": len(gold_items),
                "true_positive": tp,
                "false_positive": len(predicted_items) - tp,
                "false_negative": len(gold_items) - tp,
            }
        )
        prediction_tuples.update(predicted_counter)
        gold_tuples.update(gold_counter)
        all_predictions.extend(predicted_items)
        all_gold.extend(gold_items)

    tuple_tp = sum((prediction_tuples & gold_tuples).values())
    prediction_slots = _slots(all_predictions)
    gold_slots = _slots(all_gold)
    slot_tp = sum((prediction_slots & gold_slots).values())
    result = {
        "predictions": str(args.predictions),
        "gold": str(args.gold),
        "tuple_exact": _metrics(
            tuple_tp, sum(prediction_tuples.values()), sum(gold_tuples.values())
        ),
        "slot_micro": _metrics(
            slot_tp, sum(prediction_slots.values()), sum(gold_slots.values())
        ),
        "contexts": per_context,
    }
    args.output_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    exact = result["tuple_exact"]
    slot = result["slot_micro"]
    args.output_md.write_text(
        "# Result extraction pilot score\n\n"
        "The frozen reference annotations and predictions were not changed during scoring. "
        "See the gold artifact metadata for reviewer type.\n\n"
        "| Level | Precision | Recall | F1 | TP | Predicted | Gold |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
        f"| Exact tuple | {exact['precision']:.3f} | {exact['recall']:.3f} | "
        f"{exact['f1']:.3f} | {exact['true_positive']} | {exact['predicted']} | "
        f"{exact['gold']} |\n"
        f"| Slot micro | {slot['precision']:.3f} | {slot['recall']:.3f} | "
        f"{slot['f1']:.3f} | {slot['true_positive']} | {slot['predicted']} | "
        f"{slot['gold']} |\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
