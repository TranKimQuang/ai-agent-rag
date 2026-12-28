"""Relation-only development pilot with frozen entities and source-labelled controls."""
import argparse
import hashlib
import json
from pathlib import Path

from rdflib import Graph

from app.models import Chunk
from app.ontology.anchored_relation_linker import AnchoredRelationLinker
from app.ontology.multihop_results import validated_result_graph
from app.ontology.result_extraction import ResultExtraction, _sentence_spans
from app.ontology.typed_result_candidates import (
    TypedEntity,
    _present,
    explicit_dataset_hints,
    ground_entities,
)

ROOT = Path(__file__).resolve().parents[1]
TEXTS = ROOT / "evaluation/multihop_graph_quality_pilot_v1/extraction_records.json"
TYPED = ROOT / "evaluation/multihop_typed_candidates_pilot_v2/records.json"
CONTROL = ROOT / "evaluation/result_extraction_pilot_v1/pilot_contexts.json"
OUT = ROOT / "evaluation/multihop_anchored_relation_pilot_v1"

# These inputs deliberately isolate relation linking, not entity recognition.
# Labels and expected relations were read from source before calling the model.
CONTROLS = {
    "1911.02116:s13:p1": {
        "entities": {"XLM-7": "model", "XLM-100": "model", "XNLI": "dataset"},
        "expected": [("XLM-7", "XNLI", "71.8%"), ("XLM-100", "XNLI", "67.7%")],
    },
    "1701.02877:s4:p1": {
        "entities": {"SENNA": "model", "ACE UN": "dataset", "CoNLL Test A": "dataset"},
        "expected": [("SENNA", "ACE UN", "9.35%"), ("SENNA", "CoNLL Test A", "71.48%")],
    },
    "1701.02877:s4:p3": {
        "entities": {"SENNA": "model", "OntoNotes": "dataset", "CoNLL Test A": "dataset", "Test B": "dataset"},
        "expected": [("SENNA", "OntoNotes", "78.04"), ("SENNA", "CoNLL Test A", "92.39"), ("SENNA", "Test B", "86.44")],
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-alignment", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    output = args.output
    output.mkdir(exist_ok=False)
    texts = {r["chunk_id"]: r for r in json.loads(TEXTS.read_text(encoding="utf-8"))}
    old = json.loads(TYPED.read_text(encoding="utf-8"))
    cases = []
    for row in old:
        source = texts[row["chunk_id"]]
        entities, _ = ground_entities([TypedEntity.model_validate(e) for e in row["entities"]], source["text"], explicit_dataset_hints(source["text"]))
        cases.append((row["chunk_id"], source["paper_id"], source["text"], entities, None))
    for row in json.loads(CONTROL.read_text(encoding="utf-8"))["contexts"]:
        cid = row["context_id"]
        if cid not in CONTROLS:
            continue
        text = row["text"]
        entities = []
        for label, role in CONTROLS[cid]["entities"].items():
            sentence = next(i for i, (a, b) in enumerate(_sentence_spans(text), 1) if _present(label, text[a:b]))
            entities.append(TypedEntity(label=label, role=role, sentence=sentence))
        cases.append((cid, row["paper_id"], text, entities, CONTROLS[cid]["expected"]))
    linker = AnchoredRelationLinker()
    records = []
    graph = Graph()
    for cid, paper, context, entities, expected in cases:
        row = {"context_id": cid, "paper_id": paper, "entity_input": "source_labelled_control" if expected else "frozen_development_replay",
               "entities": [e.model_dump() for e in entities], "expected": expected}
        try:
            audit, diagnostics = linker.link(context, entities, source_alignment=args.source_alignment)
            row.update(diagnostics)
            row["accepted"] = [item.model_dump() for item in audit.results]
            row["rejected"] = [item.model_dump() for item in audit.rejected]
            chunk = Chunk(id=cid, document_id=paper, filename="qasper.pdf", page=1, text=context)
            graph += validated_result_graph(chunk, ResultExtraction(results=audit.results), ROOT / "ontology/result_extraction_shapes.ttl")
            row["shacl_conforms"] = True
            if expected:
                actual = {(item.model or item.method, item.dataset, item.value) for item in audit.results}
                row["target_hits"] = len(actual & set(expected))
                row["off_target"] = len(actual - set(expected))
        except Exception as exc:  # noqa: BLE001 - retain failures for each diagnostic
            row["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
        records.append(row)
        (output / "records.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        graph.serialize(output / "structurally_validated_graph.ttl", format="turtle")
        print(f"{cid}: {len(row.get('accepted', []))} absolute, {len(row.get('held_observations', []))} held", flush=True)
    summary = {
        "sources_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (TEXTS, TYPED, CONTROL)},
        "groups": {},
        "source_alignment": args.source_alignment,
        "note": "Relation-only pilot; controls provide source-read entity labels, not independent human gold. Structural validity alone is insufficient.",
    }
    for group in {r["entity_input"] for r in records}:
        subset = [r for r in records if r["entity_input"] == group]
        summary["groups"][group] = {"contexts": len(subset), "cards": sum(len(r.get("cards", [])) for r in subset),
            "accepted": sum(len(r.get("accepted", [])) for r in subset if r.get("shacl_conforms")),
            "held": sum(len(r.get("held_observations", [])) for r in subset), "rejected": sum(len(r.get("rejected", [])) for r in subset),
            "target_hits": sum(r.get("target_hits", 0) for r in subset), "target_total": sum(len(r.get("expected") or []) for r in subset),
            "off_target": sum(r.get("off_target", 0) for r in subset), "errors": sum("error" in r for r in subset)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
