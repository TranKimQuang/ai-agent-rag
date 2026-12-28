"""Matched development diagnostic of entity typing before tuple linking."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from rdflib import RDF, Graph

from app.models import Chunk
from app.ontology.multihop_results import validated_result_graph
from app.ontology.result_extraction import ResultExtraction
from app.ontology.service import DEFAULT_ONTOLOGY_PATH, QA, OntologyService
from app.ontology.typed_result_candidates import TypedCandidateExtractor

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "evaluation/multihop_graph_quality_pilot_v1/extraction_records.json"
OUT = ROOT / "evaluation/multihop_typed_candidates_pilot_v1"

# AI-authored source-reading rubric before execution. Method/model synonyms may be
# ambiguous, so permit either for names used as systems or approaches in context.
RUBRIC = {
    "qasper:1907.08501:s0:p3": {"DQA": ["method", "model"], "QALD": ["method", "model"]},
    "qasper:1910.10408:s14:p4": {"Tok+Enc Rel": ["model"], "En-It": ["evaluation_context"], "length encoding": ["method"]},
    "qasper:1909.06762:s20:p2": {"InCar": ["dataset"], "CamRest": ["dataset"], "Gumbel-Softmax": ["method"]},
    "qasper:1909.13362:s12:p1": {"Base": ["model"], "Dutch": ["dataset"], "Manipuri": ["dataset"], "HMM-SVM": ["method", "model"]},
    "qasper:1901.04899:s0:p0": {"AMIE": ["model", "method"], "Wizard-of-Oz": ["method"], "Recurrent Neural Networks": ["model", "method"]},
    "qasper:1911.03154:s13:p1": {"TN": ["model", "method"], "LE": ["method", "model"]},
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--classify-ids", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    output = args.output
    output.mkdir(exist_ok=False)
    ontology = OntologyService()
    labels = sorted(ontology.vocabulary_labels())
    datasets = sorted({ontology.preferred_label(r) for r in ontology.graph.subjects(RDF.type, QA.Dataset)})
    extractor = TypedCandidateExtractor(classify_ids=args.classify_ids)
    records = []
    graph = Graph()
    sources = json.loads(SOURCE.read_text(encoding="utf-8"))
    for index, source in enumerate(sources, 1):
        cid = source["chunk_id"]
        row = {"chunk_id": cid, "paper_id": source["paper_id"], "rubric": RUBRIC[cid]}
        try:
            audit, diagnostics = extractor.extract_with_audit(source["text"], labels, datasets)
            row.update(diagnostics)
            row["accepted"] = [item.model_dump() for item in audit.results]
            row["rejected"] = [item.model_dump() for item in audit.rejected]
            chunk = Chunk(id=cid, document_id=source["paper_id"], filename="qasper.pdf", page=1, text=source["text"])
            graph += validated_result_graph(chunk, ResultExtraction(results=audit.results), ROOT / "ontology/result_extraction_shapes.ttl")
            row["shacl_conforms"] = True
        except Exception as exc:  # noqa: BLE001 - preserve each pilot case's error
            row["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
        for mode in ("raw_entities", "entities"):
            found = {(e["label"].casefold(), e["role"]) for e in row.get(mode, [])}
            row[f"{mode}_target_hits"] = sum(any((label.casefold(), role) in found for role in roles) for label, roles in RUBRIC[cid].items())
            row[f"{mode}_target_wrong_role"] = sum(any(name == label.casefold() and role not in roles for name, role in found) for label, roles in RUBRIC[cid].items())
        records.append(row)
        (output / "records.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        graph.serialize(output / "structurally_validated_graph.ttl", format="turtle")
        print(f"{index}/{len(sources)}: {row['entities_target_hits']}/{len(RUBRIC[cid])} target roles; {len(row.get('accepted', []))} tuples", flush=True)
    summary = {
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "ontology_sha256": hashlib.sha256(DEFAULT_ONTOLOGY_PATH.read_bytes()).hexdigest(),
        "contexts": len(records), "target_entities": sum(len(r["rubric"]) for r in records),
        "classify_ids": args.classify_ids,
        "raw_target_hits": sum(r["raw_entities_target_hits"] for r in records),
        "raw_target_wrong_role": sum(r["raw_entities_target_wrong_role"] for r in records),
        "grounded_target_hits": sum(r["entities_target_hits"] for r in records),
        "grounded_target_wrong_role": sum(r["entities_target_wrong_role"] for r in records),
        "entities_by_role": dict(Counter(e["role"] for r in records for e in r.get("entities", []))),
        "link_attempts": sum(bool(r.get("link_attempted")) for r in records),
        "accepted_tuples": sum(len(r.get("accepted", [])) for r in records if r.get("shacl_conforms")),
        "rejected_tuples": sum(len(r.get("rejected", [])) for r in records),
        "errors": sum("error" in r for r in records),
        "note": "AI-authored target rubric, not independent labels; structural checks do not establish semantic correctness.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
