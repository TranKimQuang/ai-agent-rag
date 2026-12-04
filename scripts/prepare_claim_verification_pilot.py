"""Select new paper-disjoint QASPER papers for verifier comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from app.evaluation.qasper import build_split, convert_qasper_paper
from app.evaluation.qasper_answers import question_references
from scripts.prepare_result_extraction_pilot import used_paper_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--papers", type=int, default=8)
    return parser.parse_args()


def _has_natural_unanswerable(paper_id: str, paper: dict) -> bool:
    for qa in paper.get("qas", []):
        references = question_references(paper_id, paper, qa)
        if references and all(reference.answer_type == "none" for reference in references):
            return True
    return False


def main() -> None:
    args = parse_args()
    if args.papers < 2:
        raise ValueError("--papers must be at least 2")
    outputs = (
        args.output_dir / "qasper_claim_verification.json",
        args.output_dir / "source_papers.json",
        args.output_dir / "manifest.json",
    )
    if any(path.exists() for path in outputs):
        raise FileExistsError("Refusing to overwrite locked verifier pilot")
    source = json.loads(args.source.read_text(encoding="utf-8"))
    excluded = used_paper_ids(args.evaluation_root)
    selected = []
    for paper_id in sorted(source):
        if paper_id in excluded:
            continue
        paper = source[paper_id]
        converted = convert_qasper_paper(paper_id, paper, max_questions=2)
        if not converted.questions or not _has_natural_unanswerable(paper_id, paper):
            continue
        selected.append(converted)
        if len(selected) == args.papers:
            break
    if len(selected) != args.papers:
        raise ValueError(f"Only {len(selected)} eligible unused papers were found")

    dataset = build_split(selected, split="claim_verification_pilot_v1_new_papers")
    dataset["metadata"].update(
        {
            "version": "0.1",
            "source_release": "AllenAI official qasper-train-v0.1.json",
            "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
            "selection": (
                "First sorted unused papers with at least one mapped answerable question "
                "and one natural-unanswerable question; no model output used."
            ),
            "excluded_paper_ids": len(excluded),
        }
    )
    selected_ids = [paper.paper_id for paper in selected]
    source_subset = {paper_id: source[paper_id] for paper_id in selected_ids}
    manifest = {
        "protocol": "claim_verification_pilot_v1",
        "paper_disjoint_from_existing_evaluation_json": True,
        "selected_paper_ids": selected_ids,
        "papers": len(selected_ids),
        "answerable_questions_available": len(dataset["questions"]),
        "natural_unanswerable_selection": "one per distinct paper when evaluated",
        "selection_used_model_output": False,
        "whole_and_claim_modes_must_use_identical_question_ids": True,
        "status": "LOCKED_NOT_RUN",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs[0].write_text(
        json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    outputs[1].write_text(
        json.dumps(source_subset, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    outputs[2].write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
