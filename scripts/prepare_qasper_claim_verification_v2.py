"""Prepare a paper-disjoint, performance-blind claim-verification packet.

The packet deliberately balances answer types so that claim-level verification
is not evaluated only on trivial yes/no answers. Selection inspects QASPER
questions and references, never retrieval results or model predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from app.evaluation.qasper import build_split, convert_qasper_paper
from app.evaluation.qasper_answers import question_references
from scripts.prepare_qasper_human_evaluation import (
    Candidate,
    collect_used_papers,
    shortest_reference,
)
from scripts.prepare_qasper_parquet_subset import parquet_row_to_original

_QUESTION_START = re.compile(
    r"^(what|which|who|whom|whose|when|where|why|how|is|are|was|were|do|does|did|"
    r"can|could|will|would|has|have|had)\b",
    re.IGNORECASE,
)


def is_natural_question(question: str) -> bool:
    words = re.findall(r"[A-Za-z]+", question)
    return len(words) >= 3 and bool(_QUESTION_START.search(question.strip()))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def take_candidates(
    candidates: list[Candidate],
    *,
    limit: int,
    selected_ids: set[str],
    paper_counts: Counter[str],
    max_per_paper: int = 2,
) -> list[Candidate]:
    chosen: list[Candidate] = []
    for prefer_new_paper in (True, False):
        for candidate in candidates:
            if candidate.question_id in selected_ids:
                continue
            if paper_counts[candidate.paper_id] >= max_per_paper:
                continue
            if prefer_new_paper and paper_counts[candidate.paper_id] > 0:
                continue
            chosen.append(candidate)
            selected_ids.add(candidate.question_id)
            paper_counts[candidate.paper_id] += 1
            if len(chosen) == limit:
                return chosen
    raise ValueError(f"Only {len(chosen)} of {limit} requested candidates available")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluation/qasper_claim_verification_independent_v2"),
    )
    parser.add_argument("--boolean", type=int, default=4)
    parser.add_argument("--extractive", type=int, default=5)
    parser.add_argument("--abstractive", type=int, default=5)
    parser.add_argument("--unanswerable", type=int, default=6)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite locked packet: {args.output_dir}")

    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Install pyarrow to prepare the QASPER packet") from exc

    rows = pq.read_table(args.input).to_pylist()
    source = dict(parquet_row_to_original(row) for row in rows)
    used_papers = collect_used_papers(Path("evaluation"), Path("results"))
    eligible = {paper_id: paper for paper_id, paper in source.items() if paper_id not in used_papers}

    groups: dict[str, list[Candidate]] = {
        "boolean": [],
        "extractive": [],
        "abstractive": [],
        "unanswerable": [],
    }
    for paper_id in sorted(eligible):
        paper = eligible[paper_id]
        for qa in paper["qas"]:
            question_id = str(qa["question_id"])
            question = " ".join(str(qa["question"]).split())
            question_words = len(question.split())
            if question_words > 26:
                continue
            references = question_references(paper_id, paper, qa)
            if not references:
                continue
            if all(reference.answer_type == "none" for reference in references):
                if not is_natural_question(question):
                    continue
                groups["unanswerable"].append(
                    Candidate(
                        question_id=question_id,
                        paper_id=paper_id,
                        question=question,
                        expected_kind="unanswerable",
                        answer_type="none",
                        reference_answer="Unanswerable",
                        question_words=question_words,
                        answer_words=1,
                        evidence_count=0,
                        difficulty="natural_unanswerable",
                    )
                )
                continue
            usable = [reference for reference in references if reference.answer_type != "none"]
            if not usable:
                continue
            reference = shortest_reference(usable)
            if reference.answer_type == "abstractive":
                multi_claim_references = [
                    item
                    for item in usable
                    if item.answer_type == "abstractive"
                    and 8 <= len(item.answer.split()) <= 35
                    and item.evidence_chunk_ids
                ]
                if not multi_claim_references:
                    continue
                reference = min(
                    multi_claim_references,
                    key=lambda item: (len(item.answer.split()), item.answer),
                )
            answer_words = len(reference.answer.split())
            if not reference.evidence_chunk_ids:
                continue
            if reference.answer_type == "boolean":
                group = "boolean"
                max_answer_words = 2
            elif reference.answer_type == "extractive":
                group = "extractive"
                max_answer_words = 18
            elif reference.answer_type == "abstractive":
                group = "abstractive"
                max_answer_words = 35
            else:
                continue
            if answer_words > max_answer_words:
                continue
            groups[group].append(
                Candidate(
                    question_id=question_id,
                    paper_id=paper_id,
                    question=question,
                    expected_kind="answerable",
                    answer_type=reference.answer_type,
                    reference_answer=reference.answer,
                    question_words=question_words,
                    answer_words=answer_words,
                    evidence_count=len(reference.evidence_chunk_ids),
                    difficulty=f"balanced_{group}",
                )
            )

    for candidates in groups.values():
        candidates.sort(
            key=lambda item: (
                item.answer_words,
                item.question_words,
                item.paper_id,
                item.question_id,
            )
        )

    selected_ids: set[str] = set()
    paper_counts: Counter[str] = Counter()
    requested = {
        "boolean": args.boolean,
        "extractive": args.extractive,
        "abstractive": args.abstractive,
        "unanswerable": args.unanswerable,
    }
    selected_by_group = {
        group: take_candidates(
            groups[group],
            limit=limit,
            selected_ids=selected_ids,
            paper_counts=paper_counts,
        )
        for group, limit in requested.items()
    }
    selected = [
        *selected_by_group["boolean"],
        *selected_by_group["extractive"],
        *selected_by_group["abstractive"],
        *selected_by_group["unanswerable"],
    ]
    answerable_ids = {
        item.question_id for item in selected if item.expected_kind == "answerable"
    }
    selected_paper_ids = sorted({item.paper_id for item in selected})

    # Keep only the locked questions in the source subset. This guarantees that
    # the evaluation runner cannot silently choose a different unanswerable item.
    selected_source: dict[str, dict[str, object]] = {}
    for paper_id in selected_paper_ids:
        paper = json.loads(json.dumps(eligible[paper_id]))
        paper["qas"] = [
            qa for qa in paper["qas"] if str(qa["question_id"]) in selected_ids
        ]
        selected_source[paper_id] = paper

    converted_papers = []
    for paper_id in selected_paper_ids:
        converted = convert_qasper_paper(
            paper_id,
            selected_source[paper_id],
            max_questions=10_000,
        )
        converted.questions[:] = [
            question
            for question in converted.questions
            if str(question["id"]) in answerable_ids
        ]
        converted_papers.append(converted)
    dataset = build_split(converted_papers, split="claim_verification_independent_v2")
    dataset["metadata"].update(
        {
            "selection_before_prediction": True,
            "selection_note": (
                "Paper-disjoint, performance-blind selection balanced by QASPER "
                "reference answer type; no retrieval or model output inspected."
            ),
            "answerable_questions": len(answerable_ids),
            "natural_unanswerable_questions": args.unanswerable,
        }
    )

    args.output_dir.mkdir(parents=True)
    dataset_path = args.output_dir / "qasper_claim_verification.json"
    source_path = args.output_dir / "source_papers.json"
    manifest_path = args.output_dir / "manifest.json"
    dataset_path.write_text(
        json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    source_path.write_text(
        json.dumps(selected_source, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "protocol": "qasper_claim_verification_independent_v2",
        "status": "LOCKED_BEFORE_MODEL_RUN",
        "source": "allenai/qasper qasper-train.parquet",
        "source_revision": "f3dbb74251046935841b0e3e184b8acac6e2d2a3",
        "source_sha256": sha256(args.input),
        "selection_before_prediction": True,
        "excluded_prior_papers": len(used_papers),
        "eligible_papers": len(eligible),
        "selected_papers": len(selected_paper_ids),
        "selected_questions": len(selected),
        "answer_type_counts": requested,
        "selection_rules": {
            "paper_disjoint_from_all_existing_evaluation_json": True,
            "question_words_max": 26,
            "extractive_answer_words_max": 18,
            "abstractive_answer_words_range": [8, 35],
            "natural_unanswerable_requires_question_form": True,
            "evidence_required_for_answerable": True,
            "max_questions_per_paper": 2,
            "performance_blind": True,
        },
        "selected_cases": [asdict(item) for item in selected],
        "question_ids": [item.question_id for item in selected],
        "paper_ids": selected_paper_ids,
        "artifacts": {
            dataset_path.name: sha256(dataset_path),
            source_path.name: sha256(source_path),
        },
        "comparison_policy": (
            "Freeze generation with support verification off, then replay whole-answer "
            "and claim-level verifiers on identical answers and evidence."
        ),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "dataset": str(dataset_path),
                "source_subset": str(source_path),
                "manifest": str(manifest_path),
                "papers": len(selected_paper_ids),
                "questions": len(selected),
                "answer_types": requested,
                "chunks": len(dataset["chunks"]),
                "source_sha256": manifest["source_sha256"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
