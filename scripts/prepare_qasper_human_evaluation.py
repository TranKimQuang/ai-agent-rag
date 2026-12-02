"""Prepare a locked, easy-to-review QASPER human-evaluation packet.

Selection uses only question/reference characteristics, never system predictions.
Papers found in any existing evaluation artifact are excluded to keep the packet
paper-disjoint from prior development, validation, held-out, and final-test work.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from app.evaluation.qasper import build_split, convert_qasper_paper
from app.evaluation.qasper_answers import QasperReference, question_references
from scripts.prepare_qasper_parquet_subset import parquet_row_to_original


@dataclass(frozen=True)
class Candidate:
    question_id: str
    paper_id: str
    question: str
    expected_kind: str
    answer_type: str
    reference_answer: str
    question_words: int
    answer_words: int
    evidence_count: int
    difficulty: str


def collect_used_papers(evaluation_dir: Path, results_dir: Path) -> set[str]:
    used: set[str] = set()
    for path in [*evaluation_dir.rglob("*.json"), *results_dir.glob("*.json")]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            metadata = payload.get("metadata")
            if isinstance(metadata, dict):
                used.update(str(value) for value in metadata.get("paper_ids", []))
            for case in payload.get("cases", []):
                if isinstance(case, dict) and case.get("paper_id"):
                    used.add(str(case["paper_id"]))
    return used


def shortest_reference(references: list[QasperReference]) -> QasperReference:
    return min(
        references,
        key=lambda item: (
            0 if item.answer_type == "boolean" else 1,
            len(item.answer.split()),
            item.answer,
        ),
    )


def classify_answerable(reference: QasperReference, question_words: int) -> str | None:
    answer_words = len(reference.answer.split())
    if (
        reference.answer_type == "boolean"
        and question_words <= 24
        and reference.evidence_chunk_ids
    ):
        return "easy_boolean"
    if (
        reference.answer_type == "extractive"
        and answer_words <= 14
        and question_words <= 24
        and reference.evidence_chunk_ids
    ):
        return "easy_extractive"
    if (
        reference.answer_type == "abstractive"
        and answer_words <= 18
        and question_words <= 22
        and reference.evidence_chunk_ids
    ):
        return "medium_short_abstractive"
    return None


def select_with_paper_cap(
    candidates: list[Candidate],
    *,
    limit: int,
    max_per_paper: int,
) -> list[Candidate]:
    selected: list[Candidate] = []
    counts: Counter[str] = Counter()
    seen_papers: set[str] = set()
    for prefer_new_paper in (True, False):
        for candidate in candidates:
            if candidate in selected or counts[candidate.paper_id] >= max_per_paper:
                continue
            if prefer_new_paper and candidate.paper_id in seen_papers:
                continue
            selected.append(candidate)
            counts[candidate.paper_id] += 1
            seen_papers.add(candidate.paper_id)
            if len(selected) == limit:
                return selected
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluation/qasper_human_evaluation_v1"),
    )
    parser.add_argument("--answerable", type=int, default=35)
    parser.add_argument("--unanswerable", type=int, default=15)
    args = parser.parse_args()

    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Install pyarrow to prepare the QASPER packet") from exc

    rows = pq.read_table(args.input).to_pylist()
    source = dict(parquet_row_to_original(row) for row in rows)
    used_papers = collect_used_papers(Path("evaluation"), Path("results"))
    eligible = {key: value for key, value in source.items() if key not in used_papers}

    answerable_candidates: list[Candidate] = []
    unanswerable_candidates: list[Candidate] = []
    references_by_question: dict[str, list[QasperReference]] = {}

    for paper_id in sorted(eligible):
        paper = eligible[paper_id]
        for qa in paper["qas"]:
            question_id = str(qa["question_id"])
            question = " ".join(str(qa["question"]).split())
            references = question_references(paper_id, paper, qa)
            if not references:
                continue
            references_by_question[question_id] = references
            question_words = len(question.split())
            if all(reference.answer_type == "none" for reference in references):
                if question_words <= 24:
                    unanswerable_candidates.append(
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
                            difficulty="easy_or_medium_unanswerable",
                        )
                    )
                continue
            usable = [ref for ref in references if ref.answer_type != "none"]
            if not usable:
                continue
            reference = shortest_reference(usable)
            difficulty = classify_answerable(reference, question_words)
            if difficulty is None:
                continue
            answerable_candidates.append(
                Candidate(
                    question_id=question_id,
                    paper_id=paper_id,
                    question=question,
                    expected_kind="answerable",
                    answer_type=reference.answer_type,
                    reference_answer=reference.answer,
                    question_words=question_words,
                    answer_words=len(reference.answer.split()),
                    evidence_count=len(reference.evidence_chunk_ids),
                    difficulty=difficulty,
                )
            )

    difficulty_order = {
        "easy_boolean": 0,
        "easy_extractive": 1,
        "medium_short_abstractive": 2,
    }
    answerable_candidates.sort(
        key=lambda item: (
            difficulty_order[item.difficulty],
            item.answer_words,
            item.question_words,
            item.paper_id,
            item.question_id,
        )
    )
    unanswerable_candidates.sort(
        key=lambda item: (
            item.question_words,
            item.paper_id,
            item.question_id,
        )
    )

    selected_answerable = select_with_paper_cap(
        answerable_candidates,
        limit=args.answerable,
        max_per_paper=2,
    )
    selected_unanswerable = select_with_paper_cap(
        unanswerable_candidates,
        limit=args.unanswerable,
        max_per_paper=1,
    )
    if len(selected_answerable) != args.answerable:
        raise ValueError(
            f"Only {len(selected_answerable)} easy answerable questions were available"
        )
    if len(selected_unanswerable) != args.unanswerable:
        raise ValueError(
            f"Only {len(selected_unanswerable)} natural unanswerable questions were available"
        )

    selected = [*selected_answerable, *selected_unanswerable]
    selected_ids = {item.question_id for item in selected_answerable}
    selected_paper_ids = sorted({item.paper_id for item in selected})
    selected_source = {paper_id: eligible[paper_id] for paper_id in selected_paper_ids}

    papers = []
    for paper_id in selected_paper_ids:
        converted = convert_qasper_paper(
            paper_id,
            selected_source[paper_id],
            max_questions=10_000,
        )
        converted.questions[:] = [
            question
            for question in converted.questions
            if str(question["id"]) in selected_ids
        ]
        papers.append(converted)
    dataset = build_split(papers, split="human_evaluation_locked_v1")
    dataset["metadata"].update(
        {
            "selection_note": (
                "Selection uses answer type and text length only; no system prediction "
                "or retrieval result was inspected. All papers are absent from prior "
                "evaluation artifacts."
            ),
            "answerable_questions": len(selected_answerable),
            "natural_unanswerable_questions": len(selected_unanswerable),
        }
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = args.output_dir / "qasper_human_evaluation.json"
    source_path = args.output_dir / "qasper_human_evaluation_source.json"
    manifest_path = args.output_dir / "selection_manifest.json"
    dataset_path.write_text(
        json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    source_path.write_text(
        json.dumps(selected_source, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    difficulty_counts = Counter(item.difficulty for item in selected)
    manifest = {
        "protocol": "qasper_human_evaluation_v1",
        "source": "allenai/qasper train/0000.parquet",
        "source_revision": "refs/convert/parquet",
        "selection_before_prediction": True,
        "excluded_prior_papers": len(used_papers),
        "eligible_papers": len(eligible),
        "selected_papers": len(selected_paper_ids),
        "answerable_questions": len(selected_answerable),
        "natural_unanswerable_questions": len(selected_unanswerable),
        "difficulty_counts": dict(difficulty_counts),
        "selection_rules": {
            "question_words_max": 24,
            "answerable_types": ["boolean", "extractive", "short abstractive"],
            "extractive_answer_words_max": 14,
            "abstractive_answer_words_max": 18,
            "max_answerable_per_paper": 2,
            "max_unanswerable_per_paper": 1,
            "performance_blind": True,
        },
        "selected_cases": [asdict(item) for item in selected],
        "question_ids": [item.question_id for item in selected],
        "paper_ids": selected_paper_ids,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "dataset": str(dataset_path),
                "source_subset": str(source_path),
                "manifest": str(manifest_path),
                "selected_papers": len(selected_paper_ids),
                "answerable": len(selected_answerable),
                "unanswerable": len(selected_unanswerable),
                "difficulty_counts": dict(difficulty_counts),
                "chunks": len(dataset["chunks"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
