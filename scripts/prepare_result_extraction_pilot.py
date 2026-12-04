from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

PAPER_ID = re.compile(r"(?<!\d)\d{4}\.\d{4,5}(?!\d)")
RESULT_SECTION = re.compile(
    r"\b(result|experiment|evaluation|analysis|ablation|performance)\b",
    re.IGNORECASE,
)
METRIC = re.compile(
    r"\b(F1|F-score|accuracy|precision|recall|BLEU|ROUGE|MRR|nDCG|AUC|"
    r"perplexity|MOS|error rate|score)\b",
    re.IGNORECASE,
)
NUMBER = re.compile(r"(?<!\w)[+-]?(?:\d+\.\d+|\d+\s?%)(?!\w)")
DIMENSION = re.compile(
    r"\b(dataset|corpus|benchmark|baseline|model|method|system|network)\b",
    re.IGNORECASE,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select an independent result-rich QASPER pilot without model output"
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--papers", type=int, default=5)
    parser.add_argument("--contexts-per-paper", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    return parser.parse_args()


def used_paper_ids(evaluation_root: Path) -> set[str]:
    used: set[str] = set()
    for path in evaluation_root.rglob("*.json"):
        with path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                used.update(PAPER_ID.findall(line))
    return used


def context_score(section: str, paragraph: str) -> int:
    score = 0
    if RESULT_SECTION.search(section):
        score += 3
    if METRIC.search(paragraph):
        score += 2
    if NUMBER.search(paragraph):
        score += 2
    if DIMENSION.search(paragraph):
        score += 1
    return score


def candidate_contexts(paper_id: str, paper: dict[str, Any]) -> list[dict[str, Any]]:
    contexts: list[dict[str, Any]] = []
    for section_index, section in enumerate(paper.get("full_text", [])):
        section_name = str(section.get("section_name", ""))
        for paragraph_index, paragraph in enumerate(section.get("paragraphs", [])):
            text = str(paragraph).strip()
            score = context_score(section_name, text)
            if score < 7:
                continue
            contexts.append(
                {
                    "context_id": (
                        f"{paper_id}:s{section_index}:p{paragraph_index}"
                    ),
                    "paper_id": paper_id,
                    "title": str(paper.get("title", "")),
                    "section_name": section_name,
                    "section_index": section_index,
                    "paragraph_index": paragraph_index,
                    "selection_score": score,
                    "text": text,
                }
            )
    return sorted(
        contexts,
        key=lambda item: (
            -int(item["selection_score"]),
            int(item["section_index"]),
            int(item["paragraph_index"]),
        ),
    )


def main() -> None:
    args = parse_args()
    for output in (args.output, args.manifest):
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite locked pilot selection: {output}")
    if args.papers <= 0 or args.contexts_per_paper <= 0:
        raise ValueError("papers and contexts-per-paper must be positive")

    source: dict[str, dict[str, Any]] = json.loads(
        args.source.read_text(encoding="utf-8")
    )
    used = used_paper_ids(args.evaluation_root)
    candidates: list[tuple[str, list[dict[str, Any]]]] = []
    for paper_id, paper in source.items():
        if paper_id in used:
            continue
        contexts = candidate_contexts(paper_id, paper)
        if contexts:
            candidates.append((paper_id, contexts))
    candidates.sort(key=lambda item: (-len(item[1]), item[0]))
    selected = candidates[: args.papers]
    if len(selected) != args.papers:
        raise ValueError(
            f"Only {len(selected)} unused result-rich papers available; requested {args.papers}"
        )

    contexts = [
        context
        for _, paper_contexts in selected
        for context in paper_contexts[: args.contexts_per_paper]
    ]
    payload = {
        "metadata": {
            "dataset": "QASPER",
            "source_release": "AllenAI official qasper-train-v0.1.json",
            "source_sha256": sha256(args.source),
            "selection_type": "independent_result_rich_pilot_v1",
            "selection_rule": (
                "Exclude every paper ID mentioned in existing evaluation JSON; rank "
                "remaining papers only by counts of result-rich paragraphs; select "
                "paragraphs from result/experiment/evaluation sections containing a "
                "metric, numeric value and experimental dimension."
            ),
            "selection_bias": (
                "Purposefully result-rich pilot; not representative of general QASPER."
            ),
            "gold_labels_used_for_selection": False,
            "model_outputs_used_for_selection": False,
            "excluded_paper_ids": len(used),
            "selected_paper_ids": [paper_id for paper_id, _ in selected],
            "selected_contexts": len(contexts),
        },
        "contexts": contexts,
    }
    manifest = {
        **payload["metadata"],
        "output_file": args.output.as_posix(),
        "context_ids": [context["context_id"] for context in contexts],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "selected_papers": manifest["selected_paper_ids"],
                "contexts": len(contexts),
                "excluded_paper_ids": len(used),
            }
        )
    )


if __name__ == "__main__":
    main()
