"""Replay whole-answer and claim-level verifiers on identical frozen generations."""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

from app.agent.ollama import (
    LocalAnswer,
    OllamaAnswerSupportVerifier,
    OllamaClaimSupportVerifier,
)
from app.models import SearchResult


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="qwen3:4b")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite verifier comparison: {args.output}")
    source = json.loads(args.input.read_text(encoding="utf-8"))
    if source["metadata"].get("answer_support_mode") != "off":
        raise ValueError("Comparison input must be a frozen generation run with verifier off")
    whole = OllamaAnswerSupportVerifier(args.model)
    claim = OllamaClaimSupportVerifier(args.model)
    cases = []
    for position, row in enumerate(source["cases"], start=1):
        raw_answer = row.get("generated_answer")
        if raw_answer is None:
            cases.append(
                {
                    "question_id": row["question_id"],
                    "question": row["question"],
                    "status": "not_generated_before_verification",
                }
            )
            continue
        answer = LocalAnswer.model_validate(raw_answer)
        if not answer.answerable or not answer.claims:
            cases.append(
                {
                    "question_id": row["question_id"],
                    "question": row["question"],
                    "status": "generation_refused_before_verification",
                }
            )
            continue
        evidence = [
            SearchResult.model_validate(item) for item in row["generation_evidence"]
        ]
        answer_text, citations = answer.validated_answer(evidence)
        if not answer_text:
            raise ValueError(f"Frozen answer is invalid: {row['question_id']}")
        whole_started = time.perf_counter()
        whole_result = whole.verify(row["question"], answer_text, citations)
        whole_elapsed = time.perf_counter() - whole_started
        claim_started = time.perf_counter()
        claim_result = claim.verify(row["question"], answer, evidence)
        claim_elapsed = time.perf_counter() - claim_started
        case = {
            "question_id": row["question_id"],
            "paper_id": row["paper_id"],
            "question": row["question"],
            "expected_kind": row["expected_kind"],
            "references": row["references"],
            "frozen_answer": raw_answer,
            "frozen_answer_text": answer_text,
            "generation_evidence": row["generation_evidence"],
            "whole": whole_result.model_dump(mode="json"),
            "claim": claim_result.model_dump(mode="json"),
            "whole_accepted": whole_result.supported,
            "claim_accepted": claim_result.all_supported,
            "whole_elapsed_seconds": round(whole_elapsed, 3),
            "claim_elapsed_seconds": round(claim_elapsed, 3),
            "elapsed_seconds": round(whole_elapsed + claim_elapsed, 3),
            "automatic_answer_f1_before_verification": row["answer_f1"],
            "automatic_evidence_f1_before_verification": row["evidence_f1"],
        }
        cases.append(case)
        print(
            json.dumps(
                {
                    "case": f"{position}/{len(source['cases'])}",
                    "question_id": row["question_id"],
                    "whole": whole_result.supported,
                    "claim": claim_result.all_supported,
                }
            ),
            flush=True,
        )
    evaluated = [case for case in cases if "whole_accepted" in case]
    refused_before_verification = sum(
        case.get("status") == "generation_refused_before_verification"
        for case in cases
    )
    summary = {
        "frozen_questions": len(source["cases"]),
        "generated_and_verified": len(evaluated),
        "not_generated_before_verification": sum(
            case.get("status") == "not_generated_before_verification" for case in cases
        ),
        "generation_refused_before_verification": refused_before_verification,
        "whole_accepted": sum(case["whole_accepted"] for case in evaluated),
        "claim_accepted": sum(case["claim_accepted"] for case in evaluated),
        "decisions_agree": sum(
            case["whole_accepted"] == case["claim_accepted"] for case in evaluated
        ),
        "claim_more_conservative": sum(
            case["whole_accepted"] and not case["claim_accepted"]
            for case in evaluated
        ),
        "whole_more_conservative": sum(
            not case["whole_accepted"] and case["claim_accepted"]
            for case in evaluated
        ),
        "mean_whole_elapsed_seconds": (
            mean(case["whole_elapsed_seconds"] for case in evaluated)
            if evaluated
            else 0.0
        ),
        "mean_claim_elapsed_seconds": (
            mean(case["claim_elapsed_seconds"] for case in evaluated)
            if evaluated
            else 0.0
        ),
    }
    payload = {
        "metadata": {
            "purpose": "claim_vs_whole_verifier_on_identical_frozen_generations",
            "input": str(args.input),
            "model": args.model,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "manual_correctness_status": "PENDING",
        },
        "summary": summary,
        "cases": cases,
        "limitations": [
            "Verifier decisions are not correctness gold and require manual review.",
            "Cases rejected by the upstream evidence gate have no frozen generation.",
            "This small paper-disjoint pilot must not be interpreted as final test performance.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
