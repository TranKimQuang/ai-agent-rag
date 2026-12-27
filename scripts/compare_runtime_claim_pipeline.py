"""Compare whole-answer verification with the runtime claim pipeline.

Unlike the raw claim-verifier replay, this script includes the exact-match and
multilingual-NLI fast paths used by the application before it calls Ollama.
Frozen answers and evidence are never regenerated.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, median

from app.agent.ollama import (
    ClaimSupportReport,
    LocalAnswer,
    OllamaAnswerSupportVerifier,
    RoutedOllamaClaimSupportVerifier,
    infer_question_intent,
)
from app.agent.service import DocumentQuestionAgent
from app.models import SearchResult
from app.ontology.nli import SentenceTransformerNliScorer
from app.rag.retriever import InMemoryHybridRetriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--whole-model", default="qwen3:4b")
    parser.add_argument("--simple-claim-model", default="qwen3:4b")
    parser.add_argument("--complex-claim-model", default="qwen3:8b")
    parser.add_argument(
        "--nli-model", default="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
    )
    parser.add_argument("--nli-threshold", type=float, default=0.98)
    return parser.parse_args()


def runtime_claim_verification(
    agent: DocumentQuestionAgent,
    question: str,
    answer: LocalAnswer,
    evidence: list[SearchResult],
) -> tuple[bool, LocalAnswer | None, ClaimSupportReport, dict[str, object]]:
    original_claim_count = len(answer.claims)
    verbatim = agent._verbatim_claim_verdicts(answer, evidence)
    pending = [
        index
        for index in range(1, len(answer.claims) + 1)
        if index not in verbatim
    ]
    nli = agent._claim_entailment_verdicts(answer, evidence, pending) if pending else {}
    pending = [index for index in pending if index not in nli]
    fast = {**verbatim, **nli}
    llm_verdicts = []
    if pending:
        pending_answer = answer.model_copy(
            update={"claims": [answer.claims[index - 1] for index in pending]}
        )
        pending_report = agent.claim_support_verifier.verify(
            question,
            pending_answer,
            evidence,
        )
        for verdict in pending_report.verdicts:
            if not 1 <= verdict.claim_index <= len(pending):
                raise ValueError("Verifier returned an invalid partial claim index")
            llm_verdicts.append(
                verdict.model_copy(
                    update={"claim_index": pending[verdict.claim_index - 1]}
                )
            )
    report = ClaimSupportReport(
        verdicts=sorted(
            [*fast.values(), *llm_verdicts],
            key=lambda item: item.claim_index,
        )
    )
    repaired = False
    if (
        not report.all_supported
        and not any(item.supported for item in report.verdicts)
        and not infer_question_intent(question).requires_reason
    ):
        repaired_answer = agent._repair_claims_to_cited_evidence(
            answer,
            evidence,
            report,
        )
        if repaired_answer is not None:
            repaired_report = agent.claim_support_verifier.verify(
                question,
                repaired_answer,
                evidence,
            )
            report = repaired_report
            if repaired_report.all_supported:
                answer = repaired_answer
                repaired = True

    filtered = None
    if not report.all_supported:
        filtered = agent._keep_supported_claims(answer, report)
        if filtered is not None:
            answer = filtered
            report = ClaimSupportReport(
                verdicts=[item for item in report.verdicts if item.supported]
            )
    accepted = report.all_supported
    details = {
        "verbatim_fast_path": len(verbatim),
        "nli_fast_path": len(nli),
        "llm_verified": len(llm_verdicts),
        "repair_accepted": repaired,
        "claims_before": original_claim_count,
        "claims_after": len(answer.claims) if accepted else 0,
        "filtered_claims": filtered is not None,
    }
    return accepted, answer if accepted else None, report, details


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite comparison: {args.output}")
    source = json.loads(args.input.read_text(encoding="utf-8"))
    if source["metadata"].get("answer_support_mode") != "off":
        raise ValueError("Input generations must be frozen with verification off")

    whole = OllamaAnswerSupportVerifier(args.whole_model)
    claim = RoutedOllamaClaimSupportVerifier(
        args.simple_claim_model,
        args.complex_claim_model,
    )
    nli = SentenceTransformerNliScorer(
        args.nli_model,
        device="cpu",
        label_names=("entailment", "neutral", "contradiction"),
        cache_folder=str(Path("output/model-cache/hub").resolve()),
    )
    agent = DocumentQuestionAgent(
        InMemoryHybridRetriever(),
        claim_support_verifier=claim,
        claim_entailment_scorer=nli,
        claim_entailment_threshold=args.nli_threshold,
    )

    cases = []
    for position, row in enumerate(source["cases"], start=1):
        raw_answer = row.get("generated_answer")
        if raw_answer is None:
            cases.append(
                {
                    "question_id": row["question_id"],
                    "status": "generation_error_before_verification",
                }
            )
            continue
        answer = LocalAnswer.model_validate(raw_answer)
        if not answer.answerable or not answer.claims:
            cases.append(
                {
                    "question_id": row["question_id"],
                    "status": "generation_refused_before_verification",
                }
            )
            continue
        evidence = [
            SearchResult.model_validate(item) for item in row["generation_evidence"]
        ]
        answer_text, citations = answer.validated_answer(evidence)

        whole_started = time.perf_counter()
        whole_result = whole.verify(row["question"], answer_text, citations)
        whole_seconds = time.perf_counter() - whole_started
        claim_started = time.perf_counter()
        claim_accepted, filtered_answer, claim_report, details = (
            runtime_claim_verification(agent, row["question"], answer, evidence)
        )
        claim_seconds = time.perf_counter() - claim_started
        cases.append(
            {
                "question_id": row["question_id"],
                "paper_id": row["paper_id"],
                "question": row["question"],
                "expected_kind": row["expected_kind"],
                "references": row["references"],
                "frozen_answer": raw_answer,
                "frozen_answer_text": answer_text,
                "generation_evidence": row["generation_evidence"],
                "automatic_answer_f1_before_verification": row["answer_f1"],
                "automatic_evidence_f1_before_verification": row["evidence_f1"],
                "whole": whole_result.model_dump(mode="json"),
                "whole_accepted": whole_result.supported,
                "whole_elapsed_seconds": round(whole_seconds, 3),
                "claim": claim_report.model_dump(mode="json"),
                "claim_accepted": claim_accepted,
                "claim_answer_after_filtering": (
                    filtered_answer.model_dump(mode="json")
                    if filtered_answer is not None
                    else None
                ),
                "claim_pipeline": details,
                "claim_elapsed_seconds": round(claim_seconds, 3),
            }
        )
        print(
            json.dumps(
                {
                    "case": f"{position}/{len(source['cases'])}",
                    "question_id": row["question_id"],
                    "whole": whole_result.supported,
                    "claim": claim_accepted,
                    "fast": details["verbatim_fast_path"]
                    + details["nli_fast_path"],
                    "llm": details["llm_verified"],
                }
            ),
            flush=True,
        )

    evaluated = [case for case in cases if "whole_accepted" in case]
    whole_times = [case["whole_elapsed_seconds"] for case in evaluated]
    claim_times = [case["claim_elapsed_seconds"] for case in evaluated]
    summary = {
        "frozen_questions": len(source["cases"]),
        "generated_and_verified": len(evaluated),
        "generation_refused_before_verification": sum(
            case.get("status") == "generation_refused_before_verification"
            for case in cases
        ),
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
        "verbatim_fast_path_claims": sum(
            case["claim_pipeline"]["verbatim_fast_path"] for case in evaluated
        ),
        "nli_fast_path_claims": sum(
            case["claim_pipeline"]["nli_fast_path"] for case in evaluated
        ),
        "llm_verified_claims": sum(
            case["claim_pipeline"]["llm_verified"] for case in evaluated
        ),
        "mean_whole_elapsed_seconds": mean(whole_times),
        "median_whole_elapsed_seconds": median(whole_times),
        "mean_claim_elapsed_seconds": mean(claim_times),
        "median_claim_elapsed_seconds": median(claim_times),
    }
    payload = {
        "metadata": {
            "protocol": "whole_vs_runtime_claim_pipeline_v2",
            "input": str(args.input),
            "created_at_utc": datetime.now(UTC).isoformat(),
            "whole_model": args.whole_model,
            "simple_claim_model": args.simple_claim_model,
            "complex_claim_model": args.complex_claim_model,
            "nli_model": args.nli_model,
            "nli_threshold": args.nli_threshold,
            "manual_correctness_status": "PENDING",
        },
        "summary": summary,
        "cases": cases,
        "limitations": [
            "Controlled verifier-only ablation, not end-to-end Agent performance.",
            "Answerable cases use QASPER gold evidence; natural-unanswerable cases use retrieved same-paper passages.",
            "QASPER unanswerable labels may be incomplete and require human adjudication.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
