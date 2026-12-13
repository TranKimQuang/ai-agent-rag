"""Run a small live Answer-Agent smoke suite through the HTTP API."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

CASES = [
    ("components", "RAG gồm hai thành phần chính nào?", "answered"),
    (
        "comparison",
        "RAG-Sequence và RAG-Token khác nhau ở cách sử dụng tài liệu như thế nào?",
        "answered",
    ),
    (
        "reason",
        "Vì sao tác giả giữ document encoder và document index cố định khi huấn luyện?",
        "answered",
    ),
    ("task_list", "RAG được đánh giá trên những tác vụ nào?", "answered"),
    (
        "number",
        "RAG-Sequence vượt BART bao nhiêu điểm BLEU trên Open MS-MARCO NLG?",
        "answered",
    ),
    (
        "model_choice",
        "Trên bài toán tạo câu hỏi Jeopardy, RAG-Token hay RAG-Sequence hoạt động tốt hơn?",
        "answered",
    ),
    ("label_list", "FEVER sử dụng ba nhãn phân loại nào?", "answered"),
    ("entity", "Tác giả sử dụng mô hình nào làm generator cho RAG?", "answered"),
    (
        "factuality",
        "Theo đánh giá con người, RAG và BART khác nhau thế nào về tính factual?",
        "answered",
    ),
    (
        "number",
        "Trước khi nén, document index của Wikipedia cần khoảng bao nhiêu GB bộ nhớ CPU?",
        "answered",
    ),
    ("reason", "Vì sao tác giả loại bỏ cơ chế null document?", "answered"),
    (
        "unanswerable_control",
        "Bài báo có báo cáo độ chính xác phân loại trên ImageNet không?",
        "insufficient_evidence",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/live_api_smoke"))
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--case-index", type=int, action="append")
    return parser.parse_args()


def write_outputs(
    rows: list[dict], output_dir: Path, run_id: str, case_count: int
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"live_api_smoke_{run_id}.json"
    csv_path = output_dir / f"live_api_smoke_{run_id}.csv"
    payload = {
        "run_id": run_id,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "case_count": case_count,
        "completed_count": len(rows),
        "cases": rows,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = [
        "index",
        "category",
        "question",
        "expected_status",
        "status",
        "status_match",
        "elapsed_seconds",
        "answer",
        "citation_count",
        "citation_pages",
        "error",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
    return json_path, csv_path


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    run_id = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S")
    selected_cases = [
        (index, *case)
        for index, case in enumerate(CASES, start=1)
        if not args.case_index or index in set(args.case_index)
    ]
    if not selected_cases:
        raise SystemExit("No smoke cases matched --case-index")
    rows: list[dict] = []
    with httpx.Client(base_url=args.base_url, timeout=args.timeout, trust_env=False) as client:
        client.get("/health").raise_for_status()
        for position, (index, category, question, expected_status) in enumerate(
            selected_cases, start=1
        ):
            print(
                f"[{position:02d}/{len(selected_cases)}] CASE={index:02d} "
                f"START {category}: {question}",
                flush=True,
            )
            started = time.perf_counter()
            row = {
                "index": index,
                "category": category,
                "question": question,
                "expected_status": expected_status,
                "status": "error",
                "status_match": False,
                "elapsed_seconds": 0.0,
                "answer": "",
                "citation_count": 0,
                "citation_pages": "",
                "error": "",
                "response": None,
            }
            try:
                response = client.post(
                    "/ask",
                    json={
                        "question": question,
                        "limit": 5,
                        "document_id": args.document_id,
                    },
                )
                response.raise_for_status()
                data = response.json()
                citations = data.get("citations", [])
                row.update(
                    {
                        "status": data.get("status", ""),
                        "answer": data.get("answer", ""),
                        "citation_count": len(citations),
                        "citation_pages": ",".join(
                            str(item.get("page", "")) for item in citations
                        ),
                        "response": data,
                    }
                )
            except (httpx.HTTPError, ValueError) as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            row["elapsed_seconds"] = round(time.perf_counter() - started, 2)
            row["status_match"] = row["status"] == expected_status
            rows.append(row)
            write_outputs(rows, args.output_dir, run_id, len(selected_cases))
            print(
                f"[{position:02d}/{len(selected_cases)}] CASE={index:02d} "
                f"DONE status={row['status']} "
                f"citations={row['citation_count']} elapsed={row['elapsed_seconds']}s",
                flush=True,
            )

    json_path, csv_path = write_outputs(
        rows, args.output_dir, run_id, len(selected_cases)
    )
    print(f"JSON={json_path.resolve()}", flush=True)
    print(f"CSV={csv_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
