from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from app.models import SearchMethod


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize why the locked Selective Ontology gate stayed inactive"
    )
    parser.add_argument("--final-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def primary_reason(row: dict[str, Any]) -> str:
    features = row["ontology_gate_features"]
    if features["link_confidence"] == 0:
        return "no_query_link"
    if features["relation_strength"] == 0:
        return "no_relation_support"
    if features["ambiguity_margin"] < 0.5:
        return "ambiguous_or_weak_semantic_link"
    return "combined_confidence_below_threshold"


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite analysis: {args.output}")
    payload = json.loads(args.final_result.read_text(encoding="utf-8"))
    threshold = float(payload["locked_config"]["ontology_confidence_threshold"])
    rows = [
        row
        for row in payload["details"]
        if row["method"] == SearchMethod.HYBRID_SELECTIVE_ONTOLOGY.value
        and row["ontology_gate_applied"] is False
    ]
    counts = Counter(primary_reason(row) for row in rows)
    feature_names = [
        "link_confidence",
        "ambiguity_margin",
        "source_reliability",
        "specificity",
        "relation_strength",
        "result_context",
    ]
    zero_counts = {
        name: sum(row["ontology_gate_features"][name] == 0 for row in rows)
        for name in feature_names
    }
    bands = {
        "confidence_zero": sum(row["ontology_confidence"] == 0 for row in rows),
        "confidence_below_0_5": sum(row["ontology_confidence"] < 0.5 for row in rows),
        "confidence_0_5_to_threshold": sum(
            0.5 <= row["ontology_confidence"] < threshold for row in rows
        ),
    }

    lines = [
        "# Phân tích các trường hợp Selective Ontology không kích hoạt",
        "",
        "> Thống kê hậu nghiệm từ artifact final đã lưu; không chạy lại retrieval và",
        "> không dùng để thay đổi threshold hay cấu hình.",
        "",
        f"- Tổng số câu không kích hoạt: **{len(rows)}**",
        f"- Threshold đã khóa: **{threshold:.2f}**",
        f"- Confidence dưới 0,5: **{bands['confidence_below_0_5']}/{len(rows)}**",
        f"- Confidence từ 0,5 đến dưới threshold: **{bands['confidence_0_5_to_threshold']}/{len(rows)}**",
        "",
        "## Nguyên nhân chính, phân loại loại trừ nhau",
        "",
        "| Nguyên nhân | Số câu |",
        "|---|---:|",
        f"| Không có query concept đủ tin cậy | {counts['no_query_link']} |",
        f"| Có concept nhưng không có quan hệ hỗ trợ với chunk | {counts['no_relation_support']} |",
        f"| Có quan hệ nhưng semantic link yếu hoặc mơ hồ | {counts['ambiguous_or_weak_semantic_link']} |",
        f"| Confidence tổng hợp vẫn dưới threshold | {counts['combined_confidence_below_threshold']} |",
        "",
        "## Feature bằng 0, có thể chồng lấp",
        "",
        "| Feature | Số câu bằng 0 |",
        "|---|---:|",
    ]
    lines.extend(f"| `{name}` | {zero_counts[name]} |" for name in feature_names)
    lines.extend(
        [
            "",
            "## Chi tiết 26 câu",
            "",
            "| Câu hỏi | Confidence | Lý do chính | Link | Margin | Relation | Result |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    for row in sorted(rows, key=lambda item: item["ontology_confidence"], reverse=True):
        feature = row["ontology_gate_features"]
        query = str(row["query"]).replace("|", "\\|").strip()
        lines.append(
            f"| {query} | {row['ontology_confidence']:.4f} | `{primary_reason(row)}` | "
            f"{feature['link_confidence']:.3f} | {feature['ambiguity_margin']:.3f} | "
            f"{feature['relation_strength']:.3f} | {feature['result_context']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Kết luận",
            "",
            "Nút thắt chính là coverage của query concept và quan hệ tri thức. Việc hạ",
            "threshold không được đề xuất vì sẽ mở gate cho các liên kết semantic yếu hoặc",
            "mơ hồ; hướng phù hợp là cải thiện chất lượng liên kết và Result Graph trên dữ",
            "liệu độc lập.",
            "",
        ]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"inactive": len(rows), "primary_reasons": counts}))


if __name__ == "__main__":
    main()
