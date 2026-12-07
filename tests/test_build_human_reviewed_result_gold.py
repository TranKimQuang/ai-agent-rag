from __future__ import annotations

import csv
import json
import subprocess
import sys


def test_build_human_reviewed_gold_accept_correct_and_no_result(tmp_path) -> None:
    context = {
        "context_id": "p1:s1:p0",
        "paper_id": "p1",
        "title": "Paper",
        "section_name": "Results",
        "text": "Method A reaches 80% accuracy on Dataset X.",
    }
    contexts = tmp_path / "contexts.json"
    contexts.write_text(json.dumps({"contexts": [context]}), encoding="utf-8")
    annotations = tmp_path / "annotations.json"
    annotations.write_text(
        json.dumps(
            {
                "annotations": [
                    {
                        "context_id": context["context_id"],
                        "results": [
                            {
                                "method": "Method A",
                                "model": None,
                                "dataset": "Dataset X",
                                "metric": "accuracy",
                                "value": "80%",
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    decisions = tmp_path / "decisions.json"
    decisions.write_text(
        json.dumps(
            {
                "review_type": "human_review_of_ai_proposals",
                "independent_human_gold": False,
                "decisions": [
                    {
                        "context_id": context["context_id"],
                        "action": "accept",
                        "reviewer_notes": "Accepted",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "gold.csv"

    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.build_human_reviewed_result_gold",
            "--contexts",
            str(contexts),
            "--annotations",
            str(annotations),
            "--decisions",
            str(decisions),
            "--output",
            str(output),
        ],
        check=True,
    )

    with output.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["gold_has_result_1_or_0"] == "1"
    assert rows[0]["value"] == "80%"
    assert rows[0]["review_type"] == "human_review_of_ai_proposals"
    assert rows[0]["independent_human_gold"] == "False"
