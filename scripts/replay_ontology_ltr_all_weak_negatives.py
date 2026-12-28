"""Control hard-negative sampling bias by fitting LTR on all eligible pool negatives."""
import json
from pathlib import Path
from statistics import mean

import pyarrow.parquet as pq

from app.evaluation.qasper import convert_qasper_paper
from app.rag.learning_to_rank import (
    ONTOLOGY_FEATURES,
    TEXT_FEATURES,
    RankingExample,
    fit_pairwise,
    rank_candidates,
)
from scripts.finetune_minilm_hard_negatives import paper_bootstrap, ranking_metrics
from scripts.prepare_minilm_hard_negatives import SOURCE, negative_reason, potential_answer_spans
from scripts.prepare_qasper_parquet_subset import parquet_row_to_original

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "evaluation/ontology_ltr_development_v1"
OUT = ROOT / "evaluation/ontology_ltr_all_negatives_replay_v1"


def main():
    OUT.mkdir(exist_ok=False)
    rows = json.loads((INPUT / "calibration_examples.json").read_text(encoding="utf-8"))
    features = {r["question_id"]: r["features"] for r in json.loads((INPUT / "calibration_features.json").read_text(encoding="utf-8"))}
    papers = {r["paper_id"] for r in rows}
    sources = {}
    for raw in pq.read_table(SOURCE).to_pylist():
        pid, paper = parquet_row_to_original(raw)
        if pid in papers:
            converted = convert_qasper_paper(pid, paper, max_questions=1000)
            sources[pid] = ({c.id: c for c in converted.chunks}, {str(q["question_id"]): q for q in paper["qas"]})
    examples = []
    for row in rows:
        chunks, qas = sources[row["paper_id"]]
        positives = [chunks[cid] for cid in row["positive_ids"]]
        spans = potential_answer_spans(qas[row["question_id"]])
        negatives = [cid for cid in row["candidate_pool"] if negative_reason(chunks[cid], positives, spans) is None]
        examples.append(RankingExample(features[row["question_id"]], row["positive_ids"], negatives))
        row["all_eligible_negative_ids"] = negatives
    (OUT / "calibration_examples.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    text, text_fit = fit_pairwise(examples, TEXT_FEATURES)
    ontology, ontology_fit = fit_pairwise(examples, TEXT_FEATURES + ONTOLOGY_FEATURES)
    (OUT / "learned_weights.json").write_text(json.dumps({"text": text_fit, "text_ontology": ontology_fit}, indent=2), encoding="utf-8")
    cases = json.loads((INPUT / "development_cases.json").read_text(encoding="utf-8"))
    results = []
    for row in cases:
        rankings = {"base_minilm": row["rankings"]["base_minilm"], "fine_tuned_minilm": row["rankings"]["fine_tuned_minilm"],
                    "ltr_text": rank_candidates(text, row["features"], TEXT_FEATURES)[:5],
                    "ltr_text_ontology": rank_candidates(ontology, row["features"], TEXT_FEATURES + ONTOLOGY_FEATURES)[:5]}
        results.append({"question_id": row["question_id"], "paper": row["paper"], "gold": row["gold"], "rankings": rankings,
                        "metrics": {name: ranking_metrics(rank, row["gold"]) for name, rank in rankings.items()}})
    metrics = {name: {key: mean(r["metrics"][name][key] for r in results) for key in results[0]["metrics"][name]} for name in results[0]["metrics"]}
    for name, values in metrics.items():
        values["hit@1"] = sum(r["rankings"][name][0] in r["gold"] for r in results)
    comparisons = {}
    for left, right in (("ltr_text", "fine_tuned_minilm"), ("ltr_text_ontology", "ltr_text"), ("ltr_text_ontology", "fine_tuned_minilm"), ("ltr_text_ontology", "base_minilm")):
        pairs = [{"paper": r["paper"], "fine_tuned_metrics": r["metrics"][left], "baseline_metrics": r["metrics"][right]} for r in results]
        comparisons[f"{left}_minus_{right}"] = paper_bootstrap(pairs)
    summary = {"questions": len(results), "metrics": metrics, "paired_recall": comparisons,
        "learned_weights": {"text": text_fit, "text_ontology": ontology_fit},
        "note": "Negative-sampling control chosen after noticing negative rank coefficient in calibration; uses all eligible weak negatives, same fixed features, no new model scoring. Development only."}
    (OUT / "cases.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
