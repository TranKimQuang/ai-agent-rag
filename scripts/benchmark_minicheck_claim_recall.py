"""Reference-claim coverage using the official MiniCheck DeBERTa checkpoint.

Compare frozen retrieval outputs only. Claim text is manually prepared from the
QASPER question and reference answer, before model scoring.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "evaluation/minicheck_claim_recall_v1"
MODEL = "lytang/MiniCheck-DeBERTa-v3-Large"
REVISION = "2f2d01a54fa022a7ffadb76260e1ea8bc88c82bb"
MAX_LENGTH = 2048
THRESHOLD = 0.5


def read_claims(path):
    return {
        int(index): claims.split("||")
        for index, claims in (
            line.split("|", 1)
            for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        )
    }


class MiniCheckScorer:
    def __init__(self, model_path):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                model_path, local_files_only=True, dtype=torch.float16
            )
            .to("cuda")
            .eval()
        )

    def inputs(self, doc, claim):
        pair = self.tokenizer.eos_token.join([doc, claim])
        ids = self.tokenizer.encode(pair)
        if len(ids) <= MAX_LENGTH:
            return [pair]
        # Keep the entire top-5 available via overlapping token windows and reserve
        # enough room for the complete claim. Pool scores by maximum support.
        doc_ids = self.tokenizer.encode(doc, add_special_tokens=False)
        claim_size = len(self.tokenizer.encode(claim, add_special_tokens=False))
        window = MAX_LENGTH - claim_size - 32
        step = window - 128
        pairs = []
        for offset in range(0, len(doc_ids), step):
            text = self.tokenizer.decode(
                doc_ids[offset : offset + window], skip_special_tokens=True
            )
            candidate = self.tokenizer.eos_token.join([text, claim])
            if len(self.tokenizer.encode(candidate)) > MAX_LENGTH:
                raise RuntimeError("MiniCheck window exceeded budget")
            pairs.append(candidate)
            if offset + window >= len(doc_ids):
                break
        return pairs

    def score_pairs(self, pairs):
        scores = [0.0] * len(pairs)
        windows = []
        for index, (doc, claim) in enumerate(pairs):
            for item in self.inputs(doc, claim):
                windows.append((index, item, len(self.tokenizer.encode(item))))
        windows.sort(key=lambda item: item[2])
        offset = 0
        while offset < len(windows):
            length = windows[offset][2]
            batch = 4 if length <= 600 else 2 if length <= 1100 else 1
            group = windows[offset : offset + batch]
            if group[-1][2] > 1100:
                group = group[:1]
            try:
                encoded = self.tokenizer(
                    [x[1] for x in group], padding=True, return_tensors="pt"
                ).to("cuda")
                with torch.inference_mode():
                    probabilities = (
                        self.model(**encoded).logits.float().softmax(-1)[:, 1].cpu().tolist()
                    )
            except torch.cuda.OutOfMemoryError:
                if len(group) == 1:
                    raise
                torch.cuda.empty_cache()
                group = group[:1]
                encoded = self.tokenizer([group[0][1]], return_tensors="pt").to("cuda")
                with torch.inference_mode():
                    probabilities = (
                        self.model(**encoded).logits.float().softmax(-1)[:, 1].cpu().tolist()
                    )
            for (index, _, _), probability in zip(group, probabilities, strict=True):
                scores[index] = max(scores[index], probability)
            offset += len(group)
        return scores


def summarize(rows):
    result = {}
    for method in rows[0]["scores"]:
        pairs = [[p >= THRESHOLD for p in row["scores"][method]] for row in rows]
        truth = [[p >= THRESHOLD for p in row["scores"]["gold_reference"]] for row in rows]
        result[method] = {
            "macro_claim_recall": sum(sum(p) / len(p) for p in pairs) / len(pairs),
            "micro_claim_recall": sum(map(sum, pairs)) / sum(map(len, pairs)),
            "complete_support": sum(all(p) for p in pairs) / len(pairs),
            "supported_claims": sum(map(sum, pairs)),
            "total_claims": sum(map(len, pairs)),
            "complete_questions": sum(all(p) for p in pairs),
            "questions": len(pairs),
            "gold_supported_claim_recall": sum(
                sum(a and b for a, b in zip(p, t, strict=True))
                for p, t in zip(pairs, truth, strict=True)
            )
            / max(1, sum(map(sum, truth))),
        }
    return result


def run_split(name, packet, scorer):
    dataset = ROOT / "evaluation" / packet["dataset_path"]
    if hashlib.sha256(dataset.read_bytes()).hexdigest() != packet["dataset_sha256"]:
        raise ValueError("Frozen dataset hash mismatch")
    chunks = {c["id"]: c for c in json.loads(dataset.read_text(encoding="utf8"))["chunks"]}
    claims_path = PACK / f"{name}_claims.txt"
    claims = read_claims(claims_path)
    if set(claims) != {x["index"] for x in packet["rows"]}:
        raise ValueError("Reference claims disagree with question list")
    output = PACK / f"{name}_results.json"
    header = {
        "split": name,
        "dataset_sha256": packet["dataset_sha256"],
        "claims_sha256": hashlib.sha256(claims_path.read_bytes()).hexdigest(),
        "packet_sha256": hashlib.sha256((PACK / "packet.json").read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "model": MODEL,
        "revision": REVISION,
        "threshold": THRESHOLD,
        "device": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "precision": "FP16 weights, FP32 softmax",
        "max_length": MAX_LENGTH,
    }
    rows = []
    if output.exists():
        previous = json.loads(output.read_text(encoding="utf8"))
        if any(previous.get(k) != v for k, v in header.items()):
            raise ValueError("Resume configuration mismatch")
        rows = previous["rows"]
    for question in packet["rows"][len(rows) :]:
        started = perf_counter()
        cs = claims[question["index"]]
        groups = {
            method: tuple(sorted(set(ids), key=lambda cid: (chunks[cid]["page"], cid)))
            for method, ids in {**question["rankings"], "gold_reference": question["gold"]}.items()
        }
        # Canonical document order avoids turning rank-only changes in the same Top-5 set into support-score changes.
        unique = list(dict.fromkeys(groups.values()))
        docs = {ids: "\n\n".join(chunks[cid]["text"] for cid in ids) for ids in unique}
        pairs = [(docs[ids], claim) for ids in unique for claim in cs]
        values = scorer.score_pairs(pairs)
        scores = {ids: values[i * len(cs) : (i + 1) * len(cs)] for i, ids in enumerate(unique)}
        rows.append(
            {
                "index": question["index"],
                "question_id": question["question_id"],
                "paper": question["paper"],
                "claims": cs,
                "scores": {method: scores[ids] for method, ids in groups.items()},
                "seconds": perf_counter() - started,
            }
        )
        result = {
            **header,
            "completed_questions": len(rows),
            "summary": summarize(rows),
            "rows": rows,
        }
        temp = output.with_suffix(".tmp")
        temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        temp.replace(output)
        if len(rows) % 5 == 0 or len(rows) == len(packet["rows"]):
            print(f"{name}: {len(rows)}/{len(packet['rows'])}", flush=True)
    print(json.dumps(summarize(rows), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in experimental environment")
    scorer = MiniCheckScorer(args.model_path)
    controls = scorer.score_pairs(
        [
            ("The study uses QASPER.", "The study uses QASPER."),
            ("The study uses QASPER.", "The study uses HotpotQA."),
        ]
    )
    print("Positive and negative control:", controls, flush=True)
    if not controls[0] >= THRESHOLD or controls[1] >= THRESHOLD:
        raise ValueError("MiniCheck controls failed")
    packet = json.loads((PACK / "packet.json").read_text(encoding="utf8"))
    for name, split in packet.items():
        run_split(name, split, scorer)


if __name__ == "__main__":
    main()
