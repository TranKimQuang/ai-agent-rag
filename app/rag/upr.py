"""Experimental question-likelihood reranking with a compact seq2seq model."""
from pathlib import Path

import torch

MODEL = "google/flan-t5-small"
PROMPT = "Please write a question based on this passage.\nPassage: "


def mean_question_log_likelihood(logits: torch.Tensor, target_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Length-normalized teacher-forced target-token log probability per passage."""
    safe_ids = target_ids.masked_fill(~mask.bool(), 0)
    per_token = logits.log_softmax(dim=-1).gather(-1, safe_ids.unsqueeze(-1)).squeeze(-1)
    return (per_token * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)


class UPRScorer:
    def __init__(self, cache_dir: Path, *, batch_size: int = 8, max_input_tokens: int = 512, local_files_only: bool = True):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.batch_size = batch_size
        self.max_input_tokens = max_input_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, cache_dir=cache_dir, local_files_only=local_files_only, trust_remote_code=False)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, cache_dir=cache_dir, local_files_only=local_files_only,
            trust_remote_code=False, use_safetensors=True).to("cpu").eval()

    @torch.inference_mode()
    def score(self, question: str, passages: list[str]) -> list[float]:
        target = self.tokenizer(question, return_tensors="pt", add_special_tokens=True)
        ids = target["input_ids"]
        scores = []
        for start in range(0, len(passages), self.batch_size):
            batch = passages[start:start + self.batch_size]
            inputs = self.tokenizer([PROMPT + passage for passage in batch], padding=True, truncation=True,
                max_length=self.max_input_tokens, return_tensors="pt")
            labels = ids.repeat(len(batch), 1)
            mask = target["attention_mask"].repeat(len(batch), 1)
            outputs = self.model(**inputs, labels=labels.masked_fill(mask == 0, -100), use_cache=False)
            scores.extend(mean_question_log_likelihood(outputs.logits, labels, mask).tolist())
        return scores
