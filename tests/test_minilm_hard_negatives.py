import torch

from app.models import Chunk
from scripts.finetune_minilm_hard_negatives import pairwise_loss
from scripts.prepare_minilm_hard_negatives import negative_reason


def chunk(cid, page, text):
    return Chunk(id=cid, document_id="paper", filename="paper.pdf", page=page, text=text)


def test_hard_negative_filter_preserves_gold_and_potential_answer():
    gold = chunk("g", 3, "The model uses an attention mechanism to retrieve relevant evidence.")
    assert negative_reason(gold, [gold], []) == "annotated_gold"
    assert negative_reason(chunk("adjacent", 4, "The model is described further here."), [gold], []) == "adjacent_gold"
    assert negative_reason(chunk("duplicate", 9, gold.text), [gold], []) == "near_duplicate_gold"
    assert negative_reason(chunk("answer", 10, "An attention mechanism is discussed."), [gold], ["attention mechanism"]) == "explicit_answer_span"
    assert negative_reason(chunk("negative", 11, "The model is evaluated on a separate classification task."), [gold], []) is None


def test_pairwise_loss_rewards_positive_above_negative():
    assert pairwise_loss(torch.tensor([3.]), torch.tensor([0.])) < pairwise_loss(torch.tensor([0.]), torch.tensor([3.]))
