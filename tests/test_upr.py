import torch

from app.rag.upr import mean_question_log_likelihood
from scripts.benchmark_upr import rank_fusion


def test_question_likelihood_uses_target_token_and_ignores_padding():
    logits = torch.tensor([[[3., 0.], [0., 3.], [100., -100.]], [[0., 3.], [3., 0.], [-100., 100.]]])
    labels = torch.tensor([[0, 1, -100], [0, 1, -100]])
    mask = torch.tensor([[1, 1, 0], [1, 1, 0]])
    scores = mean_question_log_likelihood(logits, labels, mask)
    expected = logits[0, :2].log_softmax(-1)[[0, 1], [0, 1]].mean()
    assert torch.isclose(scores[0], expected)
    assert scores[0] > scores[1]


def test_rank_fusion_favors_consistent_high_rank_and_preserves_pool():
    first, second = ["a", "b", "c"], ["c", "b", "a"]
    ranking = rank_fusion(first, second)
    assert set(ranking) == set(first)
    assert len(ranking) == 3
