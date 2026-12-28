"""Lightweight pairwise learning-to-rank for fixed retrieval candidate pools."""
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

TEXT_FEATURES = ("base_ce", "tuned_ce", "hybrid_rank", "lexical_overlap")
ONTOLOGY_FEATURES = ("ontology_score", "relation_score", "result_context", "exact_concept_overlap", "requested_type_match", "result_path")


def normalize_scores(scores: list[float]) -> list[float]:
    low, high = min(scores, default=0.0), max(scores, default=0.0)
    return [(value - low) / (high - low) if high > low else 0.0 for value in scores]


@dataclass(frozen=True)
class RankingExample:
    features: dict[str, dict[str, float]]
    positives: list[str]
    negatives: list[str]


def fit_pairwise(examples: list[RankingExample], names: tuple[str, ...]):
    """Learn one global ranking function with equally weighted training questions."""
    differences = []
    labels = []
    weights = []
    groups = 0
    for example in examples:
        pairs = [(p, n) for p in example.positives for n in example.negatives if p in example.features and n in example.features and p != n]
        if not pairs:
            continue
        groups += 1
        for positive, negative in pairs:
            delta = np.asarray([example.features[positive][name] - example.features[negative][name] for name in names])
            differences.extend((delta, -delta))
            labels.extend((1, 0))
            weights.extend((1 / (2 * len(pairs)), 1 / (2 * len(pairs))))
    if not differences:
        raise ValueError("No labelled pairs in Learning-to-Rank calibration data")
    weight = np.asarray(weights)
    weight /= weight.mean()
    model = LogisticRegression(C=1.0, fit_intercept=False, max_iter=1000, random_state=0)
    model.fit(np.asarray(differences), labels, sample_weight=weight)
    return model, {"questions": groups, "pairs": len(differences) // 2, "coefficients": dict(zip(names, model.coef_[0].tolist(), strict=True))}


def rank_candidates(model, features: dict[str, dict[str, float]], names: tuple[str, ...]) -> list[str]:
    candidates = list(features)
    scores = model.decision_function(np.asarray([[features[cid][name] for name in names] for cid in candidates]))
    return sorted(candidates, key=dict(zip(candidates, scores, strict=True)).get, reverse=True)
