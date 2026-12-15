"""Retrieval metrics. `rels` is a list of 0/1 flags for the ranked results (1 = relevant), best result first."""
from __future__ import annotations

import math

import numpy as np


def hit_at_k(rels, k: int) -> float:
    return 1.0 if any(rels[:k]) else 0.0


def recall_at_k(rels, k: int, n_relevant: int) -> float:
    return sum(rels[:k]) / n_relevant if n_relevant else 0.0


def precision_at_k(rels, k: int) -> float:
    return sum(rels[:k]) / k if k else 0.0


def reciprocal_rank(rels, k: int) -> float:
    for pos, r in enumerate(rels[:k], start=1):
        if r:
            return 1.0 / pos
    return 0.0


def ndcg_at_k(rels, k: int, n_relevant: int) -> float:
    dcg = sum(r / math.log2(pos + 1) for pos, r in enumerate(rels[:k], start=1))
    ideal = sum(1.0 / math.log2(pos + 1) for pos in range(1, min(n_relevant, k) + 1))
    return dcg / ideal if ideal else 0.0


def first_relevant_rank(rels):
    for pos, r in enumerate(rels, start=1):
        if r:
            return pos
    return None


def bootstrap_ci(values, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """95% confidence interval of the mean, by resampling the queries."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return (float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2))))


def percentile(values, q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q)) if len(values) else 0.0
