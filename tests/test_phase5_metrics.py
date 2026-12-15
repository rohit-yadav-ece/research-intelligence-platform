import pytest

from app.services import metrics as M
from app.services.search import rrf_fuse, top_indices
import numpy as np


def test_basic_metrics_by_hand():
    rels = [0, 1, 0, 1]
    assert M.hit_at_k(rels, 1) == 0.0
    assert M.hit_at_k(rels, 2) == 1.0
    assert M.recall_at_k(rels, 2, 2) == pytest.approx(0.5)
    assert M.recall_at_k(rels, 4, 2) == pytest.approx(1.0)
    assert M.precision_at_k(rels, 4) == pytest.approx(0.5)
    assert M.reciprocal_rank(rels, 10) == pytest.approx(0.5)
    assert M.reciprocal_rank([0, 0, 0], 10) == 0.0
    assert M.ndcg_at_k(rels, 4, 2) == pytest.approx(0.65093, abs=1e-4)
    assert M.first_relevant_rank(rels) == 2
    assert M.first_relevant_rank([0, 0]) is None


def test_metrics_edge_cases():
    assert M.recall_at_k([1], 5, 0) == 0.0
    assert M.ndcg_at_k([], 10, 3) == 0.0
    assert M.ndcg_at_k([1, 1, 1], 3, 3) == pytest.approx(1.0)
    assert M.percentile([], 50) == 0.0


def test_bootstrap_ci_contains_mean():
    vals = [1, 0, 1, 1, 0, 1, 0, 1]
    lo, hi = M.bootstrap_ci(vals)
    assert lo <= sum(vals) / len(vals) <= hi
    assert M.bootstrap_ci([]) == (0.0, 0.0)


def test_rrf_fuse_order_and_ties():
    fused = rrf_fuse([[1, 2, 3], [3, 1]], 60)
    assert [i for i, _ in fused] == [1, 3, 2]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert rrf_fuse([], 60) == []


def test_top_indices_mask_and_positive_only():
    s = np.array([0.0, 3.0, 2.0, 5.0])
    assert top_indices(s, 2).tolist() == [3, 1]
    assert top_indices(s, 5, positive_only=True).tolist() == [3, 1, 2]
    mask = np.array([True, True, True, False])
    assert top_indices(s, 2, mask).tolist() == [1, 2]
    assert top_indices(s, 2, np.zeros(4, bool)).tolist() == []
