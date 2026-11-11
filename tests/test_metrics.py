import math

import numpy as np
import pytest

from recsys.eval.metrics import hit_rate_at_k, ndcg_at_k, recall_at_k

RANKED = np.array([3, 1, 4, 0, 2])
RELEVANT = np.array([1, 2])


@pytest.mark.parametrize("k, expected", [(1, 0.0), (2, 0.5), (4, 0.5), (5, 1.0)])
def test_recall_at_k(k, expected):
    assert recall_at_k(RANKED, RELEVANT, k) == pytest.approx(expected)


@pytest.mark.parametrize("k, expected", [(1, 0.0), (2, 1.0), (5, 1.0)])
def test_hit_rate_at_k(k, expected):
    assert hit_rate_at_k(RANKED, RELEVANT, k) == pytest.approx(expected)


def test_ndcg_at_k_hand_computed():
    ideal = 1.0 + 1.0 / math.log2(3)  # two relevant items at ranks 1 and 2
    # k=2: one hit at rank 2
    assert ndcg_at_k(RANKED, RELEVANT, 2) == pytest.approx((1.0 / math.log2(3)) / ideal)
    # k=5: hits at ranks 2 and 5
    dcg = 1.0 / math.log2(3) + 1.0 / math.log2(6)
    assert ndcg_at_k(RANKED, RELEVANT, 5) == pytest.approx(dcg / ideal)
    # k=1: no hit
    assert ndcg_at_k(RANKED, RELEVANT, 1) == pytest.approx(0.0)


def test_perfect_ranking_scores_one():
    ranked = np.array([2, 1, 0, 3, 4])
    for k in (1, 2, 5):
        assert ndcg_at_k(ranked, RELEVANT, k) == pytest.approx(1.0)
    assert recall_at_k(ranked, RELEVANT, 2) == pytest.approx(1.0)


def test_more_relevant_items_than_k():
    ranked = np.array([7, 8, 9, 0, 1])
    relevant = np.array([7, 8, 9, 10, 11])
    assert recall_at_k(ranked, relevant, 3) == pytest.approx(3 / 5)
    assert ndcg_at_k(ranked, relevant, 3) == pytest.approx(1.0)  # ideal uses min(k, |relevant|)


def test_k_larger_than_ranking():
    ranked = np.array([5, 6])
    relevant = np.array([6])
    assert recall_at_k(ranked, relevant, 10) == pytest.approx(1.0)
    assert hit_rate_at_k(ranked, relevant, 10) == pytest.approx(1.0)
    assert ndcg_at_k(ranked, relevant, 10) == pytest.approx(1.0 / math.log2(3))


def test_metrics_return_python_floats():
    for fn in (recall_at_k, hit_rate_at_k, ndcg_at_k):
        assert isinstance(fn(RANKED, RELEVANT, 3), float)
