"""Top-k ranking metrics for a single user, with binary relevance.

`ranked_items` is the model's ranking, best first (it may be longer than k).
`relevant_items` is the set of ground-truth positives for this user and is never empty:
the evaluator skips users who have no positives.
"""

from __future__ import annotations

import numpy as np


def recall_at_k(ranked_items: np.ndarray, relevant_items: np.ndarray, k: int) -> float:
    """Fraction of the relevant items that appear in the top k: |top-k ∩ relevant| / |relevant|."""
    hits = np.isin(ranked_items[:k], relevant_items)
    return float(hits.sum() / len(relevant_items))


def hit_rate_at_k(ranked_items: np.ndarray, relevant_items: np.ndarray, k: int) -> float:
    """1.0 if at least one relevant item appears in the top k, else 0.0."""
    hits = np.isin(ranked_items[:k], relevant_items)
    return float(hits.any())


def ndcg_at_k(ranked_items: np.ndarray, relevant_items: np.ndarray, k: int) -> float:
    """Normalized discounted cumulative gain at k.

    DCG@k  = sum over ranks r = 1..k of rel_r / log2(r + 1), with rel_r in {0, 1}.
    IDCG@k = DCG@k of the best possible ranking, i.e. min(k, |relevant|) hits at the top.
    NDCG@k = DCG@k / IDCG@k.
    """
    hits = np.isin(ranked_items[:k], relevant_items)
    ranks = np.arange(1, len(hits) + 1)
    discounts = 1 / np.log2(ranks + 1)
    dcg = (hits * discounts).sum()
    idcg = discounts[: min(k, len(relevant_items))].sum()
    return float(dcg / idcg) if idcg > 0 else 0.0
