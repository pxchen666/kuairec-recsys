"""Offline top-k evaluation shared by every model.

Two protocols use this one function:
  1. Validation on the held-out (later) part of the big matrix: rank the whole catalogue,
     excluding what the user was already shown in train.
  2. Test on the fully-observed small matrix: rank only the small-matrix items, for which
     every user's true preference is known.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from recsys.models.base import Recommender
from recsys.eval.metrics import recall_at_k, hit_rate_at_k, ndcg_at_k


def evaluate_topk(
    model: Recommender,
    eval_df: pd.DataFrame,
    ks: Sequence[int] = (10, 50),
    exclude_df: pd.DataFrame | None = None,
    candidate_items: np.ndarray | None = None,
    batch_size: int = 1024,
) -> dict[str, float]:
    """Rank items for each user with `model.score_users` and average the top-k metrics.

    Args:
        model: anything with `score_users(user_idx) -> (B, n_items)` scores.
        eval_df: columns user_idx, item_idx, label. A user's ground truth is the set of
            items with label == 1. Users with no such row are skipped.
        ks: cutoffs to report.
        exclude_df: optional, columns user_idx, item_idx. These (user, item) pairs must never
            be recommended (typically everything the user was shown in train).
        candidate_items: optional array of item_idx. If given, only these items may be ranked.
        batch_size: number of users scored per call to `model.score_users`.

    Returns:
        {"recall@k": ..., "ndcg@k": ..., "hit@k": ... for each k in ks, "n_users": ...}
        where each metric is the mean over evaluated users and n_users is how many there were.
    """
    truth = eval_df[eval_df["label"] == 1].groupby("user_idx")["item_idx"].apply(list).to_dict()
    users = np.array(sorted(truth))
    if exclude_df is not None:
        exclude = exclude_df.groupby("user_idx")["item_idx"].apply(list).to_dict()
    else:
        exclude = {}
    sums = {}
    for k in ks:
        sums[f"recall@{k}"] = 0.0
        sums[f"ndcg@{k}"] = 0.0
        sums[f"hit@{k}"] = 0.0

    for start in range(0, len(users), batch_size):
        batch_users = users[start : start + batch_size]
        scores = np.array(model.score_users(batch_users), dtype=np.float32)
        if candidate_items is not None:
            allowed = np.zeros(scores.shape[1], dtype=bool)
            allowed[candidate_items] = True
            scores[:, ~allowed] = -np.inf
        for i, u in enumerate(batch_users):
            if u in exclude:
                scores[i, exclude[u]] = -np.inf
            order = np.argsort(-scores[i])
            ranked = order[np.isfinite(scores[i, order])]
            for k in ks:
                sums[f"recall@{k}"] += recall_at_k(ranked, truth[u], k)
                sums[f"ndcg@{k}"] += ndcg_at_k(ranked, truth[u], k)
                sums[f"hit@{k}"] += hit_rate_at_k(ranked, truth[u], k)
    result = {}
    for name, total in sums.items():
        result[name] = total / len(users)
    result["n_users"] = len(users)
    return result
