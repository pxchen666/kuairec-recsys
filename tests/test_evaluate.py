import math

import numpy as np
import pandas as pd
import pytest

from recsys.eval.evaluate import evaluate_topk

SCORES = np.array(
    [
        [0.9, 0.8, 0.1, 0.2, 0.3, 0.4],  # user 0 ranks items 0, 1, 5, 4, 3, 2
        [0.1, 0.2, 0.9, 0.8, 0.7, 0.3],  # user 1 ranks items 2, 3, 4, 5, 1, 0
        [0.5, 0.6, 0.4, 0.3, 0.2, 0.1],  # user 2 ranks items 1, 0, 2, 3, 4, 5
        [0.3, 0.2, 0.1, 0.6, 0.5, 0.4],  # user 3 ranks items 3, 4, 5, 0, 1, 2
    ]
)


class FixedScoreModel:
    """Returns rows of a fixed score matrix."""

    def __init__(self, scores: np.ndarray) -> None:
        self.scores = np.array(scores, dtype=float)

    def score_users(self, user_idx: np.ndarray) -> np.ndarray:
        return self.scores[np.asarray(user_idx)]


class SharedBufferModel(FixedScoreModel):
    """Hands out its internal buffer when asked for all users in order (as a real model might)."""

    def score_users(self, user_idx: np.ndarray) -> np.ndarray:
        user_idx = np.asarray(user_idx)
        if np.array_equal(user_idx, np.arange(len(self.scores))):
            return self.scores
        return self.scores[user_idx]


@pytest.fixture
def eval_df() -> pd.DataFrame:
    # user 0: positives {1, 2}; user 1: positives {2}; user 2: no positive; user 3: no rows.
    return pd.DataFrame(
        {
            "user_idx": [0, 0, 0, 1, 2],
            "item_idx": [1, 2, 5, 2, 5],
            "label": [1, 1, 0, 1, 0],
        }
    )


def test_basic_metrics(eval_df):
    out = evaluate_topk(FixedScoreModel(SCORES), eval_df, ks=(2,))
    ndcg_user0 = (1.0 / math.log2(3)) / (1.0 + 1.0 / math.log2(3))
    assert out["recall@2"] == pytest.approx((0.5 + 1.0) / 2)
    assert out["hit@2"] == pytest.approx(1.0)
    assert out["ndcg@2"] == pytest.approx((ndcg_user0 + 1.0) / 2)


def test_users_without_positives_are_skipped(eval_df):
    out = evaluate_topk(FixedScoreModel(SCORES), eval_df, ks=(1,))
    assert out["n_users"] == 2
    assert out["recall@1"] == pytest.approx((0.0 + 1.0) / 2)


def test_reports_every_k(eval_df):
    out = evaluate_topk(FixedScoreModel(SCORES), eval_df, ks=(1, 3, 6))
    expected_keys = {f"{m}@{k}" for m in ("recall", "ndcg", "hit") for k in (1, 3, 6)} | {"n_users"}
    assert set(out) == expected_keys
    assert out["recall@6"] == pytest.approx(1.0)


def test_excluded_pairs_are_never_recommended(eval_df):
    # (0, 0) removes user 0's top item; (2, 2) must not affect user 1, whose best item is 2.
    exclude_df = pd.DataFrame({"user_idx": [0, 2], "item_idx": [0, 2]})
    out = evaluate_topk(FixedScoreModel(SCORES), eval_df, ks=(1,), exclude_df=exclude_df)
    assert out["hit@1"] == pytest.approx(1.0)
    assert out["recall@1"] == pytest.approx((0.5 + 1.0) / 2)
    assert out["ndcg@1"] == pytest.approx(1.0)


def test_candidate_items_restrict_the_ranking(eval_df):
    out = evaluate_topk(
        FixedScoreModel(SCORES), eval_df, ks=(1, 2), candidate_items=np.array([1, 2, 3])
    )
    assert out["hit@1"] == pytest.approx(1.0)
    assert out["recall@1"] == pytest.approx((0.5 + 1.0) / 2)
    assert out["recall@2"] == pytest.approx((0.5 + 1.0) / 2)


def test_k_larger_than_candidate_set(eval_df):
    # Only items 0 and 3 may be ranked and neither is a positive,
    # so nothing can be hit even when k covers the whole catalogue.
    out = evaluate_topk(FixedScoreModel(SCORES), eval_df, ks=(6,), candidate_items=np.array([0, 3]))
    assert out["recall@6"] == pytest.approx(0.0)
    assert out["hit@6"] == pytest.approx(0.0)


def test_batch_size_does_not_change_results(eval_df):
    model = FixedScoreModel(SCORES)
    big = evaluate_topk(model, eval_df, ks=(1, 2), batch_size=1024)
    small = evaluate_topk(model, eval_df, ks=(1, 2), batch_size=1)
    assert big == pytest.approx(small)


def test_model_scores_are_not_modified(eval_df):
    model = SharedBufferModel(SCORES)
    exclude_df = pd.DataFrame({"user_idx": [0, 1], "item_idx": [0, 3]})
    kwargs = {"ks": (1, 2), "exclude_df": exclude_df, "candidate_items": np.array([0, 1, 2, 3])}
    first = evaluate_topk(model, eval_df, **kwargs)
    second = evaluate_topk(model, eval_df, **kwargs)
    np.testing.assert_array_equal(model.scores, SCORES)
    assert first == pytest.approx(second)
