import numpy as np
import pandas as pd
import pytest

from recsys.models.popularity import PopularityRecommender


@pytest.fixture
def train_df() -> pd.DataFrame:
    # item 0: 3 positives; item 1: 1 positive + 5 negatives; item 3: 2 positives; items 2, 4: none.
    rows = (
        [(u, 0, 1) for u in (0, 1, 2)]
        + [(0, 1, 1)]
        + [(u, 1, 0) for u in (1, 2, 3, 4, 5)]
        + [(u, 3, 1) for u in (4, 5)]
    )
    return pd.DataFrame(rows, columns=["user_idx", "item_idx", "label"])


def test_fit_returns_self(train_df):
    model = PopularityRecommender(n_items=5)
    assert model.fit(train_df) is model


def test_scores_count_positive_interactions_only(train_df):
    model = PopularityRecommender(n_items=5).fit(train_df)
    scores = model.score_users(np.array([0]))
    np.testing.assert_allclose(scores[0], [3, 1, 0, 2, 0])


def test_same_scores_for_every_user(train_df):
    model = PopularityRecommender(n_items=5).fit(train_df)
    scores = model.score_users(np.array([0, 7, 3]))
    assert scores.shape == (3, 5)
    np.testing.assert_allclose(scores[0], scores[1])
    np.testing.assert_allclose(scores[0], scores[2])
