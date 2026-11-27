"""Non-personalized popularity baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from recsys.models.base import Recommender


class PopularityRecommender(Recommender):
    """Scores each item by how many positive (label == 1) interactions it has in train.

    Every user gets the same scores. Items with no positive interaction score 0.
    """

    def __init__(self, n_items: int) -> None:
        self.n_items = n_items

    def fit(self, train_df: pd.DataFrame) -> PopularityRecommender:
        positive_items = train_df[train_df["label"] == 1]["item_idx"].to_numpy()
        self.item_scores = np.bincount(positive_items, minlength=self.n_items)
        return self

    def score_users(self, user_idx: np.ndarray) -> np.ndarray:
        return np.tile(self.item_scores, (len(user_idx), 1))
