"""Common interface for every model in this repo.

Later stages (two-tower retrieval, sequential ranker) implement the same two methods,
so one evaluator can score all of them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class Recommender(ABC):
    @abstractmethod
    def fit(self, train_df: pd.DataFrame) -> Recommender:
        """Train on interactions with columns user_idx, item_idx, timestamp, label. Returns self."""

    @abstractmethod
    def score_users(self, user_idx: np.ndarray) -> np.ndarray:
        """Score every item for each requested user.

        Args:
            user_idx: int array of shape (B,).
        Returns:
            float array of shape (B, n_items); a higher score means a stronger recommendation.
        """
