"""Matrix factorization trained with the BPR pairwise loss on implicit feedback."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from recsys.models.base import Recommender


class MFModel(nn.Module):
    """score(u, i) = <user_emb[u], item_emb[i]>, with no bias terms.

    Attributes (the tests rely on these names):
        user_emb: nn.Embedding(n_users, dim)
        item_emb: nn.Embedding(n_items, dim)
    """

    def __init__(self, n_users: int, n_items: int, dim: int) -> None:
        super().__init__()
        raise NotImplementedError("MFModel.__init__")

    def forward(self, user_idx: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        """Scores for paired users and items. Both inputs have shape (B,); output has shape (B,)."""
        raise NotImplementedError("MFModel.forward")

    def score_all(self, user_idx: torch.Tensor) -> torch.Tensor:
        """Scores of every item for each user. Input shape (B,); output shape (B, n_items)."""
        raise NotImplementedError("MFModel.score_all")


def bpr_loss(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> torch.Tensor:
    """Bayesian Personalized Ranking loss: mean of -log(sigmoid(pos - neg)). Returns a scalar."""
    raise NotImplementedError("bpr_loss")


class MFRecommender(Recommender):
    """Trains an MFModel with Adam on (user, positive item, sampled negative item) triples.

    Positives are the train rows with label == 1. For each positive, one negative item is
    drawn uniformly at random from the catalogue.

    After `fit`:
        self.model: the trained MFModel
        self.loss_history: list with the mean training loss of each epoch

    `seed` controls both parameter initialization and negative sampling: on CPU, two runs
    with the same seed and data must give identical scores.
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        dim: int = 64,
        lr: float = 0.005,
        weight_decay: float = 1e-5,
        epochs: int = 20,
        batch_size: int = 4096,
        device: str = "cpu",
        seed: int = 0,
    ) -> None:
        self.n_users = n_users
        self.n_items = n_items
        self.dim = dim
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device
        self.seed = seed
        self.model: MFModel | None = None
        self.loss_history: list[float] = []

    def fit(self, train_df: pd.DataFrame) -> MFRecommender:
        raise NotImplementedError("MFRecommender.fit")

    def score_users(self, user_idx: np.ndarray) -> np.ndarray:
        """Return a NumPy float array of shape (len(user_idx), n_items)."""
        raise NotImplementedError("MFRecommender.score_users")
