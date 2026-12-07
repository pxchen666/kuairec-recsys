"""Matrix factorization trained with the BPR pairwise loss on implicit feedback."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from recsys.models.base import Recommender


class MFModel(nn.Module):
    """score(u, i) = <user_emb[u], item_emb[i]>, with no bias terms.

    Attributes (the tests rely on these names):
        user_emb: nn.Embedding(n_users, dim)
        item_emb: nn.Embedding(n_items, dim)
    """

    def __init__(self, n_users: int, n_items: int, dim: int) -> None:
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.dim = dim
        self.user_emb = nn.Embedding(self.n_users, self.dim)
        self.item_emb = nn.Embedding(self.n_items, self.dim)
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)

    def forward(self, user_idx: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        """Scores for paired users and items. Both inputs have shape (B,); output has shape (B,)."""
        return (self.user_emb(user_idx) * self.item_emb(item_idx)).sum(dim=-1)

    def score_all(self, user_idx: torch.Tensor) -> torch.Tensor:
        """Scores of every item for each user. Input shape (B,); output shape (B, n_items)."""
        return self.user_emb(user_idx) @ self.item_emb.weight.T


def bpr_loss(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> torch.Tensor:
    """Bayesian Personalized Ranking loss: mean of -log(sigmoid(pos - neg)). Returns a scalar."""
    return -F.logsigmoid(pos_scores - neg_scores).mean()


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
        torch.manual_seed(self.seed)
        pos_df = train_df[train_df["label"] == 1]
        users = torch.tensor(pos_df["user_idx"].to_numpy(), dtype=torch.long, device=self.device)
        items = torch.tensor(pos_df["item_idx"].to_numpy(), dtype=torch.long, device=self.device)
        n = len(users)
        self.model = MFModel(self.n_users, self.n_items, self.dim).to(self.device)
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        self.loss_history = []
        for epoch in range(self.epochs):
            perm = torch.randperm(n, device=self.device)
            total = 0.0
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                users_batch = users[idx]
                items_batch = items[idx]
                neg_items_batch = torch.randint(
                    0, self.n_items, size=items_batch.shape, device=self.device
                )
                loss = bpr_loss(
                    self.model(users_batch, items_batch), self.model(users_batch, neg_items_batch)
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(idx)
            self.loss_history.append(total / n)
        return self

    def score_users(self, user_idx: np.ndarray) -> np.ndarray:
        """Return a NumPy float array of shape (len(user_idx), n_items)."""
        with torch.no_grad():
            users = torch.tensor(user_idx, dtype=torch.long, device=self.device)
            scores = self.model.score_all(users).cpu().numpy()
        return scores
