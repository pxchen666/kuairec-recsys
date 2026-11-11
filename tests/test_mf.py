import math

import numpy as np
import pytest
import torch

from recsys.models.mf import MFModel, MFRecommender, bpr_loss


def test_forward_is_the_embedding_dot_product():
    torch.manual_seed(0)
    model = MFModel(n_users=5, n_items=7, dim=4)
    users = torch.tensor([0, 3, 4])
    items = torch.tensor([6, 2, 2])
    out = model(users, items)
    expected = (model.user_emb.weight[users] * model.item_emb.weight[items]).sum(dim=-1)
    assert out.shape == (3,)
    torch.testing.assert_close(out, expected)


def test_embedding_shapes():
    model = MFModel(n_users=5, n_items=7, dim=4)
    assert model.user_emb.weight.shape == (5, 4)
    assert model.item_emb.weight.shape == (7, 4)


def test_score_all_matches_forward():
    torch.manual_seed(0)
    model = MFModel(n_users=5, n_items=7, dim=4)
    users = torch.tensor([1, 4])
    all_scores = model.score_all(users)
    assert all_scores.shape == (2, 7)
    for row, u in enumerate(users):
        pairwise = model(u.repeat(7), torch.arange(7))
        torch.testing.assert_close(all_scores[row], pairwise)


def test_bpr_loss_values():
    same = bpr_loss(torch.tensor([1.0, -2.0]), torch.tensor([1.0, -2.0]))
    assert same.item() == pytest.approx(math.log(2))
    confident = bpr_loss(torch.tensor([20.0]), torch.tensor([-20.0]))
    assert confident.item() == pytest.approx(0.0, abs=1e-6)
    wrong = bpr_loss(torch.tensor([-5.0]), torch.tensor([5.0]))
    assert wrong.item() == pytest.approx(10.0, abs=1e-3)


def test_bpr_loss_is_a_differentiable_scalar():
    pos = torch.tensor([0.5, 0.1, -0.3], requires_grad=True)
    neg = torch.tensor([0.2, 0.4, 0.0], requires_grad=True)
    loss = bpr_loss(pos, neg)
    assert loss.dim() == 0
    loss.backward()
    assert (pos.grad < 0).all()  # raising a positive's score lowers the loss
    assert (neg.grad > 0).all()  # raising a negative's score raises it


def make_recommender(block_data, seed=0, epochs=100):
    # dim=2 matches the two taste groups planted in `block_data`.
    return MFRecommender(
        n_users=block_data["n_users"],
        n_items=block_data["n_items"],
        dim=2,
        lr=0.05,
        weight_decay=0.0,
        epochs=epochs,
        batch_size=64,
        device="cpu",
        seed=seed,
    )


def test_fit_returns_self_and_records_loss(block_data):
    rec = make_recommender(block_data, epochs=30)
    assert rec.fit(block_data["train_df"]) is rec
    assert len(rec.loss_history) == 30
    assert rec.loss_history[-1] < rec.loss_history[0]


def test_score_users_shape_and_type(block_data):
    rec = make_recommender(block_data, epochs=2).fit(block_data["train_df"])
    scores = rec.score_users(np.array([0, 5, 39]))
    assert isinstance(scores, np.ndarray)
    assert scores.shape == (3, block_data["n_items"])
    assert np.isfinite(scores).all()


def test_fit_recovers_the_taste_groups(block_data):
    """After training, each user's held-out liked items should outrank the other group's items."""
    rec = make_recommender(block_data).fit(block_data["train_df"])
    train_df = block_data["train_df"]
    scores = rec.score_users(np.arange(block_data["n_users"])).copy()
    scores[train_df["user_idx"].to_numpy(), train_df["item_idx"].to_numpy()] = -np.inf
    recalls = []
    for u, liked in block_data["heldout"].items():
        top = np.argsort(-scores[u])[: len(liked)]
        recalls.append(len(set(top.tolist()) & liked) / len(liked))
    assert np.mean(recalls) >= 0.85


def test_same_seed_gives_identical_scores(block_data):
    users = np.arange(block_data["n_users"])
    first = make_recommender(block_data, seed=7, epochs=5).fit(block_data["train_df"])
    second = make_recommender(block_data, seed=7, epochs=5).fit(block_data["train_df"])
    np.testing.assert_allclose(first.score_users(users), second.score_users(users), atol=1e-6)
