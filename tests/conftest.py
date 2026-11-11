"""Shared fixtures: tiny hand-made frames in the same schema as the real data."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """Eight interactions in the raw KuaiRec schema (what `load_interactions` returns)."""
    return pd.DataFrame(
        {
            "user_id": [14, 14, 14, 19, 19, 21, 21, 21],
            "video_id": [148, 183, 3649, 148, 5262, 183, 148, 8234],
            "play_duration": [4381, 11635, 22422, 4479, 4602, 8607, 3632, 60000],
            "video_duration": [6067, 6100, 10867, 6067, 7908, 6100, 6067, 15000],
            "timestamp": [
                1593878903.4,
                1593880985.1,
                1593881319.4,
                1593882000.0,
                1593890000.0,
                1593895000.0,
                1593899000.0,
                1593900000.0,
            ],
            "watch_ratio": [0.722, 1.907, 2.063, 0.738, 0.582, 1.411, 0.599, 4.0],
        }
    )


@pytest.fixture
def block_data() -> dict:
    """Two taste groups: users 0-19 like items 0-9, users 20-39 like items 10-19.

    Each user has 6 liked items in train (label 1), 4 liked items held out, and 3 train rows
    for items of the other group that they did not like (label 0).
    """
    rng = np.random.default_rng(0)
    n_users, n_items = 40, 20
    train_rows, heldout = [], {}
    t = 0.0
    for u in range(n_users):
        liked = np.arange(0, 10) if u < 20 else np.arange(10, 20)
        other = np.arange(10, 20) if u < 20 else np.arange(0, 10)
        liked = rng.permutation(liked)
        for i in liked[:6]:
            train_rows.append((u, int(i), t, 1))
            t += 1.0
        for i in rng.permutation(other)[:3]:
            train_rows.append((u, int(i), t, 0))
            t += 1.0
        heldout[u] = {int(i) for i in liked[6:]}
    train_df = pd.DataFrame(train_rows, columns=["user_idx", "item_idx", "timestamp", "label"])
    train_df = train_df.sample(frac=1.0, random_state=0).reset_index(drop=True)
    return {"n_users": n_users, "n_items": n_items, "train_df": train_df, "heldout": heldout}
