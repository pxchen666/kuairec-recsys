import numpy as np
import pandas as pd
import pytest

from recsys.data.split import temporal_split


def make_df(n: int, seed: int = 0) -> pd.DataFrame:
    """n rows with distinct timestamps, in shuffled order."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    return pd.DataFrame(
        {
            "row_id": order,
            "user_idx": rng.integers(0, 50, size=n),
            "item_idx": rng.integers(0, 200, size=n),
            "timestamp": 1_593_000_000.0 + order * 7.0,
        }
    )


def test_every_row_lands_in_exactly_one_split():
    df = make_df(1000)
    train, val, _ = temporal_split(df, val_fraction=0.1)
    assert len(train) + len(val) == len(df)
    assert sorted(pd.concat([train, val])["row_id"]) == list(range(1000))


def test_train_is_strictly_before_val():
    df = make_df(1000)
    train, val, cutoff = temporal_split(df, val_fraction=0.2)
    assert train["timestamp"].max() < cutoff <= val["timestamp"].min()


@pytest.mark.parametrize("val_fraction", [0.1, 0.2, 0.5])
def test_val_fraction_is_respected(val_fraction):
    df = make_df(2000, seed=1)
    _, val, _ = temporal_split(df, val_fraction=val_fraction)
    assert len(val) / len(df) == pytest.approx(val_fraction, abs=0.01)


def test_equal_timestamps_are_never_separated():
    df = pd.DataFrame({"timestamp": [1.0, 2.0, 3.0, 3.0, 3.0, 3.0, 4.0, 5.0]})
    train, val, _ = temporal_split(df, val_fraction=0.5)
    assert len(train) + len(val) == 8
    assert set(train["timestamp"]).isdisjoint(set(val["timestamp"]))


def test_outputs_have_fresh_index_and_input_is_untouched():
    df = make_df(100)
    before = df.copy()
    train, val, _ = temporal_split(df, val_fraction=0.3)
    assert list(train.index) == list(range(len(train)))
    assert list(val.index) == list(range(len(val)))
    pd.testing.assert_frame_equal(df, before)
