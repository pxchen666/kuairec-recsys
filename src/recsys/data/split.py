"""Train / validation split of the big matrix."""

from __future__ import annotations

import pandas as pd


def temporal_split(
    df: pd.DataFrame, val_fraction: float = 0.1
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Global temporal split on the `timestamp` column.

    Pick a cutoff time so that about `val_fraction` of the rows (the latest ones) fall at or
    after it. Rows with timestamp < cutoff go to train, rows with timestamp >= cutoff go to val.

    The input is not assumed to be sorted. Every input row ends up in exactly one of the outputs.

    Returns:
        (train, val, cutoff), each DataFrame with a fresh 0..n-1 index.
    """
    cutoff = df["timestamp"].quantile(1 - val_fraction)
    train = df[df["timestamp"] < cutoff]
    val = df[df["timestamp"] >= cutoff]
    train = train.reset_index(drop=True)
    val = val.reset_index(drop=True)
    return train, val, cutoff
