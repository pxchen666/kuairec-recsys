"""Cleaning, labelling and id remapping of raw interactions.

Every function returns a new DataFrame and must leave its input unchanged.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


def clean_interactions(df: pd.DataFrame, require_timestamp: bool = True) -> pd.DataFrame:
    """Remove rows that cannot be used.

    - Drop rows whose `watch_ratio` is missing.
    - If `require_timestamp`, also drop rows whose `timestamp` is missing
      (needed for the big matrix, which is split by time; not needed for the small matrix).
    - Drop exact duplicate rows.

    Returns a new DataFrame with a fresh 0..n-1 index.
    """
    raise NotImplementedError("clean_interactions")


def add_label(df: pd.DataFrame, threshold: float = 2.0) -> pd.DataFrame:
    """Add an int8 column `label`: 1 if watch_ratio >= threshold, else 0."""
    out = df.copy()
    x = (out["watch_ratio"] >= threshold).astype('int8')
    out["label"] = x
    return out


def build_id_map(ids: Iterable[int]) -> dict[int, int]:
    """Map raw ids to contiguous indices 0..n-1, assigned in ascending order of raw id.

    Example: [30, 10, 30, 20] -> {10: 0, 20: 1, 30: 2}
    """
    raise NotImplementedError("build_id_map")


def apply_id_maps(
    df: pd.DataFrame, user_map: dict[int, int], item_map: dict[int, int]
) -> pd.DataFrame:
    """Add int64 columns `user_idx` and `item_idx` using the maps.

    Rows whose user_id or video_id is absent from the maps are dropped.
    Returns a new DataFrame with a fresh 0..n-1 index.
    """
    raise NotImplementedError("apply_id_maps")
