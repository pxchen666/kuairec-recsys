"""Static user and video features for the phase-2 two-tower model.

Only attributes that are known when a video is uploaded (or when a user signs up) are used.
Daily statistics such as play counts are left out: they change over time, and using values
recorded after the train/validation cutoff would leak future information into training.

The loaders at the top of this file are provided. The four functions below them are yours.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

ITEM_STATIC_COLUMNS = [
    "video_id",
    "date",
    "author_id",
    "video_type",
    "upload_type",
    "video_duration",
]


def load_item_categories(csv_path: str | Path) -> pd.DataFrame:
    """Columns video_id and feat, where feat is a list of category ids, e.g. [27, 9]."""
    df = pd.read_csv(csv_path)
    df["feat"] = df["feat"].map(ast.literal_eval)
    return df


def load_item_daily_static(csv_path: str | Path) -> pd.DataFrame:
    """The columns of item_daily_features.csv that describe the video itself, one row per day."""
    return pd.read_csv(csv_path, usecols=ITEM_STATIC_COLUMNS)


def load_user_features(csv_path: str | Path) -> pd.DataFrame:
    return pd.read_csv(csv_path)


# ---------------------------------------------------------------------------------------------
# Your code starts here.
# ---------------------------------------------------------------------------------------------


def first_row_per_video(daily: pd.DataFrame) -> pd.DataFrame:
    """Keep, for each video_id, the row with the earliest `date`.

    item_daily_features.csv has one row per video per day. The static attributes (author,
    upload type, duration, ...) repeat on every row, so one row per video is enough.

    The input is not assumed to be sorted. Returns one row per video_id, sorted by video_id,
    with the same columns as the input and a fresh 0..n-1 index. The input is not modified.
    """
    return (
        daily.sort_values(["video_id", "date"])
        .drop_duplicates(subset="video_id", keep="first")
        .reset_index(drop=True)
    )


def bucketize(values: pd.Series | np.ndarray, edges: Sequence[float]) -> np.ndarray:
    """Turn a numeric column into bucket numbers, so it can be fed to an embedding table.

    `edges` are sorted ascending: e_1 < e_2 < ... < e_m. The buckets are
        0       missing value (NaN)
        1       v < e_1
        2       e_1 <= v < e_2
        ...
        m + 1   v >= e_m
    Example: edges [10, 60], values [5, 10, 59.9, 60, 1000, NaN] -> [1, 2, 2, 3, 3, 0].

    Returns an int64 array with one bucket number per value.
    """
    values = np.asarray(values, dtype=float)
    buckets = np.digitize(values, edges) + 1
    buckets[np.isnan(values)] = 0
    return buckets.astype(np.int64)


def encode_categories(values: pd.Series, vocab: dict | None = None) -> tuple[np.ndarray, dict]:
    """Map categorical values to integer codes for an embedding table.

    Code 0 is reserved for "missing or unknown".
    - If `vocab` is None, build it from the distinct non-missing values: sorted ascending,
      they get codes 1, 2, ..., K. Example: ["b", "a", NaN, "b"] -> vocab {"a": 1, "b": 2}.
    - If `vocab` is given, use it as is.
    Values that are missing (NaN) or not in the vocabulary get code 0.

    Returns (codes, vocab): codes is an int64 array with one code per value.
    The input is not modified.
    """
    if vocab is None:
        vocab = {v: i for i, v in enumerate(sorted(values.dropna().unique()), start=1)}
    codes = values.map(vocab).fillna(0).astype(np.int64).to_numpy()
    return codes, vocab


def multi_hot(lists: Sequence[Sequence[int]], n_columns: int) -> np.ndarray:
    """One row per list, one column per category: 1.0 where the category is in the list.

    A video can belong to several categories, e.g. [27, 9]. Row i of the result has 1.0 in
    every column listed in lists[i] and 0.0 elsewhere. An empty list gives a row of zeros;
    a category listed twice still gives 1.0.

    Returns a float32 array of shape (len(lists), n_columns).
    """
    result = np.zeros((len(lists), n_columns), dtype=np.float32)
    for i, cats in enumerate(lists):
        result[i, cats] = 1.0
    return result
