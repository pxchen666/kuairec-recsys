"""Build static user and video features for the phase-2 two-tower model.

Usage:
    uv run python scripts/prepare_features.py --config configs/phase1.yaml

Every array is aligned with the ids used by prepare_data.py: row i of an item array
describes item_idx i, and row i of a user array describes user_idx i.

Outputs (in data.processed_dir):
    features.npz            the feature arrays (see FEATURE NAMES below)
    features_meta.json      embedding-table sizes and how many values were missing
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.config import load_config
from recsys.data.features import (
    bucketize,
    encode_categories,
    first_row_per_video,
    load_item_categories,
    load_item_daily_static,
    load_user_features,
    multi_hot,
)
from recsys.data.load import find_data_dir, load_interactions_cached
from recsys.data.preprocess import build_id_map

# Video length buckets, in seconds.
DURATION_EDGES_SECONDS = [5, 10, 15, 30, 60, 120, 300]

ITEM_CATEGORICAL = ["author_id", "upload_type", "video_type"]

USER_CATEGORICAL = [
    "user_active_degree",
    "is_lowactive_period",
    "is_live_streamer",
    "is_video_author",
    "follow_user_num_range",
    "fans_user_num_range",
    "friend_user_num_range",
    "register_days_range",
] + [f"onehot_feat{i}" for i in range(18)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase1.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)["data"]

    data_dir = find_data_dir(cfg["raw_dir"])
    big = load_interactions_cached(data_dir / "big_matrix.csv", cfg["interim_dir"])
    user_map = build_id_map(big["user_id"])
    item_map = build_id_map(big["video_id"])

    # ---- items: one row per item_idx, in item_idx order ----
    items = pd.DataFrame({"video_id": sorted(item_map, key=item_map.get)})
    categories = load_item_categories(data_dir / "item_categories.csv")
    static = first_row_per_video(load_item_daily_static(data_dir / "item_daily_features.csv"))
    items = items.merge(categories, on="video_id", how="left")
    items = items.merge(static.drop(columns="date"), on="video_id", how="left")
    assert (items["video_id"].map(item_map).to_numpy() == np.arange(len(item_map))).all()

    category_lists = [feat if isinstance(feat, list) else [] for feat in items["feat"]]
    n_categories = max(c for feat in category_lists for c in feat) + 1

    arrays: dict[str, np.ndarray] = {
        "item_categories": multi_hot(category_lists, n_categories),
        "item_duration": bucketize(items["video_duration"] / 1000.0, DURATION_EDGES_SECONDS),
    }
    sizes: dict[str, int] = {
        "item_categories": n_categories,
        "item_duration": len(DURATION_EDGES_SECONDS) + 2,
    }
    for col in ITEM_CATEGORICAL:
        codes, vocab = encode_categories(items[col])
        arrays[f"item_{col}"] = codes
        sizes[f"item_{col}"] = len(vocab) + 1

    # ---- users: one row per user_idx, in user_idx order ----
    users = pd.DataFrame({"user_id": sorted(user_map, key=user_map.get)})
    users = users.merge(
        load_user_features(data_dir / "user_features.csv"), on="user_id", how="left"
    )
    assert (users["user_id"].map(user_map).to_numpy() == np.arange(len(user_map))).all()

    user_columns = []
    user_sizes = []
    for col in USER_CATEGORICAL:
        codes, vocab = encode_categories(users[col])
        user_columns.append(codes)
        user_sizes.append(len(vocab) + 1)
    arrays["user_categorical"] = np.stack(user_columns, axis=1)

    # ---- save ----
    out_dir = Path(cfg["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "features.npz", **arrays)

    meta = {
        "n_users": len(user_map),
        "n_items": len(item_map),
        "item_feature_sizes": sizes,
        "user_categorical_columns": USER_CATEGORICAL,
        "user_categorical_sizes": user_sizes,
        "duration_edges_seconds": DURATION_EDGES_SECONDS,
        "missing": {
            "items_without_categories": int((arrays["item_categories"].sum(axis=1) == 0).sum()),
            "item_duration": int((arrays["item_duration"] == 0).sum()),
            **{f"item_{c}": int((arrays[f"item_{c}"] == 0).sum()) for c in ITEM_CATEGORICAL},
            "user_categorical_cells": int((arrays["user_categorical"] == 0).sum()),
        },
    }
    (out_dir / "features_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(json.dumps(meta["item_feature_sizes"], indent=2))
    print("user columns:", len(USER_CATEGORICAL), "| largest vocabulary:", max(user_sizes))
    print("missing (code 0):", json.dumps(meta["missing"]))
    for name, arr in arrays.items():
        print(f"{name:18s} shape={arr.shape} dtype={arr.dtype}")
    print(f"saved to {out_dir}/features.npz")


if __name__ == "__main__":
    main()
