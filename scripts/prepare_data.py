"""Build the processed dataset: raw CSVs -> train / val / test_full parquet files + meta.json.

Usage:
    uv run python scripts/prepare_data.py --config configs/phase1.yaml

Outputs (in data.processed_dir):
    train.parquet      big matrix, before the time cutoff   (model training)
    val.parquet        big matrix, at/after the time cutoff (model selection)
    test_full.parquet  small matrix, fully observed         (final offline evaluation)
    meta.json          sizes, threshold, cutoff, positive rates
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from recsys.config import load_config
from recsys.data.load import find_data_dir, load_interactions_cached
from recsys.data.preprocess import add_label, apply_id_maps, build_id_map, clean_interactions
from recsys.data.split import temporal_split

KEEP_COLUMNS = ["user_idx", "item_idx", "timestamp", "watch_ratio", "label"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase1.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)["data"]

    data_dir = find_data_dir(cfg["raw_dir"])
    big = load_interactions_cached(data_dir / "big_matrix.csv", cfg["interim_dir"])
    small = load_interactions_cached(data_dir / "small_matrix.csv", cfg["interim_dir"])
    print(f"raw rows: big={len(big):,} small={len(small):,}")

    threshold = cfg["positive_threshold"]
    big = add_label(clean_interactions(big, require_timestamp=True), threshold)
    small = add_label(clean_interactions(small, require_timestamp=False), threshold)

    # The big matrix contains every user and video of the small matrix,
    # so the id maps are built from the big matrix alone.
    user_map = build_id_map(big["user_id"])
    item_map = build_id_map(big["video_id"])
    big = apply_id_maps(big, user_map, item_map)
    small = apply_id_maps(small, user_map, item_map)

    train, val, cutoff = temporal_split(big, cfg["val_fraction"])

    out_dir = Path(cfg["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {"train": train, "val": val, "test_full": small}
    for name, df in splits.items():
        df[KEEP_COLUMNS].to_parquet(out_dir / f"{name}.parquet", index=False)

    meta = {
        "n_users": len(user_map),
        "n_items": len(item_map),
        "positive_threshold": threshold,
        "val_fraction": cfg["val_fraction"],
        "cutoff_timestamp": float(cutoff),
        "splits": {
            name: {
                "rows": len(df),
                "users": int(df["user_idx"].nunique()),
                "items": int(df["item_idx"].nunique()),
                "positive_rate": float(df["label"].mean()),
            }
            for name, df in splits.items()
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    print(f"saved to {out_dir}/")


if __name__ == "__main__":
    main()
