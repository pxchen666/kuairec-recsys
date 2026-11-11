"""Raw KuaiRec loading. I/O only: no cleaning, labelling or splitting happens here.

big_matrix.csv and small_matrix.csv share one schema:
    user_id, video_id, play_duration, video_duration, time, date, timestamp, watch_ratio
`time` and `date` are string renderings of `timestamp`, so they are not loaded.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

INTERACTION_COLUMNS = [
    "user_id",
    "video_id",
    "play_duration",
    "video_duration",
    "timestamp",
    "watch_ratio",
]


def find_data_dir(raw_root: str | Path) -> Path:
    """Return the folder under `raw_root` that contains big_matrix.csv.

    The name of the unzipped top-level folder differs between KuaiRec releases,
    so we search for the file instead of hard-coding a path.
    """
    hits = sorted(Path(raw_root).rglob("big_matrix.csv"))
    if not hits:
        raise FileNotFoundError(
            f"big_matrix.csv not found under {raw_root}. Run `bash scripts/download_data.sh` first."
        )
    return hits[0].parent


def load_interactions(csv_path: str | Path, nrows: int | None = None) -> pd.DataFrame:
    """Load one interaction matrix (big or small) with the columns in INTERACTION_COLUMNS.

    `nrows` reads only the first rows, which is handy for quick experiments.
    """
    df = pd.read_csv(csv_path, usecols=INTERACTION_COLUMNS, nrows=nrows)
    return df[INTERACTION_COLUMNS]


def load_interactions_cached(csv_path: str | Path, cache_dir: str | Path) -> pd.DataFrame:
    """Like `load_interactions`, but keeps a parquet copy so later runs skip CSV parsing."""
    csv_path = Path(csv_path)
    cache_dir = Path(cache_dir)
    cache_path = cache_dir / f"{csv_path.stem}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)
    df = load_interactions(csv_path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    return df
