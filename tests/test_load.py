"""Tests for the provided loader. These pass before you write any code."""

import pandas as pd
import pytest

from recsys.data.load import (
    INTERACTION_COLUMNS,
    find_data_dir,
    load_interactions,
    load_interactions_cached,
)

RAW_CSV = """user_id,video_id,play_duration,video_duration,time,date,timestamp,watch_ratio
0,3649,13838,10867,2020-07-05 00:08:23.438,20200705,1593878903.438,1.273396521578173
0,9598,13665,10984,2020-07-05 00:13:41.297,20200705,1593879221.297,1.244082301529497
1,5262,851,7908,,,,0.107612544258978
"""


@pytest.fixture
def raw_root(tmp_path):
    data_dir = tmp_path / "KuaiRec 2.0" / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "big_matrix.csv").write_text(RAW_CSV, encoding="utf-8")
    return tmp_path


def test_find_data_dir(raw_root):
    assert find_data_dir(raw_root) == raw_root / "KuaiRec 2.0" / "data"


def test_find_data_dir_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_data_dir(tmp_path)


def test_load_interactions(raw_root):
    df = load_interactions(find_data_dir(raw_root) / "big_matrix.csv")
    assert list(df.columns) == INTERACTION_COLUMNS
    assert len(df) == 3
    assert df["timestamp"].isna().sum() == 1
    assert df["watch_ratio"].iloc[0] == pytest.approx(1.273396521578173)


def test_load_interactions_cached_roundtrip(raw_root, tmp_path):
    csv_path = find_data_dir(raw_root) / "big_matrix.csv"
    cache_dir = tmp_path / "interim"
    first = load_interactions_cached(csv_path, cache_dir)
    assert (cache_dir / "big_matrix.parquet").exists()
    second = load_interactions_cached(csv_path, cache_dir)
    pd.testing.assert_frame_equal(first, second)
