import numpy as np
import pandas as pd

from recsys.data.preprocess import add_label, apply_id_maps, build_id_map, clean_interactions


def test_clean_keeps_valid_rows(raw_df):
    out = clean_interactions(raw_df)
    pd.testing.assert_frame_equal(out, raw_df)


def test_clean_drops_missing_watch_ratio(raw_df):
    raw_df.loc[2, "watch_ratio"] = np.nan
    out = clean_interactions(raw_df)
    assert len(out) == 7
    assert out["watch_ratio"].notna().all()


def test_clean_timestamp_requirement(raw_df):
    raw_df.loc[[0, 5], "timestamp"] = np.nan
    assert len(clean_interactions(raw_df, require_timestamp=True)) == 6
    assert len(clean_interactions(raw_df, require_timestamp=False)) == 8


def test_clean_drops_exact_duplicates(raw_df):
    doubled = pd.concat([raw_df, raw_df.iloc[[1, 4]]], ignore_index=True)
    out = clean_interactions(doubled)
    assert len(out) == 8


def test_clean_keeps_earliest_row_per_user_video_pair(raw_df):
    # User 14 watches video 148 two more times: once later and once earlier than the first row.
    # The earlier view is appended last, so "keep the first row in file order" is not enough.
    later = raw_df.iloc[[0]].assign(timestamp=1593899999.0, watch_ratio=3.0)
    earlier = raw_df.iloc[[0]].assign(timestamp=1593800000.0, watch_ratio=0.25)
    df = pd.concat([raw_df, later, earlier], ignore_index=True)
    out = clean_interactions(df)
    assert len(out) == 8
    pair = out[(out["user_id"] == 14) & (out["video_id"] == 148)]
    assert len(pair) == 1
    assert pair["timestamp"].iloc[0] == 1593800000.0
    assert pair["watch_ratio"].iloc[0] == 0.25


def test_clean_resets_index(raw_df):
    raw_df.loc[0, "watch_ratio"] = np.nan
    out = clean_interactions(raw_df)
    assert list(out.index) == list(range(7))


def test_clean_does_not_mutate_input(raw_df):
    raw_df.loc[0, "watch_ratio"] = np.nan
    before = raw_df.copy()
    clean_interactions(raw_df)
    pd.testing.assert_frame_equal(raw_df, before)


def test_add_label_threshold_is_inclusive():
    df = pd.DataFrame({"watch_ratio": [0.0, 1.99, 2.0, 2.01, 7.5]})
    out = add_label(df, threshold=2.0)
    assert out["label"].tolist() == [0, 0, 1, 1, 1]
    assert out["label"].dtype == np.int8


def test_add_label_custom_threshold(raw_df):
    out = add_label(raw_df, threshold=1.0)
    assert out["label"].tolist() == [0, 1, 1, 0, 0, 1, 0, 1]


def test_add_label_does_not_mutate_input(raw_df):
    add_label(raw_df)
    assert "label" not in raw_df.columns


def test_build_id_map():
    assert build_id_map([30, 10, 30, 20]) == {10: 0, 20: 1, 30: 2}


def test_build_id_map_accepts_series(raw_df):
    mapping = build_id_map(raw_df["video_id"])
    assert mapping == {148: 0, 183: 1, 3649: 2, 5262: 3, 8234: 4}


def test_apply_id_maps(raw_df):
    user_map = build_id_map(raw_df["user_id"])
    item_map = build_id_map(raw_df["video_id"])
    out = apply_id_maps(raw_df, user_map, item_map)
    assert out["user_idx"].tolist() == [0, 0, 0, 1, 1, 2, 2, 2]
    assert out["item_idx"].tolist() == [0, 1, 2, 0, 3, 1, 0, 4]
    assert out["user_idx"].dtype == np.int64
    assert out["item_idx"].dtype == np.int64
    assert "user_idx" not in raw_df.columns


def test_apply_id_maps_drops_unknown_ids(raw_df):
    user_map = {14: 0, 19: 1}  # user 21 is unknown
    item_map = {148: 0, 183: 1, 3649: 2}  # video 5262 is unknown
    out = apply_id_maps(raw_df, user_map, item_map)
    assert len(out) == 4
    assert list(out.index) == [0, 1, 2, 3]
    assert out["user_idx"].tolist() == [0, 0, 0, 1]
    assert out["item_idx"].tolist() == [0, 1, 2, 0]
