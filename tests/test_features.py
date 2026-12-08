import numpy as np
import pandas as pd
import pytest

from recsys.data.features import bucketize, encode_categories, first_row_per_video, multi_hot

# ---------------------------------------------------------------- first_row_per_video


@pytest.fixture
def daily() -> pd.DataFrame:
    # Video 7 appears on three days, listed out of order; video 3 on one day.
    return pd.DataFrame(
        {
            "video_id": [7, 3, 7, 7],
            "date": [20200706, 20200801, 20200705, 20200707],
            "author_id": [11, 22, 11, 11],
            "video_duration": [5000.0, 8000.0, 5000.0, 5000.0],
        }
    )


def test_first_row_per_video_keeps_earliest_date(daily):
    out = first_row_per_video(daily)
    assert len(out) == 2
    row7 = out[out["video_id"] == 7]
    assert row7["date"].iloc[0] == 20200705


def test_first_row_per_video_sorted_with_fresh_index(daily):
    out = first_row_per_video(daily)
    assert out["video_id"].tolist() == [3, 7]
    assert list(out.index) == [0, 1]
    assert list(out.columns) == list(daily.columns)


def test_first_row_per_video_does_not_mutate_input(daily):
    before = daily.copy()
    first_row_per_video(daily)
    pd.testing.assert_frame_equal(daily, before)


# ---------------------------------------------------------------- bucketize


def test_bucketize_docstring_example():
    out = bucketize(pd.Series([5, 10, 59.9, 60, 1000, np.nan]), [10, 60])
    assert out.tolist() == [1, 2, 2, 3, 3, 0]
    assert out.dtype == np.int64


def test_bucketize_accepts_numpy_and_all_missing():
    assert bucketize(np.array([np.nan, np.nan]), [1.0]).tolist() == [0, 0]
    assert bucketize(np.array([-1.0, 0.5, 2.0]), [0.0, 1.0]).tolist() == [1, 2, 3]


# ---------------------------------------------------------------- encode_categories


def test_encode_categories_builds_sorted_vocab():
    codes, vocab = encode_categories(pd.Series(["b", "a", np.nan, "b"]))
    assert vocab == {"a": 1, "b": 2}
    assert codes.tolist() == [2, 1, 0, 2]
    assert codes.dtype == np.int64


def test_encode_categories_numeric_values():
    codes, vocab = encode_categories(pd.Series([30, 10, 30, 20]))
    assert vocab == {10: 1, 20: 2, 30: 3}
    assert codes.tolist() == [3, 1, 3, 2]


def test_encode_categories_with_given_vocab_maps_unknown_to_zero():
    codes, vocab = encode_categories(pd.Series(["a", "c", np.nan]), vocab={"a": 1, "b": 2})
    assert codes.tolist() == [1, 0, 0]
    assert vocab == {"a": 1, "b": 2}


def test_encode_categories_does_not_mutate_input():
    values = pd.Series(["x", np.nan, "y"])
    before = values.copy()
    encode_categories(values)
    pd.testing.assert_series_equal(values, before)


# ---------------------------------------------------------------- multi_hot


def test_multi_hot():
    out = multi_hot([[8], [27, 9], []], n_columns=31)
    assert out.shape == (3, 31)
    assert out.dtype == np.float32
    assert out.sum(axis=1).tolist() == [1.0, 2.0, 0.0]
    assert out[0, 8] == 1.0
    assert out[1, 27] == 1.0 and out[1, 9] == 1.0


def test_multi_hot_repeated_category_counts_once():
    out = multi_hot([[2, 2]], n_columns=4)
    assert out.tolist() == [[0.0, 0.0, 1.0, 0.0]]
