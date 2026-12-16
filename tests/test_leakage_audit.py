import numpy as np
import pandas as pd

from src.classification.leakage_audit import (ROOM_CHANGED, STATUS_GAP, TARGET, add_probe_columns,
                                              category_rate_scores, column_status, repeated_rows,
                                              single_column_scores)
from src.data.loader import load_config


def test_probe_columns_measure_the_status_date_and_room_change():
    df = pd.DataFrame({"ArrivalDateYear": [2016, 2016], "ArrivalDateMonth": ["March", "March"],
                       "ArrivalDateDayOfMonth": [10, 10],
                       "ReservationStatusDate": ["2016-03-01", "2016-03-13"],
                       "ReservedRoomType": ["A", "A"], "AssignedRoomType": ["A", "D"]})
    out = add_probe_columns(df)
    assert out[STATUS_GAP].tolist() == [-9, 3]  # canceled before arrival, checked out after
    assert out[ROOM_CHANGED].tolist() == [0, 1]


def test_column_status_follows_the_config():
    config = load_config()
    assert column_status("LeadTime", config) == "strict"
    assert column_status("DepositType", config) == "relaxed only"
    assert column_status("ReservationStatus", config) == "dropped"
    assert column_status(STATUS_GAP, config) == "derived from dropped"


def test_category_rates_are_smoothed_and_unseen_categories_get_the_base_rate():
    train = pd.Series(["a", "a", "b", "b"])
    y = pd.Series([1, 1, 0, 0])
    scores = category_rate_scores(train, y, pd.Series(["a", "b", "new"]), smoothing=2)
    assert scores[0] == (2 + 2 * 0.5) / (2 + 2)   # 0.75, pulled towards 0.5
    assert scores[1] == (0 + 2 * 0.5) / (2 + 2)   # 0.25
    assert scores[2] == 0.5


def test_a_column_that_copies_the_target_scores_perfectly():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    frame = pd.DataFrame({"leak": y * 10, "noise": rng.normal(size=400), TARGET: y})
    train, val = frame.iloc[:300], frame.iloc[300:]
    assert single_column_scores(train, val, "leak") == (1.0, 1.0)
    roc, _ = single_column_scores(train, val, "noise")
    assert roc < 0.7


def test_repeated_rows_counts_matches_and_label_agreement():
    train = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"], TARGET: [1, 1, 0]})
    other = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"], TARGET: [0, 0, 1]})
    result = repeated_rows(train, other, ["a", "b"])
    assert result["repeated_rows"] == 2 and result["rows"] == 3
    assert result["label_agreement"] == 0.5  # (1, x) disagrees, (2, y) agrees
