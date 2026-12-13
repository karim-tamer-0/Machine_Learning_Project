# M2
import pandas as pd
# M2
import pytest
# M2
from src.Preprocessing.Regression.features_M2 import (
# M2
    FEATURE_GROUP_COLUMNS,
# M2
    add_engineered_features,
# M2
    resolve_feature_groups,
# M2
    select_feature_groups,
# M2
)
# M2
def _source_frame():
# M2
    return pd.DataFrame({
# M2
        "Adults": [2, 2],
# M2
        "Children": [0, 1],
# M2
        "Babies": [0, 0],
# M2
        "StaysInWeekendNights": [0, 1],
# M2
        "StaysInWeekNights": [0, 1],
# M2
        "ArrivalDateYear": [2020, 2020],
# M2
        "ArrivalDateMonth": [1, 1],
# M2
        "ArrivalDateDayOfMonth": [1, 3],
# M2
        "LeadTime": [0, 10],
# M2
    })
# M2
def test_all_groups_add_expected_columns_and_row_wise_values():
# M2
    frame = add_engineered_features(_source_frame(), "A,B,C,D")
# M2
    expected_columns = [column for group in ("A", "B", "C", "D")
# M2
                        for column in FEATURE_GROUP_COLUMNS[group]]
# M2
    for column in expected_columns:
# M2
        assert column in frame.columns
# M2
    assert frame.loc[0, "total_guests"] == 2
# M2
    assert frame.loc[0, "total_nights"] == 0
# M2
    assert frame.loc[0, "weekend_night_share"] == 0.0
# M2
    assert frame.loc[0, "has_children"] == 0
# M2
    assert frame.loc[1, "total_guests"] == 3
# M2
    assert frame.loc[1, "total_nights"] == 2
# M2
    assert frame.loc[1, "weekend_night_share"] == pytest.approx(0.5)
# M2
    assert frame.loc[1, "has_children"] == 1
# M2
    assert frame.loc[1, "arrival_dow"] == 4
# M2
    assert frame.loc[1, "arrival_dayofyear"] == 3
# M2
    assert frame.loc[1, "arrival_is_weekend"] == 0
# M2
    assert frame.loc[1, "departure_dow"] == 6
# M2
    assert frame.loc[1, "departure_dayofyear"] == 5
# M2
    assert frame.loc[1, "stay_spans_weekend"] == 1
# M2
    assert frame.loc[1, "booking_month"] == 12
# M2
    assert frame.loc[1, "booking_dow"] == 1
# M2
def test_groups_are_switchable_and_selected_columns_follow_the_switch():
# M2
    frame = add_engineered_features(_source_frame(), ["A"])
# M2
    selected = select_feature_groups(frame, ["A"])
# M2
    assert set(FEATURE_GROUP_COLUMNS["A"]).issubset(selected.columns)
# M2
    assert "arrival_dow" not in selected.columns
# M2
    assert "departure_dow" not in selected.columns
# M2
    assert "booking_month" not in selected.columns
# M2
def test_unknown_group_is_rejected():
# M2
    with pytest.raises(ValueError, match="Unknown engineered feature groups"):
# M2
        resolve_feature_groups("A,E")
# M2
def test_unbuildable_arrival_date_raises():
# M2
    frame = _source_frame()
# M2
    frame.loc[0, "ArrivalDateMonth"] = 13
# M2
    with pytest.raises(ValueError, match="Could not build arrival date"):
# M2
        add_engineered_features(frame, "B")
