import numpy as np
import pandas as pd

from src.classification.error_analysis import (OUTCOMES, confident_errors, outcome_labels,
                                               outcome_profiles, segment_table, source_column)

CATEGORICAL = ["MarketSegment", "Meal", "Agent"]


def test_source_column_groups_one_hot_columns():
    assert source_column("MarketSegment_Online TA", CATEGORICAL) == "MarketSegment"
    assert source_column("Agent_infrequent_sklearn", CATEGORICAL) == "Agent"
    assert source_column("LeadTime", CATEGORICAL) == "LeadTime"
    assert source_column("total_nights", CATEGORICAL) == "total_nights"


def test_outcome_labels():
    y = [1, 0, 1, 0]
    pred = [1, 1, 0, 0]
    assert list(outcome_labels(y, pred)) == ["TP", "FP", "FN", "TN"]


def _frame():
    # segment A: 4 canceled (3 caught, 1 missed), 4 kept (1 false alarm)
    # segment B: 2 canceled (both missed), 2 kept (none flagged)
    outcomes = ["TP", "TP", "TP", "FN", "FP", "TN", "TN", "TN", "FN", "FN", "TN", "TN"]
    return pd.DataFrame({"seg": ["A"] * 8 + ["B"] * 4, "outcome": outcomes,
                         "probability": np.linspace(0.9, 0.1, 12),
                         "LeadTime": np.arange(12), "y": [int(o in ("TP", "FN")) for o in outcomes]})


def test_segment_table_rates():
    table = segment_table(_frame(), ["seg"], min_size=1).set_index("value")
    a, b = table.loc["A"], table.loc["B"]
    assert a["n"] == 8 and a["cancel_rate"] == 0.5
    assert a["recall"] == 0.75 and a["fn_rate"] == 0.25
    assert a["precision"] == 0.75 and a["fp_rate"] == 0.25
    assert b["fn_rate"] == 1.0 and b["fp_rate"] == 0.0 and np.isnan(b["precision"])


def test_small_segments_are_skipped():
    assert segment_table(_frame(), ["seg"], min_size=5)["value"].tolist() == ["A"]


def test_outcome_profiles_and_confident_errors():
    frame = _frame()
    profiles = outcome_profiles(frame, ["LeadTime"])
    assert list(profiles.index) == OUTCOMES
    assert profiles.loc["FN", "n"] == 3
    for col in ["MarketSegment", "DistributionChannel", "CustomerType", "Agent",
                "ArrivalDateMonth", "ADR", "PreviousCancellations"]:
        frame[col] = 0
    errors = confident_errors(frame, k=2)
    assert list(errors["outcome"]) == ["FP", "FN", "FN"][: len(errors)]
    fn = errors[errors["outcome"] == "FN"]["probability"]
    assert fn.is_monotonic_increasing  # lowest probability (most confident miss) first
