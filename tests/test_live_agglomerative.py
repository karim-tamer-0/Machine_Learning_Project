import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from src.clustering import live_agglomerative as la
from src.Preprocessing.Clustering import agglomerative_preprocessing as ap


@pytest.fixture(scope="module")
def prep():
    scaler = StandardScaler().fit(np.random.default_rng(0).normal(5, 2, size=(50, 4)))
    return {
        "caps": {"LeadTime": 100.0, "ADR": 200.0, "TotalNights": 14.0},
        "selected_transforms": {"LeadTime": "sqrt", "TotalNights": "log1p"},
        "yeo_johnson_transformers": {}, "numeric_scaler": scaler,
        "grouping_info": {
            "meal_levels": {"BB": 0.6, "HB": 0.4}, "market_segment_levels": {"Direct": 0.5, "Online TA": 0.5},
            "room_levels": {"A": 0.9, "Other": 0.1}, "customer_type_levels": {"Transient": 0.7, "Contract": 0.3},
            "country_levels": {"FRA": 0.3, "Other": 0.2, "PRT": 0.5},
            "top_countries_frequency_order": ["PRT", "FRA"]},
        "month_stats": {"var_sin": 0.5, "var_cos": 0.5, "var_sum": 1.0},
    }


COLUMNS = (["LeadTime", "ADR", "Adults", "TotalNights", "HasChildren", "HasWeekendNight", "month_sin", "month_cos"]
           + ["Meal_BB", "Meal_HB", "MarketSegment_Direct", "MarketSegment_Online TA", "ReservedRoomType_A",
              "ReservedRoomType_Other", "CustomerType_Contract", "CustomerType_Transient", "Country_FRA",
              "Country_Other", "Country_PRT"])


def booking(**changes):
    base = dict(lead_time=50, adr=100.0, adults=2, children=0, babies=0, weekend_nights=1, week_nights=2,
                arrival_month="July", meal="BB", market_segment="Online TA", reserved_room_type="A",
                customer_type="Transient", country="PRT")
    return {**base, **changes}


def encode(prep, **changes):
    frame = la.booking_to_frame(booking(**changes))
    return la.encode_frame(prep, frame, COLUMNS, "variance_matched").iloc[0]


def test_columns_follow_the_training_order(prep):
    row = encode(prep)
    assert list(row.index) == COLUMNS and np.isfinite(row.to_numpy()).all()


def test_flags(prep):
    assert encode(prep, children=0, babies=1)["HasChildren"] == 1
    assert encode(prep, children=0, babies=0)["HasChildren"] == 0
    assert encode(prep, weekend_nights=0)["HasWeekendNight"] == 0
    assert encode(prep, weekend_nights=2)["HasWeekendNight"] == 1


def test_categories_are_one_hot_and_rare_values_group(prep):
    row = encode(prep, country="PRT", reserved_room_type="A")
    assert row["Country_PRT"] > 0 and row["Country_FRA"] == 0 and row["ReservedRoomType_A"] > 0
    odd = encode(prep, country="ZZZ", reserved_room_type="Q", meal="FB")
    assert odd["Country_Other"] > 0 and odd["ReservedRoomType_Other"] > 0
    assert odd["Meal_HB"] > 0 and odd["Meal_BB"] == 0  # FB is merged into HB like in training
    assert encode(prep, country="")["Country_Other"] > 0  # no country entered


def test_extremes_are_capped_like_in_training(prep):
    assert encode(prep, adr=5000.0)["ADR"] == pytest.approx(encode(prep, adr=200.0)["ADR"])
    assert encode(prep, lead_time=9999)["LeadTime"] == pytest.approx(encode(prep, lead_time=100)["LeadTime"])
    assert encode(prep, week_nights=40)["TotalNights"] == pytest.approx(encode(prep, week_nights=13)["TotalNights"])


def test_month_is_cyclic(prep):
    dec, jan, jul = (encode(prep, arrival_month=m) for m in ("December", "January", "July"))
    gap = lambda a, b: float(np.hypot(a["month_sin"] - b["month_sin"], a["month_cos"] - b["month_cos"]))
    assert gap(dec, jan) < gap(dec, jul)


def test_unknown_month_is_rejected(prep):
    with pytest.raises(ValueError, match="month name"):
        encode(prep, arrival_month="Smarch")


def test_nearest_center_rule_and_distances():
    final = {"cluster_ids": np.array([0, 1]), "centers": np.array([[0.0, 0.0], [10.0, 10.0]]),
             "config": {"metric": "manhattan", "k": 2, "linkage": "complete"}}
    assert list(la.assign_matrix(final, np.array([[1.0, 1.0], [9.0, 8.0]]))) == [0, 1]


def test_missing_artifacts_give_a_clear_message(tmp_path, monkeypatch):
    monkeypatch.setattr(la, "PREPROCESSING_BUNDLE", tmp_path / "none.joblib")
    monkeypatch.setattr(la, "FINAL_ARTIFACT_ROOT", tmp_path / "final")
    assert la.is_available() is False
    with pytest.raises(FileNotFoundError, match="agglomerative_pipeline"):
        la.load_bundles()


def test_months_list_matches_the_preprocessing_script():
    assert la.MONTH_NAMES == list(ap.MONTHS) and len(la.MONTH_NAMES) == 12


@pytest.mark.skipif(not la.is_available(), reason="needs the saved agglomerative artifacts")
def test_encoder_reproduces_saved_matrix_and_labels():
    assert la.check() is True
