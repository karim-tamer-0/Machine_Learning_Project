import datetime as dt

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

from src.clustering import live_cluster as lc


def raw_table(n=400, seed=0):
    """A small fake H2-like table with every column the encoder reads."""
    rng = np.random.default_rng(seed)
    months = ["January", "February", "July", "December"]
    return pd.DataFrame({
        "LeadTime": rng.integers(0, 300, n), "Adults": rng.integers(1, 4, n),
        "Children": rng.integers(0, 3, n), "Babies": rng.integers(0, 2, n),
        "TotalOfSpecialRequests": rng.integers(0, 4, n),
        "ArrivalDateYear": 2016, "ArrivalDateMonth": rng.choice(months, n),
        "ArrivalDateDayOfMonth": rng.integers(1, 28, n),
        "Country": rng.choice(["PRT", "FRA", "GBR", "USA", "NULL"], n),
        "Meal": rng.choice(["BB", "HB", "SC"], n),
        "MarketSegment": rng.choice(["Online TA", "Direct", "Groups"], n),
        "DistributionChannel": rng.choice(["TA/TO", "Direct"], n),
        "ReservedRoomType": rng.choice(["A", "D"], n),
        "CustomerType": rng.choice(["Transient", "Contract"], n),
        "DepositType": rng.choice(["No Deposit", "Non Refund"], n),
    })


@pytest.fixture(scope="module")
def encoder():
    return lc.fit_encoder(raw_table())


def booking(**changes):
    base = dict(arrival_date=dt.date(2026, 7, 17), lead_time=100, adults=2, children=0, babies=0,
                special_requests=0, country="PRT", meal="BB", market_segment="Online TA",
                distribution_channel="TA/TO", reserved_room_type="A", customer_type="Transient",
                deposit_type="No Deposit")
    return {**base, **changes}


def names_from(encoder):
    """Feature names as a trained model would hold them: every column the encoder can make."""
    frame = lc.encode_frame(encoder, lc.booking_to_frame(booking()), [])
    columns = ["lead_time", "adults", "special_requests", "children_merged", "month_sin", "month_cos",
               "is_weekend", "country=PRT", "country=Europe", "country=Others", "meal=BB", "meal=Other",
               "deposit_type=Non Refund", "deposit_type=No Deposit"]
    assert frame.shape == (1, 0)
    return columns


def test_one_row_has_exactly_the_requested_columns(encoder):
    names = names_from(encoder)
    frame = lc.encode_frame(encoder, lc.booking_to_frame(booking()), names)
    assert list(frame.columns) == names and frame.shape == (1, len(names))
    assert np.isfinite(frame.to_numpy()).all()


def test_categories_are_one_hot_with_the_training_weight(encoder):
    names = names_from(encoder)
    row = lc.encode_frame(encoder, lc.booking_to_frame(booking(country="PRT", meal="BB")), names).iloc[0]
    assert row["country=PRT"] == lc.ONEHOT_WEIGHT and row["country=Europe"] == 0
    assert row["meal=BB"] == lc.ONEHOT_WEIGHT and row["meal=Other"] == 0


def test_unseen_values_fall_into_the_other_groups(encoder):
    names = names_from(encoder)
    row = lc.encode_frame(encoder, lc.booking_to_frame(booking(country="ZZZ", meal="FB")), names).iloc[0]
    assert row["country=Others"] == lc.ONEHOT_WEIGHT
    assert row["meal=Other"] == lc.ONEHOT_WEIGHT


def test_weekend_flag_uses_friday_to_sunday(encoder):
    names = names_from(encoder)
    friday = lc.encode_frame(encoder, lc.booking_to_frame(booking(arrival_date=dt.date(2026, 7, 17))), names)
    tuesday = lc.encode_frame(encoder, lc.booking_to_frame(booking(arrival_date=dt.date(2026, 7, 14))), names)
    assert friday["is_weekend"].iloc[0] == lc.ONEHOT_WEIGHT and tuesday["is_weekend"].iloc[0] == 0


def test_december_and_january_are_close_on_the_month_circle(encoder):
    names = names_from(encoder)
    dec = lc.encode_frame(encoder, lc.booking_to_frame(booking(arrival_date=dt.date(2026, 12, 10))), names)
    jan = lc.encode_frame(encoder, lc.booking_to_frame(booking(arrival_date=dt.date(2026, 1, 10))), names)
    jul = lc.encode_frame(encoder, lc.booking_to_frame(booking(arrival_date=dt.date(2026, 7, 10))), names)
    gap = lambda a, b: float(np.hypot(a["month_sin"] - b["month_sin"], a["month_cos"] - b["month_cos"]))
    assert gap(dec.iloc[0], jan.iloc[0]) < gap(dec.iloc[0], jul.iloc[0])


def test_extreme_lead_time_is_capped_and_clipped(encoder):
    names = names_from(encoder)
    huge = lc.encode_frame(encoder, lc.booking_to_frame(booking(lead_time=100000)), names)
    assert huge["lead_time"].iloc[0] <= lc.CLIP_VALUE


def test_babies_count_as_one_extra_child(encoder):
    names = names_from(encoder)
    with_baby = lc.encode_frame(encoder, lc.booking_to_frame(booking(children=0, babies=1)), names)
    one_child = lc.encode_frame(encoder, lc.booking_to_frame(booking(children=1, babies=0)), names)
    assert with_baby["children_merged"].iloc[0] == one_child["children_merged"].iloc[0]


def test_single_row_equals_the_same_row_in_a_batch(encoder):
    names = names_from(encoder)
    rows = pd.concat([lc.booking_to_frame(booking(lead_time=t)) for t in (5, 50, 500)], ignore_index=True)
    batch = lc.encode_frame(encoder, rows, names)
    single = lc.encode_frame(encoder, rows.iloc[[1]].reset_index(drop=True), names)
    assert np.allclose(batch.iloc[1].to_numpy(), single.iloc[0].to_numpy())


def test_kmeans_assignment_returns_cluster_and_distances():
    X = np.random.default_rng(0).normal(size=(60, 3))
    bundle = {"model": KMeans(3, n_init=3, random_state=0).fit(X), "scaler": None, "feature_names": list("abc")}
    result = lc.assign_matrix(bundle, X[:1], "K-Means")
    assert result["cluster"] == int(np.argmin(list(result["distances"].values())))
    assert len(result["distances"]) == 3


def test_gmm_assignment_returns_probabilities_that_sum_to_one():
    X = np.random.default_rng(0).normal(size=(80, 3))
    bundle = {"model": GaussianMixture(3, random_state=0).fit(X), "scaler": None, "feature_names": list("abc")}
    result = lc.assign_matrix(bundle, X[:1], "GMM")
    assert abs(sum(result["probabilities"].values()) - 1) < 1e-9
    assert result["cluster"] == max(result["probabilities"], key=result["probabilities"].get)


def test_missing_model_gives_a_clear_message(tmp_path, monkeypatch):
    monkeypatch.setenv("kmeans_tuned_output", str(tmp_path))
    monkeypatch.setenv("kmeans_baseline_output", str(tmp_path))
    assert lc.available_versions("K-Means") == []
    with pytest.raises(FileNotFoundError, match="kmeans_tuned.py"):
        lc.load_bundle("K-Means", "tuned")


def test_segment_summary_reads_files_next_to_the_model(tmp_path, monkeypatch):
    monkeypatch.setenv("kmeans_tuned_output", str(tmp_path))
    pd.DataFrame({"cluster": [0, 0, 1], "rows": [30, 30, 70], "percent": [30.0, 30.0, 70.0]}).iloc[[0, 2]] \
        .to_csv(tmp_path / "cluster_sizes.csv", index=False)
    pd.DataFrame([{"cluster": 1, "feature": "meal", "typical_value_or_mean": "BB"},
                  {"cluster": 1, "feature": "is_canceled", "typical_value_or_mean": 0.4}]) \
        .to_csv(tmp_path / "reference_profile.csv", index=False)
    summary = lc.segment_summary("K-Means", "tuned", 1)
    assert summary["share"] == pytest.approx(0.7) and summary["rows"] == 70
    assert summary["profile"] == {"meal": "BB"}  # is_canceled is not a booking field and is not shown


@pytest.mark.skipif(not (lc.PROJECT_ROOT / "data" / "H2.csv").exists()
                    or not (lc.PROJECT_ROOT / "outputs/Clustering/kg_preprocessing.csv").exists(),
                    reason="needs data/H2.csv and the saved feature matrix")
def test_encoder_reproduces_the_saved_feature_matrix(tmp_path, monkeypatch):
    monkeypatch.setattr(lc, "ENCODER_PATH", tmp_path / "encoder.joblib")
    saved = pd.read_csv(lc.PROJECT_ROOT / "outputs/Clustering/kg_preprocessing.csv")
    reference = pd.read_csv(lc.PROJECT_ROOT / "outputs/Clustering/kg_preprocessing_reference.csv")
    encoded = lc.encode_frame(lc.get_encoder(), reference, saved.columns)
    assert np.abs(encoded.to_numpy() - saved.to_numpy()).max() < 1e-9
