import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

from src.classification.improvement_experiments import (EXPERIMENTS, EXTRA_FEATURES, ExtraFeatures,
                                                        make_pipeline, run_experiments)
from src.data.loader import load_config
from src.features.booking_features import BookingFeatures
from tests.test_final_model import realistic_bookings


def test_extra_features_are_computed_from_the_booking_only():
    X, _ = realistic_bookings(n=50)
    out = ExtraFeatures().fit_transform(BookingFeatures().fit_transform(X))
    assert set(EXTRA_FEATURES) <= set(out.columns)
    row, original = out.iloc[0], X.iloc[0]
    guests = original["Adults"] + original["Children"] + original["Babies"]
    nights = original["StaysInWeekendNights"] + original["StaysInWeekNights"]
    assert row["adr_per_guest"] == pytest.approx(original["ADR"] / guests)
    assert row["booking_value"] == pytest.approx(original["ADR"] * nights)
    assert row["weekend_share"] == pytest.approx(original["StaysInWeekendNights"] / nights)
    assert row["has_children"] == int(original["Children"] + original["Babies"] > 0)
    assert 0 <= row["prev_cancel_ratio"] < 1


def test_extra_features_are_stateless():
    X, _ = realistic_bookings(n=50)
    built = BookingFeatures().fit_transform(X)
    a = ExtraFeatures().fit(built.iloc[:10]).transform(built)
    b = ExtraFeatures().fit(built).transform(built)
    pd.testing.assert_frame_equal(a, b)


def test_pipeline_steps_follow_the_requested_options():
    model = RandomForestClassifier(n_estimators=5)
    assert [n for n, _ in make_pipeline(model).steps] == ["features", "prep", "model"]
    assert [n for n, _ in make_pipeline(model, extra=True).steps] == ["features", "extra", "prep", "model"]
    names = [n for n, _, _ in make_pipeline(model, te_agent=True).named_steps["prep"].transformers]
    assert "agent_rate" in names


def test_every_experiment_pipeline_fits_and_predicts_on_standin_data():
    X, y = realistic_bookings(n=600)
    for _, options in EXPERIMENTS:
        pipe = make_pipeline(RandomForestClassifier(n_estimators=10, random_state=0), **options).fit(X, y)
        assert pipe.predict_proba(X.iloc[:5]).shape == (5, 2)


def test_run_experiments_returns_one_row_per_experiment_with_gain_against_e0(monkeypatch):
    import src.classification.improvement_experiments as module
    X, y = realistic_bookings(n=600)
    monkeypatch.setattr(module, "tuned_model",
                        lambda name, config: RandomForestClassifier(n_estimators=10, random_state=0))
    cv = StratifiedKFold(3, shuffle=True, random_state=0)
    table = run_experiments(["random_forest"], X, y, cv, load_config())
    assert list(table["experiment"]) == [label for label, _ in EXPERIMENTS]
    assert table.loc[0, "gain_vs_E0"] == 0 and not table.loc[0, "real_improvement"]
    assert np.isfinite(table["cv_pr_auc_mean"]).all()