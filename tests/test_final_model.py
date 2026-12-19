"""Tests for the saved final model (T10), plus the stand-in data used by test_predict.py
and test_improvement_experiments.py."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.classification.baseline import baseline_models
from src.classification.final_model import recall_target_threshold, train_final
from src.classification.live_predict import booking_inputs
from src.classification.pipeline import build_pipeline
from src.classification.predict import METADATA_FILE, PIPELINE_FILE, load_artifacts, predict_booking
from src.data.loader import get_features, load_config

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


def realistic_bookings(n=300, seed=0):
    """Random bookings with the 20 strict columns and realistic values, and a target."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "LeadTime": rng.integers(0, 400, n),
        "ArrivalDateWeekNumber": rng.integers(1, 54, n),
        "ArrivalDateDayOfMonth": rng.integers(1, 32, n),
        "StaysInWeekendNights": rng.integers(0, 3, n),
        "StaysInWeekNights": rng.integers(1, 6, n),
        "Adults": rng.integers(1, 4, n),
        "Children": rng.integers(0, 2, n),
        "Babies": rng.integers(0, 2, n),
        "IsRepeatedGuest": rng.integers(0, 2, n),
        "PreviousCancellations": rng.integers(0, 3, n),
        "PreviousBookingsNotCanceled": rng.integers(0, 3, n),
        "ADR": rng.uniform(40, 250, n).round(2),
        "ArrivalDateMonth": rng.choice(MONTHS, n),
        "Meal": rng.choice(["BB", "HB", "SC", "FB"], n),
        "MarketSegment": rng.choice(["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate"], n),
        "DistributionChannel": rng.choice(["TA/TO", "Direct", "Corporate"], n),
        "ReservedRoomType": rng.choice(["A", "B", "D", "E", "F"], n),
        "CustomerType": rng.choice(["Transient", "Transient-Party", "Contract", "Group"], n),
        "Agent": rng.choice(["9", "7", "14", "NoAgent"], n),
        "Company": rng.choice(["NoCompany", "40"], n, p=[0.9, 0.1]),
    })
    score = X["LeadTime"] / 400 + 0.5 * X["PreviousCancellations"] - 0.5 * X["IsRepeatedGuest"]
    y = pd.Series((score + rng.normal(0, 0.3, n) > 0.6).astype(int), name="IsCanceled")
    return X, y


def fitted_artifacts(out_dir, n=400):
    """Save a small Logistic Regression in the final-model format, fitted on stand-in data."""
    config = load_config()
    numeric, categorical = get_features("strict", config)
    X, y = realistic_bookings(n)
    model, scaled = baseline_models(config["seed"])["logistic_regression"]
    pipeline = build_pipeline(model, "strict", scale=scaled, config=config).fit(X, y)
    joblib.dump(pipeline, out_dir / PIPELINE_FILE)
    metadata = {"model": "logistic_regression", "threshold": 0.5,
                "feature_columns": numeric + categorical,
                "inputs": booking_inputs(X, numeric, categorical),
                "limits": config["classification"]["cleaning"]["outlier_limits"]}
    (out_dir / METADATA_FILE).write_text(json.dumps(metadata), encoding="utf-8")
    return pipeline, metadata


def test_realistic_bookings_has_the_strict_columns():
    X, y = realistic_bookings(50)
    numeric, categorical = get_features("strict", load_config())
    assert list(X.columns) == numeric + categorical
    assert len(y) == 50 and set(y.unique()) <= {0, 1}


def test_fitted_artifacts_can_be_loaded_and_predict(tmp_path):
    fitted_artifacts(tmp_path)
    X, _ = realistic_bookings(1, seed=5)
    result = predict_booking(X.iloc[0].to_dict(), load_artifacts(tmp_path))
    assert 0.0 <= result["cancel_probability"] <= 1.0


def test_recall_target_threshold_reaches_the_target():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    proba = np.clip(y * 0.3 + rng.uniform(0, 0.7, 500), 0, 1)
    t = recall_target_threshold(y, proba, 0.6)
    assert ((proba >= t)[y == 1]).mean() >= 0.6


def test_train_final_saves_files_that_predict_loads(tmp_path, monkeypatch):
    import src.classification.final_model as module
    X, y = realistic_bookings(400)
    split = (X.iloc[:300], X.iloc[300:], None, y.iloc[:300], y.iloc[300:], None)
    monkeypatch.setattr(module, "load_classification_split", lambda *args, **kwargs: split)
    metadata = train_final("logistic_regression", out_dir=tmp_path)
    assert (tmp_path / PIPELINE_FILE).exists() and (tmp_path / METADATA_FILE).exists()
    assert 0.0 < metadata["threshold"] < 1.0 and metadata["tuning"] == "tuning_optuna"
    pipeline, saved = load_artifacts(tmp_path)
    assert saved["model"] == "logistic_regression"
    assert pipeline.predict_proba(X.iloc[:3]).shape == (3, 2)
