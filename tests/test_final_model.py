import copy
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.classification.final_model import (build_final_pipeline, choose_threshold, fit_and_save,
                                            input_schema, read_best_params, summarize_tuning,
                                            tuning_path)
from src.classification.pipeline import build_pipeline
from src.classification.predict import METADATA_FILE, PIPELINE_FILE
from src.data.loader import get_features, load_config


def realistic_bookings(n=1500, seed=0):
    """Stand-in bookings with realistic ranges, using the real strict column names."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "LeadTime": rng.integers(0, 300, n),
        "ArrivalDateWeekNumber": rng.integers(1, 54, n),
        "ArrivalDateDayOfMonth": rng.integers(1, 32, n),
        "StaysInWeekendNights": rng.integers(0, 3, n),
        "StaysInWeekNights": rng.integers(1, 6, n),
        "Adults": rng.integers(1, 4, n),
        "Children": rng.integers(0, 3, n),
        "Babies": rng.integers(0, 2, n),
        "IsRepeatedGuest": rng.integers(0, 2, n),
        "PreviousCancellations": rng.choice([0, 0, 0, 1], n),
        "PreviousBookingsNotCanceled": rng.choice([0, 0, 1], n),
        "ADR": rng.uniform(40, 250, n).round(1),
        "ArrivalDateMonth": rng.choice(["May", "June", "July"], n),
        "Meal": rng.choice(["BB", "HB"], n),
        "MarketSegment": rng.choice(["Online TA", "Direct", "Groups"], n),
        "DistributionChannel": rng.choice(["TA/TO", "Direct"], n),
        "ReservedRoomType": rng.choice(["A", "D"], n),
        "CustomerType": rng.choice(["Transient", "Contract"], n),
        "Agent": rng.choice(["9", "14", "NoAgent"], n),
        "Company": rng.choice(["NoCompany", "40"], n, p=[0.9, 0.1]),
    })
    y = pd.Series(((df["LeadTime"] > 150) ^ (rng.random(n) < 0.2)).astype(int), name="IsCanceled")
    return df, y


def fitted_artifacts(tmp_path):
    config = load_config()
    X, y = realistic_bookings()
    pipeline = build_pipeline(LogisticRegression(max_iter=1000), config=config)
    metadata = fit_and_save("logistic_regression", pipeline, X.iloc[:1000], y.iloc[:1000],
                            X.iloc[1000:], y.iloc[1000:], config, tmp_path,
                            {"best_params": {"model__C": 1.0}})
    return pipeline, metadata, X, y


def test_choose_threshold_rules():
    y = np.array([0, 0, 1, 1, 1])
    proba = np.array([0.2, 0.6, 0.5, 0.7, 0.9])
    assert 0.0 < choose_threshold(y, proba, "max_f1") <= 1.0
    assert choose_threshold(y, proba, "recall_target", 0.66) == pytest.approx(0.7)
    with pytest.raises(ValueError):
        choose_threshold(y, proba, "banana")


def test_input_schema_has_defaults_and_categories_for_every_strict_column():
    X, _ = realistic_bookings()
    numeric, categorical = get_features("strict")
    schema = input_schema(X, numeric, categorical)
    assert set(schema["numeric"]) == set(numeric)
    assert set(schema["categorical"]) == set(categorical)
    assert schema["numeric"]["Adults"]["min"] >= 1
    assert schema["categorical"]["Meal"]["categories"] == ["BB", "HB"]
    assert schema["categorical"]["Meal"]["default"] in ("BB", "HB")


def test_fit_and_save_writes_both_files_with_the_expected_metadata(tmp_path):
    _, metadata, X, _ = fitted_artifacts(tmp_path)
    assert (tmp_path / PIPELINE_FILE).exists() and (tmp_path / METADATA_FILE).exists()
    saved = json.loads((tmp_path / METADATA_FILE).read_text(encoding="utf-8"))
    for key in ("model", "threshold", "threshold_rule", "feature_columns", "inputs", "limits",
                "validation_at_threshold", "tuning", "versions"):
        assert key in saved
    assert saved["fitted_on"] == "training set only"
    assert saved["n_train_rows"] == 1000 and saved["n_validation_rows"] == 500
    assert saved["feature_columns"] == list(X.columns)
    assert 0.0 < saved["threshold"] < 1.0


def test_saved_pipeline_gives_the_same_probabilities_after_loading(tmp_path):
    pipeline, _, X, _ = fitted_artifacts(tmp_path)
    loaded = joblib.load(tmp_path / PIPELINE_FILE)
    sample = X.iloc[1000:1050]
    assert np.allclose(pipeline.predict_proba(sample), loaded.predict_proba(sample))


def test_read_best_params_accepts_prefixed_plain_and_alternative_key_names(tmp_path):
    path = tmp_path / "a.json"
    path.write_text(json.dumps({"best_params": {"model__max_depth": 7, "n_estimators": 50}}), encoding="utf-8")
    assert read_best_params(path) == {"model__max_depth": 7, "model__n_estimators": 50}
    path.write_text(json.dumps({"params": {"learning_rate": 0.1}}), encoding="utf-8")
    assert read_best_params(path) == {"model__learning_rate": 0.1}


def test_read_best_params_error_lists_the_keys_that_were_found(tmp_path):
    path = tmp_path / "b.json"
    path.write_text(json.dumps({"something_else": 1}), encoding="utf-8")
    with pytest.raises(ValueError) as error:
        read_best_params(path)
    assert "something_else" in str(error.value)


def test_tuning_path_uses_the_configured_folder_and_defaults_to_tuning():
    config = copy.deepcopy(load_config())
    config["classification"]["final"].pop("tuning_dir", None)
    assert tuning_path(config, "xgboost").parts[-2:] == ("tuning", "xgboost_best.json")
    config["classification"]["final"]["tuning_dir"] = "tuning_optuna"
    assert tuning_path(config, "xgboost").parts[-2:] == ("tuning_optuna", "xgboost_best.json")


def test_summarize_tuning_copes_with_missing_fields():
    summary = summarize_tuning({}, "tuning_optuna", {"model__max_depth": 3})
    assert summary["source"] == "tuning_optuna" and summary["n_iter"] is None
    assert summary["cv_metrics"] == {} and summary["best_params"] == {"model__max_depth": 3}


def test_build_final_pipeline_applies_the_tuned_parameters():
    pipeline = build_final_pipeline("random_forest", load_config(), {"model__max_depth": 7})
    assert pipeline.get_params()["model__max_depth"] == 7


def test_summarize_tuning_reads_the_optuna_result_format_too():
    optuna = {"method": "optuna", "n_trials": 60, "optimisation_metric": "average_precision",
              "cv_metrics": {"cv_pr_auc_mean": 0.61}, "validation_metrics": {"pr_auc": 0.64}}
    summary = summarize_tuning(optuna, "tuning_optuna", {"model__max_depth": 13})
    assert summary["method"] == "optuna" and summary["n_iter"] == 60
    assert summary["cv_metrics"] == {"cv_pr_auc_mean": 0.61}
    assert summary["validation_metrics"] == {"pr_auc": 0.64}
    random_search = summarize_tuning({"n_iter": 25, "metrics": {"cv_pr_auc_mean": 0.6}}, "tuning", {})
    assert random_search["n_iter"] == 25 and random_search["cv_metrics"] == {"cv_pr_auc_mean": 0.6}