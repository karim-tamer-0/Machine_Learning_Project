import json

import joblib
import numpy as np
import pandas as pd

import src.regression.xgboost_tuning as xgb_tuning
from tests.test_regression_random_forest import make_splits

SMALL_SPACE = {
    "n_estimators": {"type": "int", "low": 8, "high": 16},
    "max_depth": {"type": "int", "low": 2, "high": 4},
    "learning_rate": {"type": "float", "low": 0.05, "high": 0.2, "log": True},
}


def test_search_space_is_documented():
    described = xgb_tuning.describe_search_space()
    assert set(described) == set(xgb_tuning.SEARCH_SPACE)
    assert described["n_estimators"] == {"type": "int", "low": 150, "high": 600}
    assert described["learning_rate"]["log"] is True


def test_optuna_tuning_writes_outputs_and_artifact_without_reading_test(tmp_path):
    data = make_splits(tmp_path / "data")
    out = tmp_path / "out"
    art = tmp_path / "art"
    comparison = xgb_tuning.run_tuning(
        n_trials=3, data_dir=data, output_dir=out, artifact_dir=art, space=SMALL_SPACE
    )
    for name in (
        "xgboost_tuning_cv_results.csv",
        "xgboost_tuning_best.json",
        "xgboost_baseline_vs_tuned.csv",
    ):
        assert (out / name).exists(), name
    artifact_path = art / "regression_xgboost_tuned.joblib"
    assert artifact_path.exists()

    best = json.loads((out / "xgboost_tuning_best.json").read_text())
    assert best["optimiser"] == "Optuna (TPESampler)"
    assert best["optimisation_metric"] == "RMSE"
    assert best["n_trials"] == 3
    assert set(best["best_params"]) == set(SMALL_SPACE)
    assert list(comparison["config"]) == ["baseline (untuned)", "tuned"]
    assert comparison["cv_RMSE_mean"].notna().all()

    cv_results = pd.read_csv(out / "xgboost_tuning_cv_results.csv")
    assert len(cv_results) == 3
    assert cv_results["rank_test_RMSE"].iloc[0] == 1

    loaded = joblib.load(artifact_path)
    X = pd.read_csv(data / "val_regression.csv").drop(columns="ADR")
    preds = loaded.predict(X)
    assert preds.shape == (len(X),)
    assert np.isfinite(preds).all()
