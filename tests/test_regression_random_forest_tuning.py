import json

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.stats import randint

import src.regression.random_forest_tuning as tuning
from tests.test_regression_random_forest import make_splits

SMALL_SPACE = {
    "n_estimators": randint(5, 11),
    "max_depth": randint(2, 6),
    "min_samples_leaf": randint(1, 4),
}


def test_search_space_is_documented_and_valid():
    described = tuning.describe_search_space()
    assert set(described) == set(tuning.SEARCH_SPACE)
    assert described["n_estimators"] == {"type": "int", "low": 100, "high": 300}
    assert described["max_features"]["type"] == "choice"


def test_run_tuning_writes_all_outputs_and_beats_nothing_it_should_not(tmp_path):
    data = make_splits(tmp_path / "data")
    out = tmp_path / "out"
    art = tmp_path / "art"
    comparison = tuning.run_tuning(
        n_iter=3, data_dir=data, output_dir=out, artifact_dir=art, space=SMALL_SPACE
    )
    for name in [
        "random_forest_tuning_cv_results.csv",
        "random_forest_tuning_best.json",
        "random_forest_baseline_vs_tuned.csv",
    ]:
        assert (out / name).exists(), name
    assert (art / "regression_random_forest_tuned.joblib").exists()

    best = json.loads((out / "random_forest_tuning_best.json").read_text())
    assert best["optimisation_metric"] == "RMSE"
    assert best["n_iter"] == 3
    assert set(best["best_params"]) == set(SMALL_SPACE)

    assert list(comparison["config"]) == ["baseline (untuned)", "tuned"]
    assert (comparison["val_RMSE"] > 0).all()
    cv_results = pd.read_csv(out / "random_forest_tuning_cv_results.csv")
    assert len(cv_results) == 3
    assert (cv_results["mean_test_RMSE"] > 0).all()
    assert cv_results["rank_test_RMSE"].iloc[0] == 1


def test_tuned_artifact_predicts_with_saved_params(tmp_path):
    data = make_splits(tmp_path / "data")
    tuning.run_tuning(
        n_iter=2, data_dir=data, output_dir=tmp_path / "out",
        artifact_dir=tmp_path / "art", space=SMALL_SPACE,
    )
    model = joblib.load(tmp_path / "art" / "regression_random_forest_tuned.joblib")
    best = json.loads((tmp_path / "out" / "random_forest_tuning_best.json").read_text())["best_params"]
    assert model.get_params()["max_depth"] == best["max_depth"]
    X = pd.read_csv(data / "val_regression.csv").drop(columns="ADR")
    assert model.predict(X).shape == (len(X),)
    assert np.isfinite(model.predict(X)).all()
