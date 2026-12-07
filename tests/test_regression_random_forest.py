import numpy as np
import pandas as pd
import pytest

import src.regression.random_forest as rf


def make_splits(directory, n_train=120, n_val=40, seed=0):
    """Write small synthetic train/val/test CSVs shaped like the real splits."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    def frame(n):
        X = pd.DataFrame(rng.normal(size=(n, 4)), columns=["a", "b", "c", "d"])
        X["ADR"] = 50 + 10 * X["a"] - 5 * X["b"] + rng.normal(scale=1.0, size=n)
        return X

    frame(n_train).to_csv(directory / "train_regression.csv", index=False)
    frame(n_val).to_csv(directory / "val_regression.csv", index=False)
    # A test file exists but must never be read by the baseline.
    (directory / "test_regression.csv").write_text("this is not a csv the code may open\n")
    return directory


def test_build_model_is_seeded_and_untuned_by_default():
    model = rf.build_model()
    assert model.random_state == 42
    assert model.n_estimators == 100
    assert model.max_depth is None


def test_build_model_accepts_overrides():
    model = rf.build_model(n_estimators=10, max_depth=3)
    assert model.n_estimators == 10
    assert model.max_depth == 3
    assert model.random_state == 42


def test_baseline_cv_writes_metrics_and_never_reads_test(tmp_path):
    data = make_splits(tmp_path / "data")
    out = tmp_path / "out"
    table = rf.run_baseline_cv(data_dir=data, output_dir=out)
    assert (out / "random_forest_baseline_cv_metrics.csv").exists()
    row = table.iloc[0]
    assert row["model"] == "random_forest"
    assert row["cv_folds"] == 5
    assert row["cv_MAE_mean"] > 0
    assert row["cv_R2_mean"] > 0.5


def test_validation_report_outputs_and_metrics(tmp_path):
    data = make_splits(tmp_path / "data")
    out = tmp_path / "out"
    table = rf.run_validation_report(data_dir=data, output_dir=out)
    for name in [
        "random_forest_baseline_validation_metrics.csv",
        "random_forest_baseline_predictions_val.csv",
        "random_forest_baseline_feature_importances.csv",
        "random_forest_baseline_diagnostics.png",
    ]:
        assert (out / name).exists(), name
    row = table.iloc[0]
    assert row["n_validation"] == 40
    assert row["val_RMSE"] == pytest.approx(np.sqrt(row["val_MSE"]))
    assert row["train_R2"] >= row["val_R2"] - 0.2
    importances = pd.read_csv(out / "random_forest_baseline_feature_importances.csv")
    assert importances["importance"].sum() == pytest.approx(1.0)
    assert importances.iloc[0]["feature"] in {"a", "b"}
