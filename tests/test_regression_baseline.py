from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.regression.baseline_M2 as baseline_M2


def test_regression_metrics_are_exact_for_perfect_predictions():
    y = np.array([1.0, 2.0, 3.0])
    metrics = baseline_M2.regression_metrics(y, y)
    assert metrics["MAE"] == 0.0
    assert metrics["MSE"] == 0.0
    assert metrics["RMSE"] == 0.0
    assert metrics["R2"] == 1.0


def test_milestone_2_shapes_and_repaired_flags():
    X_train, X_val, y_train, y_val = baseline_M2.load_regression_splits()
    assert X_train.shape == (35329, 52)
    assert X_val.shape == (7573, 52)
    assert len(y_train) == 35329 and len(y_val) == 7573
    cleaned = pd.read_csv(baseline_M2.DATA_DIR / "regression_cleaned.csv")
    assert cleaned.shape[0] == 50473
    assert cleaned["ADR"].min() >= 11.25
    for column in ("HasAgent", "HasCompany"):
        assert column in X_train.columns
        assert set(cleaned[column].unique()) == {0, 1}
        assert X_train[column].nunique() == 2
        assert X_val[column].nunique() == 2
    assert "RequiredCarParkingSpaces" in X_train.columns
    assert list(X_train.columns) == list(X_val.columns)
    assert all(column == column.rstrip() for column in X_train.columns)
    assert not X_train.isna().any().any()
    assert not X_val.isna().any().any()


def test_milestone_2_splits_are_disjoint():
    train = pd.read_csv(baseline_M2.DATA_DIR / "train_regression.csv")
    val = pd.read_csv(baseline_M2.DATA_DIR / "val_regression.csv")
    test = pd.read_csv(baseline_M2.DATA_DIR / "test_regression.csv")

    assert train.shape == (35329, 53)
    assert val.shape == (7573, 53)
    assert test.shape == (7571, 53)
    assert train.duplicated().sum() == 0
    assert val.duplicated().sum() == 0
    assert test.duplicated().sum() == 0
    assert train.merge(val, how="inner").empty
    assert train.merge(test, how="inner").empty
    assert val.merge(test, how="inner").empty


def test_milestone_2_raw_files_have_clean_categorical_text():
    categorical_columns = [
        "Meal",
        "Country",
        "MarketSegment",
        "DistributionChannel",
        "ReservedRoomType",
        "DepositType",
        "CustomerType",
    ]
    cleaned = pd.read_csv(baseline_M2.DATA_DIR / "regression_cleaned.csv")
    for column in categorical_columns:
        values = cleaned[column].astype(str)
        assert (values == values.str.strip()).all()

    for filename in (
        "train_regression.csv",
        "val_regression.csv",
        "test_regression.csv",
    ):
        frame = pd.read_csv(baseline_M2.DATA_DIR / filename)
        assert all(column == column.strip() for column in frame.columns)


def test_loader_does_not_read_the_test_split(monkeypatch):
    real_read_csv = pd.read_csv
    seen = []

    def guarded_read_csv(path, *args, **kwargs):
        seen.append(Path(path).name)
        if Path(path).name == "test_regression.csv":
            raise AssertionError("The baseline must not read the test split")
        return real_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(baseline_M2.pd, "read_csv", guarded_read_csv)
    baseline_M2.load_regression_splits()
    assert "test_regression.csv" not in seen


def test_model_selection_accepts_the_baseline_only():
    assert baseline_M2.select_model("all") == [baseline_M2.MODEL_NAME]
    assert baseline_M2.select_model("linear_regression") == [baseline_M2.MODEL_NAME]
    with pytest.raises(SystemExit):
        baseline_M2.select_model("random_forest")


def test_pipeline_fits_and_predicts_finite_values():
    rng = np.random.default_rng(42)
    X = pd.DataFrame({
        "a": rng.normal(size=30),
        "b": rng.normal(size=30),
        "c": rng.integers(0, 2, size=30),
    })
    y = 3.0 * X["a"] - 2.0 * X["b"] + 5.0
    pipeline = baseline_M2.build_pipeline().fit(X, y)
    predictions = pipeline.predict(X)
    assert predictions.shape == (30,)
    assert np.isfinite(predictions).all()


def test_validation_report_writes_its_outputs(tmp_path):
    rng = np.random.default_rng(7)
    train = pd.DataFrame({
        "a": rng.normal(size=60),
        "b": rng.normal(size=60),
        "ADR": rng.normal(100, 20, size=60),
    })
    val = pd.DataFrame({
        "a": rng.normal(size=15),
        "b": rng.normal(size=15),
        "ADR": rng.normal(100, 20, size=15),
    })
    train.to_csv(tmp_path / "train_regression.csv", index=False)
    val.to_csv(tmp_path / "val_regression.csv", index=False)
    output_dir = tmp_path / "outputs"

    baseline_M2.run_validation_report(data_dir=tmp_path, output_dir=output_dir)

    assert (output_dir / "baseline_validation_metrics.csv").exists()
    assert (output_dir / "linear_regression_predictions_val.csv").exists()
    assert (output_dir / "linear_regression_coefficients.csv").exists()
    assert (output_dir / "linear_regression_residuals.png").exists()


def test_apply_train_adr_cap_drops_rows_instead_of_clipping():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([100.0, 350.0, 351.0, 500.0])

    capped_X, capped_y = baseline_M2.apply_train_adr_cap(X, y, 350)

    assert capped_y.tolist() == [100.0, 350.0]
    assert capped_X["a"].tolist() == [1.0, 2.0]
    assert y.tolist() == [100.0, 350.0, 351.0, 500.0]


def test_adr_cap_experiment_writes_validation_and_cv_metrics(tmp_path, monkeypatch):
    rng = np.random.default_rng(11)
    train = pd.DataFrame({
        "a": rng.normal(size=80),
        "b": rng.normal(size=80),
        "ADR": rng.uniform(20, 400, size=80),
    })
    val = pd.DataFrame({
        "a": rng.normal(size=20),
        "b": rng.normal(size=20),
        "ADR": rng.uniform(20, 400, size=20),
    })
    train.to_csv(tmp_path / "train_regression.csv", index=False)
    val.to_csv(tmp_path / "val_regression.csv", index=False)
    output_dir = tmp_path / "outputs"

    real_read_csv = pd.read_csv
    seen = []

    def guarded_read_csv(path, *args, **kwargs):
        seen.append(Path(path).name)
        if Path(path).name == "test_regression.csv":
            raise AssertionError("Cap selection must not read the test split")
        return real_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(baseline_M2.pd, "read_csv", guarded_read_csv)
    table = baseline_M2.run_adr_cap_experiment(
        data_dir=tmp_path, output_dir=output_dir, caps=(None, 300)
    )

    assert "test_regression.csv" not in seen
    assert (output_dir / "adr_cap_experiment.csv").exists()
    assert table["n_train_original"].tolist() == [80, 80]
    assert table["n_train_after_cap"].tolist()[0] == 80
    assert table["n_train_after_cap"].tolist()[1] < 80
    for column in ("cv_MAE_mean", "cv_MSE_mean", "cv_RMSE_mean", "cv_R2_mean",
                   "val_MAE", "val_MSE", "val_RMSE", "val_R2"):
        assert column in table.columns


def test_final_test_evaluation_writes_locked_test_outputs(tmp_path):
    rng = np.random.default_rng(12)
    for name, size in (("train_regression", 60), ("val_regression", 15),
                       ("test_regression", 15)):
        frame = pd.DataFrame({
            "a": rng.normal(size=size),
            "b": rng.normal(size=size),
            "ADR": rng.uniform(20, 400, size=size),
        })
        frame.to_csv(tmp_path / f"{name}.csv", index=False)
    output_dir = tmp_path / "outputs"

    baseline_M2.run_final_test_evaluation(
        adr_cap=300, data_dir=tmp_path, output_dir=output_dir
    )

    assert (output_dir / "adr_cap_final_test_metrics.csv").exists()
    assert (output_dir / "adr_cap_final_test_predictions.csv").exists()
