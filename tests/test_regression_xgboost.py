import numpy as np
import pandas as pd
import pytest

import src.regression.xgboost_regressor as xgb_reg
from tests.test_regression_random_forest import make_splits


def test_build_model_is_seeded_by_default_and_accepts_overrides():
    default_model = xgb_reg.build_model()
    assert default_model.random_state == 42
    custom = xgb_reg.build_model(n_estimators=25, max_depth=4)
    assert custom.n_estimators == 25
    assert custom.max_depth == 4
    assert custom.random_state == 42


def test_baseline_cv_and_validation_never_read_test(tmp_path):
    data = make_splits(tmp_path / "data")
    out = tmp_path / "out"
    cv_table = xgb_reg.run_baseline_cv(data_dir=data, output_dir=out)
    assert (out / "xgboost_baseline_cv_metrics.csv").exists()
    assert cv_table.iloc[0]["model"] == "xgboost"
    assert cv_table.iloc[0]["config"] == "baseline (untuned)"
    assert cv_table.iloc[0]["cv_folds"] == 5

    val_table = xgb_reg.run_validation_report(data_dir=data, output_dir=out)
    for name in (
        "xgboost_baseline_validation_metrics.csv",
        "xgboost_baseline_predictions_val.csv",
        "xgboost_baseline_feature_importances.csv",
        "xgboost_baseline_diagnostics.png",
    ):
        assert (out / name).exists(), name
    assert val_table.iloc[0]["val_RMSE"] == pytest.approx(np.sqrt(val_table.iloc[0]["val_MSE"]))
