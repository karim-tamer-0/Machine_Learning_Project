import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.regression.comparison as reg_comp


def _write_synthetic_comparison_inputs(data_dir, out_dir, seed=0):
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    def make_split(n):
        X = pd.DataFrame(rng.normal(size=(n, 4)), columns=["f1", "f2", "f3", "f4"])
        X["ADR"] = 80 + 15 * X["f1"] - 8 * X["f2"] + 4 * X["f1"] * X["f3"] + rng.normal(scale=1.5, size=n)
        return X

    make_split(120).to_csv(data_dir / "train_regression.csv", index=False)
    make_split(40).to_csv(data_dir / "val_regression.csv", index=False)
    make_split(40).to_csv(data_dir / "test_regression.csv", index=False)

    def row(model, config, cv_rmse, cv_std, val_rmse, val_r2, params="{}"):
        return {
            "model": model,
            "config": config,
            "fit_time_s": 0.25,
            "cv_MAE_mean": cv_rmse * 0.7,
            "cv_MAE_std": 0.1,
            "cv_RMSE_mean": cv_rmse,
            "cv_RMSE_std": cv_std,
            "cv_R2_mean": val_r2 - 0.01,
            "cv_R2_std": 0.005,
            "train_MAE": cv_rmse * 0.5,
            "train_MSE": (cv_rmse * 0.6) ** 2,
            "train_RMSE": cv_rmse * 0.6,
            "train_R2": min(0.98, val_r2 + 0.05),
            "val_MAE": val_rmse * 0.7,
            "val_MSE": val_rmse ** 2,
            "val_RMSE": val_rmse,
            "val_R2": val_r2,
            "params": params,
        }

    for lin_name, alpha in (("ridge", 1.0), ("lasso", 0.01), ("elasticnet", 0.01)):
        params = {"alpha": alpha} if lin_name != "elasticnet" else {"alpha": alpha, "l1_ratio": 0.5}
        pd.DataFrame([
            row(lin_name, "baseline (untuned OLS)", 25.1, 0.4, 25.2, 0.607),
            row(lin_name, f"tuned {lin_name}", 25.0, 0.4, 25.1, 0.608, json.dumps(params)),
        ]).to_csv(out_dir / f"{lin_name}_baseline_vs_tuned.csv", index=False)

    pd.DataFrame([
        row("random_forest", "baseline (untuned)", 17.4, 0.35, 16.9, 0.824),
        row("random_forest", "tuned", 16.9, 0.35, 16.6, 0.830,
            json.dumps({"n_estimators": 12, "max_depth": 5})),
    ]).to_csv(out_dir / "random_forest_baseline_vs_tuned.csv", index=False)

    pd.DataFrame([
        row("xgboost", "baseline (untuned)", 16.5, 0.30, 16.1, 0.840),
        row("xgboost", "tuned", 15.8, 0.30, 15.4, 0.855,
            json.dumps({"n_estimators": 15, "max_depth": 4, "learning_rate": 0.1})),
    ]).to_csv(out_dir / "xgboost_baseline_vs_tuned.csv", index=False)


def test_select_model_uses_one_std_tie_rule_and_val_rmse_tiebreak():
    table = pd.DataFrame([
        {"model": "xgboost", "config": "tuned", "cv_RMSE_mean": 16.00, "cv_RMSE_std": 0.40,
         "val_RMSE": 15.90, "fit_time_s": 1.2},
        # Within 1 SD (16.30 <= 16.40) and better validation RMSE -> wins tie-break
        {"model": "random_forest", "config": "tuned", "cv_RMSE_mean": 16.30, "cv_RMSE_std": 0.35,
         "val_RMSE": 15.70, "fit_time_s": 1.5},
        {"model": "ridge", "config": "tuned", "cv_RMSE_mean": 25.10, "cv_RMSE_std": 0.42,
         "val_RMSE": 25.26, "fit_time_s": 0.04},
    ])
    selected, ranked = reg_comp.select_model(table)
    assert selected["model"] == "random_forest"
    assert int(ranked["selected"].sum()) == 1
    assert set(ranked.loc[ranked["tied_with_best"], "model"]) == {"xgboost", "random_forest"}


def test_selection_phase_never_reads_test_split(tmp_path, monkeypatch):
    data_dir, out_dir, art_dir = tmp_path / "data", tmp_path / "out", tmp_path / "art"
    _write_synthetic_comparison_inputs(data_dir, out_dir)

    real_read_csv = pd.read_csv

    def guarded_read_csv(path, *args, **kwargs):
        if Path(path).name == "test_regression.csv":
            raise AssertionError("Selection with evaluate_test=False must never read test_regression.csv")
        return real_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guarded_read_csv)
    ranked, selection = reg_comp.run_comparison(
        data_dir=data_dir, output_dir=out_dir, artifact_dir=art_dir, evaluate_test=False
    )
    assert selection["selected_model"] == "xgboost"
    assert selection["final_test_metrics"] is None
    assert (out_dir / "comparison" / "model_comparison.csv").exists()
    assert (out_dir / "comparison" / "model_comparison.png").exists()
    assert (art_dir / "regression_selected_model.joblib").exists()
    assert len(ranked) == 8  # OLS + 3 regularised linear + 2 RF + 2 XGBoost


def test_full_comparison_writes_locked_test_evaluation(tmp_path):
    data_dir, out_dir, art_dir = tmp_path / "data", tmp_path / "out", tmp_path / "art"
    _write_synthetic_comparison_inputs(data_dir, out_dir)
    _, selection = reg_comp.run_comparison(
        data_dir=data_dir, output_dir=out_dir, artifact_dir=art_dir, evaluate_test=True
    )
    comp_dir = out_dir / "comparison"
    for name in (
        "model_comparison.csv",
        "model_comparison.png",
        "selection.json",
        "final_test_metrics.csv",
        "final_test_predictions.csv",
        "final_test_diagnostics.png",
    ):
        assert (comp_dir / name).exists(), name
    assert selection["final_test_metrics"] is not None
    assert selection["final_test_metrics"]["RMSE"] > 0
