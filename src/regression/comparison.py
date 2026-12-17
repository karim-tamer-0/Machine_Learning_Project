"""Unified model comparison, model selection, and locked test-set evaluation for Task A (ADR Regression).

Protocol (CSE382 Sections 7, 11, 12, 16, 19)
--------------------------------------------
1. Compare all selected regression model families under the identical Milestone 2 split
   (35,329 train / 7,573 validation / 7,571 test, 57 B+D features) and 5-fold training CV
   (KFold, shuffle=True, random_state=42), in both untuned baseline and hyperparameter-tuned
   configurations:
   - Linear family: OLS Linear Regression (baseline) vs tuned Ridge, Lasso, and ElasticNet
   - Bagging tree ensemble: Random Forest Regressor (untuned baseline vs tuned)
   - Gradient-boosted trees: XGBoost Regressor (untuned baseline vs tuned)

2. Selection criterion (uses ONLY training CV and validation metrics; test split is untouched):
   - Primary: lowest 5-fold training CV RMSE mean (`cv_RMSE_mean`).
   - Tie-break 1: configurations within one CV fold standard deviation of the lowest
     `cv_RMSE_mean` are treated as tied; among tied configurations, lowest validation
     RMSE (`val_RMSE`) wins.
   - Tie-break 2: shorter training fit time (`fit_time_s`).

3. Final test-set evaluation:
   - After selection is fixed, `test_regression.csv` is loaded ONCE to report final
     out-of-sample MAE, MSE, RMSE, and R2 for the selected deployed model, and the
     fitted deployed model is saved to `artifacts/regression_selected_model.joblib`.

Run from the repository root:

    python main.py compare --task regression
"""
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.regression.baseline_M2 import (
    DATA_DIR,
    OUTPUT_DIR,
    PROJECT_ROOT,
    build_pipeline as build_ols_pipeline,
    load_regression_splits,
    regression_metrics,
)
from src.regression.linear_tuning import build_pipeline as build_linear_pipeline
from src.regression.random_forest import build_model as build_rf_model
from src.regression.xgboost_regressor import build_model as build_xgb_model

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

# =====================================================================
# SECTION 1: MODEL FAMILIES, SELECTION CRITERION & TABLE COLLECTION
# =====================================================================
# [ML CONCEPT] Compares 8 configurations spanning 3 distinct regression paradigms:
# 1. Linear family (OLS, Ridge L2, Lasso L1, ElasticNet L1+L2): additive global linear fit.
# 2. Bagging ensemble (Random Forest baseline & RandomizedSearchCV tuned): averages parallel
#    decorrelated deep trees to reduce variance.
# 3. Gradient boosting (XGBoost baseline & Optuna-TPE tuned): builds sequential shallow
#    regularized trees on pseudo-residuals to reduce both bias and variance.
FAMILIES = {
    "linear_regression": "Linear",
    "ridge": "Linear (L2)",
    "lasso": "Linear (L1)",
    "elasticnet": "Linear (L1+L2)",
    "random_forest": "Bagging Ensemble",
    "xgboost": "Gradient Boosting",
}

CRITERION = (
    "Lowest mean 5-fold CV RMSE on the training split. Configurations within one CV fold "
    "standard deviation of the best CV RMSE are treated as tied; among tied configurations, "
    "the lowest validation RMSE wins, followed by shorter training fit time. "
    "The test split is never used for model selection."
)


def _format_params(params_json):
    """Format stored hyperparameter JSON into a compact, readable string for tables."""
    if not params_json or params_json == "{}":
        return "library defaults"
    params = json.loads(params_json) if isinstance(params_json, str) else params_json
    if not params:
        return "library defaults"
    parts = []
    for key in sorted(params):
        val = params[key]
        # Strip sklearn Pipeline step prefix (e.g. "model__alpha" -> "alpha") for display.
        clean_key = key.removeprefix("model__")
        if isinstance(val, float):
            parts.append(f"{clean_key}={val:.4g}")
        else:
            parts.append(f"{clean_key}={val}")
    return ", ".join(parts)


def collect_comparison_rows(output_dir=None, n_features=57):
    """Collect baseline and tuned rows across all regression model families from saved Milestone 2 tables."""
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    required_files = [
        "ridge_baseline_vs_tuned.csv",
        "lasso_baseline_vs_tuned.csv",
        "elasticnet_baseline_vs_tuned.csv",
        "random_forest_baseline_vs_tuned.csv",
        "xgboost_baseline_vs_tuned.csv",
    ]
    missing = [f for f in required_files if not (output_dir / f).exists()]
    if missing:
        raise SystemExit(
            f"Missing regression tuning comparison files in {output_dir}: {', '.join(missing)}. "
            "Run `python main.py tune --task regression --model all` first."
        )

    rows = []

    # 1. Linear family: ridge/lasso/elasticnet CSVs each hold the identical OLS baseline in
    # row 0 (iloc[0]) and their tuned model in row 1 (iloc[1]); read OLS once to avoid duplicates.
    ridge_df = pd.read_csv(output_dir / "ridge_baseline_vs_tuned.csv")
    ols_row = ridge_df.iloc[0].to_dict()
    ols_row["model"] = "linear_regression"
    ols_row["family"] = FAMILIES["linear_regression"]
    ols_row["config"] = "baseline"
    ols_row["tuning_method"] = "None (untuned baseline)"
    ols_row["raw_params"] = "{}"
    ols_row["params_display"] = "OLS (no regularisation)"
    rows.append(ols_row)

    for lin_name in ("ridge", "lasso", "elasticnet"):
        df = pd.read_csv(output_dir / f"{lin_name}_baseline_vs_tuned.csv")
        tuned_row = df.iloc[1].to_dict()
        tuned_row["model"] = lin_name
        tuned_row["family"] = FAMILIES[lin_name]
        tuned_row["config"] = "tuned"
        tuned_row["tuning_method"] = "GridSearchCV (5-fold CV)"
        tuned_row["raw_params"] = tuned_row.get("params", "{}")
        tuned_row["params_display"] = _format_params(tuned_row["raw_params"])
        rows.append(tuned_row)

    # 2. Tree & boosting families: Random Forest and XGBoost (both baseline and tuned)
    tuning_labels = {
        "random_forest": "RandomizedSearchCV (5-fold CV)",
        "xgboost": "Optuna TPESampler (5-fold CV)",
    }
    for model_name in ("random_forest", "xgboost"):
        df = pd.read_csv(output_dir / f"{model_name}_baseline_vs_tuned.csv")
        for _, r in df.iterrows():
            entry = r.to_dict()
            entry["model"] = model_name
            entry["family"] = FAMILIES[model_name]
            is_tuned = str(entry["config"]).strip().lower().startswith("tuned")
            entry["config"] = "tuned" if is_tuned else "baseline"
            entry["tuning_method"] = tuning_labels[model_name] if is_tuned else "None (untuned baseline)"
            entry["raw_params"] = entry.get("params", "{}")
            entry["params_display"] = _format_params(entry["raw_params"])
            rows.append(entry)

    table = pd.DataFrame(rows)
    table["feature_representation"] = f"Milestone 2 B+D features ({n_features})"
    return table


# =====================================================================
# SECTION 2: MODEL SELECTION VIA 1-SD CV TIE-BREAK RULE
# =====================================================================
def select_model(table):
    """Apply the CV + validation selection criterion without touching the test split."""
    # [ML CONCEPT] 1-Standard-Deviation (1-SD) CV Selection Rule:
    # 1. Rank all models ascending by 5-fold training cv_RMSE_mean.
    # 2. Compute threshold = best_mean + best_std. Any model inside [best_mean, threshold]
    #    is statistically tied within 1 CV fold standard deviation (avoids chasing CV noise).
    # 3. Break ties using held-out val_RMSE (lower wins), then fit_time_s (faster wins).
    # (In Milestone 2: Optuna-tuned XGBoost is 15.84 +/- 0.68 -> threshold=16.52; tuned RF
    # is 2nd at 16.54, so Optuna-tuned XGBoost wins outright without a tie.)
    # [LEAKAGE CONTROL] test_regression.csv is never read or referenced during selection.
    ranked = table.sort_values("cv_RMSE_mean", ascending=True).reset_index(drop=True)
    best = ranked.iloc[0]
    threshold = float(best["cv_RMSE_mean"] + best["cv_RMSE_std"])
    ranked["tied_with_best"] = ranked["cv_RMSE_mean"] <= threshold
    tied = ranked[ranked["tied_with_best"]].sort_values(
        ["val_RMSE", "fit_time_s"], ascending=[True, True]
    )
    winner_idx = tied.index[0]
    ranked["selected"] = False
    ranked.loc[winner_idx, "selected"] = True
    ranked.insert(0, "cv_rank", np.arange(1, len(ranked) + 1))
    return ranked.loc[winner_idx], ranked


# =====================================================================
# SECTION 3: MODEL RECONSTRUCTION & LOCKED TEST-SPLIT LOADER
# =====================================================================
def instantiate_configuration(model_name, config_label, raw_params):
    """Construct an unfitted estimator/pipeline for the given model and configuration."""
    params = json.loads(raw_params) if isinstance(raw_params, str) and raw_params else (raw_params or {})
    # Strip Pipeline prefix "model__" (used by Ridge/Lasso/ElasticNet GridSearchCV).
    clean_params = {k.removeprefix("model__"): v for k, v in params.items()}
    if model_name == "linear_regression":
        return build_ols_pipeline()
    if model_name in ("ridge", "lasso", "elasticnet"):
        return build_linear_pipeline(model_name, **clean_params)
    if model_name == "random_forest":
        return build_rf_model(**(clean_params if config_label == "tuned" else {}))
    if model_name == "xgboost":
        return build_xgb_model(**(clean_params if config_label == "tuned" else {}))
    raise SystemExit(f"Unsupported regression model '{model_name}'.")


def load_test_split(data_dir=None):
    """Load the locked Milestone 2 test split (used ONLY for final evaluation after selection)."""
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    test_path = data_dir / "test_regression.csv"
    if not test_path.exists():
        raise SystemExit(f"Test split not found at {test_path}.")
    test = pd.read_csv(test_path).rename(columns=lambda c: str(c).strip())
    if "ADR" not in test.columns:
        raise SystemExit("ADR is missing from the test split.")
    if test.isna().any().any():
        raise SystemExit("The test split contains missing values.")
    return test.drop(columns="ADR"), test["ADR"]


# =====================================================================
# SECTION 4: COMPARISON & FINAL TEST DIAGNOSTIC PLOTS
# =====================================================================
def plot_comparison(ranked, selected_row, out_dir):
    """Save a two-panel baseline-vs-tuned comparison figure (CV RMSE and Validation R2)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Sort worst-to-best so the best model sits at the top of horizontal bar charts.
    # Colors: blue = selected winner, orange = tuned candidate, grey = untuned baseline.
    ordered = ranked.sort_values("cv_RMSE_mean", ascending=False).reset_index(drop=True)
    y_pos = np.arange(len(ordered))
    labels = [f"{r['model']} ({r['config']})" for _, r in ordered.iterrows()]
    colors = [
        "#1f6feb" if bool(r["selected"]) else ("#d6702a" if r["config"] == "tuned" else "#7a869a")
        for _, r in ordered.iterrows()
    ]

    # Left panel: 5-fold CV RMSE with +/- 1 SD error bars (visualizes the 1-SD tie band).
    axes[0].barh(
        y_pos,
        ordered["cv_RMSE_mean"],
        xerr=ordered["cv_RMSE_std"],
        color=colors,
        alpha=0.9,
        capsize=3,
        height=0.62,
    )
    axes[0].set_yticks(y_pos, labels, fontsize=9)
    axes[0].set_xlabel("5-Fold Training CV RMSE ($ — lower is better)")
    axes[0].set_title("Cross-Validation RMSE (± 1 SD)")
    axes[0].grid(axis="x", alpha=0.3)

    # Right panel: held-out Validation R2 showing linear (~0.616) vs tree ensembles (~0.82-0.845).
    axes[1].barh(y_pos, ordered["val_R2"], color=colors, alpha=0.9, height=0.62)
    for idx, (_, r) in enumerate(ordered.iterrows()):
        axes[1].text(
            r["val_R2"] + 0.008,
            idx,
            f"{r['val_R2']:.4f}",
            va="center",
            fontsize=8.5,
            fontweight="bold" if bool(r["selected"]) else "normal",
        )
    axes[1].set_yticks(y_pos, [""] * len(ordered))
    axes[1].set_xlim(0.50, 0.92)
    axes[1].set_xlabel("Validation R² (higher is better)")
    axes[1].set_title(
        f"Selected: {selected_row['model']} ({selected_row['config']})"
    )
    axes[1].grid(axis="x", alpha=0.3)

    fig.suptitle("Task A (ADR Regression) — Model Family Comparison (Baseline vs. Tuned)", fontsize=12)
    fig.tight_layout()
    plot_path = out_dir / "model_comparison.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def plot_test_diagnostics(y_test, test_pred, model_label, out_dir):
    """Save predicted-vs-actual and residual plot on the final test set."""
    residuals = y_test.to_numpy() - test_pred
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Left: Actual vs Predicted around the y=x dashed diagonal (perfect predictions).
    axes[0].scatter(y_test, test_pred, s=8, alpha=0.3, color="#1f6feb")
    lims = [min(float(y_test.min()), float(test_pred.min())), max(float(y_test.max()), float(test_pred.max()))]
    axes[0].plot(lims, lims, "k--", linewidth=1)
    axes[0].set_xlabel("Actual Test ADR ($)")
    axes[0].set_ylabel("Predicted Test ADR ($)")
    axes[0].set_title(f"Final Test Set: Actual vs Predicted ({model_label})")
    axes[0].grid(alpha=0.3)

    # Right: Residual (Actual - Predicted) vs Predicted ADR centered around y=0.
    axes[1].scatter(test_pred, residuals, s=8, alpha=0.3, color="#d6702a")
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].set_xlabel("Predicted Test ADR ($)")
    axes[1].set_ylabel("Residual ($)")
    axes[1].set_title("Final Test Set Residuals")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    path = out_dir / "final_test_diagnostics.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# =====================================================================
# SECTION 5: ORCHESTRATION, DEPLOYMENT BUNDLE & ONE-TIME TEST EVAL
# =====================================================================
def run_comparison(data_dir=None, output_dir=None, artifact_dir=None, evaluate_test=True):
    """Compare all regression models on CV/validation, select the winner, and evaluate once on test."""
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    artifact_dir = Path(artifact_dir) if artifact_dir is not None else ARTIFACT_DIR
    comp_dir = output_dir / "comparison"
    comp_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Load train/val only and rank all 8 candidates using the 1-SD CV rule.
    X_train, X_val, y_train, y_val = load_regression_splits(data_dir)
    feature_rep = f"Milestone 2 B+D features ({X_train.shape[1]})"
    raw_table = collect_comparison_rows(output_dir, n_features=X_train.shape[1])
    selected, ranked = select_model(raw_table)

    export_cols = [
        "cv_rank",
        "model",
        "family",
        "config",
        "tuning_method",
        "feature_representation",
        "params_display",
        "cv_MAE_mean",
        "cv_MAE_std",
        "cv_RMSE_mean",
        "cv_RMSE_std",
        "cv_R2_mean",
        "cv_R2_std",
        "train_MAE",
        "train_RMSE",
        "train_R2",
        "val_MAE",
        "val_MSE",
        "val_RMSE",
        "val_R2",
        "fit_time_s",
        "tied_with_best",
        "selected",
    ]
    comparison_csv = comp_dir / "model_comparison.csv"
    ranked[export_cols].rename(columns={"params_display": "params"}).to_csv(comparison_csv, index=False)
    plot_comparison(ranked, selected, comp_dir)

    selected_model_name = str(selected["model"])
    selected_config = str(selected["config"])
    raw_params = selected["raw_params"]

    # Step 2: Reuse saved tuned artifact if its feature count matches X_train (57), else fit.
    candidate_artifact = artifact_dir / f"regression_{selected_model_name}_{selected_config}.joblib"
    fitted_model = None
    if candidate_artifact.exists():
        loaded_candidate = joblib.load(candidate_artifact)
        if getattr(loaded_candidate, "n_features_in_", None) == X_train.shape[1]:
            fitted_model = loaded_candidate
            fit_time_s = float(selected["fit_time_s"])
    if fitted_model is None:
        estimator = instantiate_configuration(selected_model_name, selected_config, raw_params)
        started = time.perf_counter()
        fitted_model = estimator.fit(X_train, y_train)
        fit_time_s = time.perf_counter() - started

    val_metrics = regression_metrics(y_val, fitted_model.predict(X_val))

    # Step 3: Save self-contained deployment bundle consumed by regression_inference.py.
    deployed_artifact_path = artifact_dir / "regression_selected_model.joblib"
    joblib.dump(
        {
            "model_name": selected_model_name,
            "config": selected_config,
            "params": json.loads(raw_params) if isinstance(raw_params, str) and raw_params else {},
            "feature_columns": list(X_train.columns),
            "estimator": fitted_model,
        },
        deployed_artifact_path,
    )

    # Step 4: [LEAKAGE CONTROL] Unlock test_regression.csv (7,571 rows) ONCE after selection
    # is frozen, giving an unbiased final out-of-sample generalization estimate (Test MAE
    # $10.10, RMSE $15.51, R2 0.8456 — closely matching Val R2 0.8447, confirming no overfit).
    test_metrics = None
    if evaluate_test:
        X_test, y_test = load_test_split(data_dir)
        if list(X_test.columns) != list(X_train.columns):
            raise SystemExit("Train and test feature columns do not match.")
        test_pred = fitted_model.predict(X_test)
        test_metrics = {k: float(v) for k, v in regression_metrics(y_test, test_pred).items()}

        test_row = {
            "model": selected_model_name,
            "family": selected["family"],
            "config": selected_config,
            "n_train": len(X_train),
            "n_validation": len(X_val),
            "n_test": len(X_test),
            "n_features": X_train.shape[1],
            "fit_time_s": fit_time_s,
            "cv_RMSE_mean": float(selected["cv_RMSE_mean"]),
            "cv_R2_mean": float(selected["cv_R2_mean"]),
            "val_MAE": float(val_metrics["MAE"]),
            "val_RMSE": float(val_metrics["RMSE"]),
            "val_R2": float(val_metrics["R2"]),
            "test_MAE": test_metrics["MAE"],
            "test_MSE": test_metrics["MSE"],
            "test_RMSE": test_metrics["RMSE"],
            "test_R2": test_metrics["R2"],
        }
        pd.DataFrame([test_row]).to_csv(comp_dir / "final_test_metrics.csv", index=False)
        pd.DataFrame({
            "ActualADR": y_test.to_numpy(),
            "PredictedADR": test_pred,
            "Residual": y_test.to_numpy() - test_pred,
        }).to_csv(comp_dir / "final_test_predictions.csv", index=False)
        plot_test_diagnostics(y_test, test_pred, f"{selected_model_name} ({selected_config})", comp_dir)

    selection = {
        "criterion": CRITERION,
        "selected_model": selected_model_name,
        "family": str(selected["family"]),
        "config": selected_config,
        "feature_representation": feature_rep,
        "best_params": json.loads(raw_params) if isinstance(raw_params, str) and raw_params else {},
        "cv_metrics": {
            "MAE_mean": float(selected["cv_MAE_mean"]),
            "MAE_std": float(selected["cv_MAE_std"]),
            "RMSE_mean": float(selected["cv_RMSE_mean"]),
            "RMSE_std": float(selected["cv_RMSE_std"]),
            "R2_mean": float(selected["cv_R2_mean"]),
            "R2_std": float(selected["cv_R2_std"]),
        },
        "validation_metrics": {k: float(v) for k, v in val_metrics.items()},
        "tied_with_best": [
            f"{r['model']} ({r['config']})"
            for _, r in ranked[ranked["tied_with_best"]].iterrows()
        ],
        "final_test_metrics": test_metrics,
    }
    (comp_dir / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")

    show_cols = [
        "cv_rank",
        "model",
        "config",
        "cv_RMSE_mean",
        "cv_R2_mean",
        "val_MAE",
        "val_RMSE",
        "val_R2",
        "fit_time_s",
        "tied_with_best",
        "selected",
    ]
    print(ranked[show_cols].round(4).to_string(index=False))
    if test_metrics is not None:
        print("\nFinal locked test-set performance for selected model:")
        print(json.dumps({"selected": f"{selected_model_name} ({selected_config})", **test_metrics}, indent=2))
    print("saved:", comp_dir)
    return ranked, selection


if __name__ == "__main__":
    run_comparison()
