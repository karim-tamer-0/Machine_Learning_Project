"""Hyperparameter tuning for the regularised Linear Regression family (Ridge, Lasso, ElasticNet).

Protocol (same as the Random Forest tuning so the comparison is fair)
---------------------------------------------------------------------
* Grid search with 5-fold cross-validation on the TRAINING split only
  (KFold, shuffle=True, random_state=42).
* Optimisation metric: RMSE. MAE and R2 are recorded too.
* The validation split is used once, after tuning, to compare the untuned
  Linear Regression baseline with the tuned model. The test split is never loaded.
* Features are already standardised / one-hot encoded by Regression_M2.py, so the
  penalty acts on comparable scales.

Run from the repository root:

    python main.py tune --task regression --model ridge
    python main.py tune --task regression --model lasso
    python main.py tune --task regression --model elasticnet
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.pipeline import Pipeline

from src.regression.baseline_M2 import (
    DATA_DIR,
    OUTPUT_DIR,
    PROJECT_ROOT,
    SCORING,
    build_pipeline as build_ols_pipeline,
    load_regression_splits,
    regression_metrics,
)

# Shared seed keeps CV folds, estimator randomness and saved metadata reproducible.
RANDOM_STATE = 42
# Number of CV folds used by both the grid search and the baseline comparison.
CV_FOLDS = 5
# Grid search ranks parameter sets by validation-fold RMSE during CV.
OPTIMISATION_METRIC = "RMSE"
# Tuned bundles are persisted under artifacts/ for comparison and prediction pages.
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
# Supported regularised linear models in display/CLI order.
MODEL_NAMES = ("ridge", "lasso", "elasticnet")

# Factory map creates a fresh unfitted estimator for each pipeline/CV fold.
ESTIMATORS = {
    "ridge": lambda **kw: Ridge(random_state=RANDOM_STATE, **kw),
    "lasso": lambda **kw: Lasso(random_state=RANDOM_STATE, max_iter=5000, **kw),
    "elasticnet": lambda **kw: ElasticNet(random_state=RANDOM_STATE, max_iter=5000, **kw),
}

# Parameter grids are small and deterministic so every tuning run is reproducible.
SEARCH_SPACE = {
    "ridge": {"model__alpha": np.logspace(-3, 3, 13).tolist()},
    # Lasso/ElasticNet minimise (1/2n)||y-Xw||^2 + alpha*penalty, so alpha is on the dollar scale of ADR.
    # Below ~0.01 coordinate descent stops converging (month/week are 0.995 correlated), so the grid starts there.
    "lasso": {"model__alpha": np.logspace(-2, 0, 9).tolist()},
    "elasticnet": {
        # Coarse alpha grid combined with three L1 ratios covers the main regimes.
        "model__alpha": np.logspace(-2, 0, 5).tolist(),
        "model__l1_ratio": [0.1, 0.5, 0.9],
    },
}


def build_pipeline(model_name, **params):
    """Return VarianceThreshold -> regularised linear model (same front end as the OLS baseline)."""
    # Reject unknown model names before constructing anything.
    if model_name not in ESTIMATORS:
        raise SystemExit(f"Unknown model '{model_name}'. Choose from: {', '.join(MODEL_NAMES)}")
    # Reuse the exact baseline front end so tuning changes only the estimator.
    return Pipeline([
        ("variance", VarianceThreshold(threshold=0.0)),
        ("model", ESTIMATORS[model_name](**params)),
    ])


def describe_search_space(model_name):
    """Return the search space as plain JSON-friendly values."""
    # Wrap each grid in metadata expected by the Streamlit tuning tables.
    return {k: {"type": "grid", "values": v} for k, v in SEARCH_SPACE[model_name].items()}


def _plain(value):
    """Convert numpy scalar values to plain Python numbers for JSON output."""
    # numpy scalars expose .item(); plain Python values pass through unchanged.
    return value.item() if hasattr(value, "item") else value


def run_tuning(model_name="ridge", data_dir=None, output_dir=None, artifact_dir=None, space=None):
    """Tune one model on train CV, then score the OLS baseline and the tuned model on validation."""
    # Validate model name and resolve all directories for this run.
    if model_name not in ESTIMATORS:
        raise SystemExit(f"Unknown model '{model_name}'. Choose from: {', '.join(MODEL_NAMES)}")
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    artifact_dir = Path(artifact_dir) if artifact_dir is not None else ARTIFACT_DIR
    # Allow callers/tests to override the search grid; default to the model's grid.
    space = SEARCH_SPACE[model_name] if space is None else space
    # Load train and validation only; the test split is never read here.
    X_train, X_val, y_train, y_val = load_regression_splits(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    # Shared shuffled folds pair the search with the baseline CV comparison.
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    # GridSearchCV evaluates every parameter combination with the same folds.
    search = GridSearchCV(
        build_pipeline(model_name),
        param_grid=space,
        scoring=SCORING,
        refit=OPTIMISATION_METRIC,
        cv=cv,
        n_jobs=1,
        return_train_score=False,
        error_score="raise",  # a failed parameter set must stop the run, not become NaN
    )
    # Time only the grid search itself for the tuning summary JSON.
    started = time.perf_counter()
    search.fit(X_train, y_train)
    search_time = time.perf_counter() - started

    # Locate the winning row in the CV results table.
    best_index = search.best_index_
    results = pd.DataFrame(search.cv_results_)
    # Keep only the parameter, score-statistic and ranking columns needed by the page.
    keep = [c for c in results.columns if c.startswith(("param_", "mean_test_", "std_test_", "rank_test_"))]
    results = results[keep + ["mean_fit_time"]]
    # sklearn stores error scores negated for "greater is better"; flip them back.
    for metric in ("MAE", "RMSE"):  # sklearn stores these scores negated
        results[f"mean_test_{metric}"] = -results[f"mean_test_{metric}"]
    # Save the sorted CV results so the page can show the top 10 configurations.
    results.sort_values(f"rank_test_{OPTIMISATION_METRIC}").to_csv(
        output_dir / f"{model_name}_tuning_cv_results.csv", index=False
    )

    # Convert best parameter numpy scalars to plain JSON-serialisable values.
    best_params = {k: _plain(v) for k, v in search.best_params_.items()}
    # Summarise the search method, seed, timing, search space and winning CV score.
    summary = {
        "model": model_name,
        "optimisation_metric": OPTIMISATION_METRIC,
        "cv_folds": CV_FOLDS,
        "search": "GridSearchCV",
        "seed": RANDOM_STATE,
        "search_time_s": search_time,
        "search_space": describe_search_space(model_name),
        "best_params": best_params,
        "best_cv_RMSE": float(-search.cv_results_["mean_test_RMSE"][best_index]),
    }
    (output_dir / f"{model_name}_tuning_best.json").write_text(json.dumps(summary, indent=2))

    # Build the cross-validation stats for the winning parameter combination.
    best_cv = {}
    for metric in SCORING:
        # R2 is already positive; MAE/RMSE/MSE must be sign-flipped.
        sign = 1 if metric == "R2" else -1
        best_cv[f"cv_{metric}_mean"] = float(sign * search.cv_results_[f"mean_test_{metric}"][best_index])
        best_cv[f"cv_{metric}_std"] = float(search.cv_results_[f"std_test_{metric}"][best_index])

    # Fit the untuned OLS baseline once on train for the validation comparison.
    started = time.perf_counter()
    baseline = build_ols_pipeline().fit(X_train, y_train)
    baseline_fit = time.perf_counter() - started
    # Strip the sklearn step prefix before passing best parameters to the estimator.
    tuned_params = {k.split("__", 1)[1]: v for k, v in best_params.items()}
    # Refit the best pipeline on the full training split before scoring validation.
    started = time.perf_counter()
    tuned = build_pipeline(model_name, **tuned_params).fit(X_train, y_train)
    tuned_fit = time.perf_counter() - started

    # Baseline CV is recomputed here with the identical folds, so the comparison never depends on an older output file.
    baseline_scores = cross_validate(build_ols_pipeline(), X_train, y_train, cv=cv, scoring=SCORING, n_jobs=1)
    baseline_cv = {}
    for metric in SCORING:
        # Convert baseline fold scores to positive values before mean/std.
        sign = 1 if metric == "R2" else -1
        values = sign * baseline_scores[f"test_{metric}"]
        baseline_cv[f"cv_{metric}_mean"] = float(values.mean())
        baseline_cv[f"cv_{metric}_std"] = float(values.std())

    # Assemble one row for the baseline and one row for the tuned model.
    rows = []
    for config, model, fit_time, cv_stats in (
        ("baseline (untuned OLS)", baseline, baseline_fit, None),
        (f"tuned {model_name}", tuned, tuned_fit, best_cv),
    ):
        # Start each row with the configuration label and fit duration.
        row = {"model": model_name, "config": config, "fit_time_s": fit_time}
        # Attach either the recomputed baseline CV stats or the tuned best CV stats.
        if cv_stats is not None:
            row.update(cv_stats)
        else:
            row.update(baseline_cv)
        # Score both models on train and validation for the comparison table.
        row.update({f"train_{k}": v for k, v in regression_metrics(y_train, model.predict(X_train)).items()})
        row.update({f"val_{k}": v for k, v in regression_metrics(y_val, model.predict(X_val)).items()})
        # Persist the tuned parameter dictionary as JSON; baseline row stays empty.
        row["params"] = json.dumps(tuned_params if config.startswith("tuned") else {})
        rows.append(row)
    # Save the baseline-vs-tuned comparison used by the Streamlit tuning tab.
    comparison = pd.DataFrame(rows)
    comparison.to_csv(output_dir / f"{model_name}_baseline_vs_tuned.csv", index=False)

    # Save the tuned pipeline for comparison.py and saved-artifact inference.
    joblib.dump(tuned, artifact_dir / f"regression_{model_name}_tuned.joblib")

    # Coefficients correspond only to features retained by VarianceThreshold.
    coefs = tuned.named_steps["model"].coef_
    kept = X_train.columns[tuned.named_steps["variance"].get_support()]
    # Save coefficients sorted by absolute magnitude so the largest drivers lead.
    pd.DataFrame({"feature": kept, "coefficient": coefs}).assign(
        abs_coefficient=lambda d: d["coefficient"].abs()
    ).sort_values("abs_coefficient", ascending=False).drop(columns="abs_coefficient").to_csv(
        output_dir / f"{model_name}_tuned_coefficients.csv", index=False
    )

    # Report the winning parameters and key comparison columns to the console.
    print("best params:", best_params)
    print(comparison[["config", "cv_RMSE_mean", "val_MAE", "val_RMSE", "val_R2", "train_R2", "fit_time_s"]]
          .round(4).to_string(index=False))
    # For sparse penalties, report how many coefficients were shrunk to zero.
    if model_name in ("lasso", "elasticnet"):
        print("features zeroed by the penalty:", int((coefs == 0).sum()), "of", len(coefs))
    return comparison


def run_all_tuning(**kwargs):
    """Tune ridge, lasso and elasticnet one after the other."""
    # Keep a dictionary keyed by model name so callers can inspect each table.
    return {name: run_tuning(name, **kwargs) for name in MODEL_NAMES}


if __name__ == "__main__":
    # Running directly tunes every regularised linear model in sequence.
    run_all_tuning()
