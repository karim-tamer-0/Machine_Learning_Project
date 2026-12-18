"""Optuna Bayesian hyperparameter tuning for the ADR XGBoost Regressor (Milestone 2).

Protocol
--------
* Optimiser: Optuna Tree-structured Parzen Estimator (`TPESampler(seed=42)`).
* The untuned baseline hyperparameters are enqueued as the first trial.
* Cross-validation: 5-fold KFold (`shuffle=True, random_state=42`) strictly on the
  TRAINING split (`X_train, y_train`).
* Objective metric: minimise mean 5-fold CV RMSE (while also recording fold MAE and R2).
* After Optuna selects the best hyperparameters on training CV, both the untuned
  baseline XGBoost model and the Optuna-tuned XGBoost model are fitted on `X_train`
  and compared side-by-side on the validation split (`xgboost_baseline_vs_tuned.csv`).
* The locked test split is never loaded here.

Run from the repository root:

    python main.py tune --task regression --model xgboost
"""
import json
import time
from pathlib import Path

import joblib
import optuna
import pandas as pd
from sklearn.model_selection import KFold, cross_validate

from src.regression.baseline_M2 import (
    DATA_DIR,
    OUTPUT_DIR,
    PROJECT_ROOT,
    SCORING,
    load_regression_splits,
    regression_metrics,
)
from src.regression.xgboost_regressor import CV_FOLDS, MODEL_NAME, RANDOM_STATE, build_model

# Default number of Optuna trials when callers do not override it.
N_TRIALS = 60
# Objective metric minimised by the Optuna study.
OPTIMISATION_METRIC = "RMSE"
# Tuned bundle location used by comparison and artifact inference.
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

# Search space bounds describe every hyperparameter sampled by each trial.
SEARCH_SPACE = {
    "n_estimators": {"type": "int", "low": 100, "high": 600},
    "max_depth": {"type": "int", "low": 3, "high": 10},
    "learning_rate": {"type": "float", "low": 0.01, "high": 0.3, "log": True},
    "subsample": {"type": "float", "low": 0.6, "high": 1.0, "log": False},
    "colsample_bytree": {"type": "float", "low": 0.5, "high": 1.0, "log": False},
    "min_child_weight": {"type": "int", "low": 1, "high": 10},
    "reg_alpha": {"type": "float", "low": 0.0, "high": 10.0, "log": False},
    "reg_lambda": {"type": "float", "low": 1e-3, "high": 10.0, "log": True},
    "gamma": {"type": "float", "low": 0.0, "high": 5.0, "log": False},
}


# Baseline defaults match the untuned XGBRegressor and seed trial 0.
DEFAULT_ENQUEUE_PARAMS = {
    "n_estimators": 100,
    "max_depth": 6,
    "learning_rate": 0.3,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "min_child_weight": 1,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "gamma": 0.0,
}


def default_enqueue_params():
    """Return the untuned baseline hyperparameters for the first enqueued trial."""
    # Return a copy so callers cannot mutate the module-level defaults.
    return dict(DEFAULT_ENQUEUE_PARAMS)


def describe_search_space(space=None):
    """Return a JSON-serialisable copy of the Optuna search space specification."""
    # Use the module search space unless a test/caller supplies a custom one.
    source = SEARCH_SPACE if space is None else space
    # Copy each spec dictionary so JSON output cannot alias mutable state.
    return {k: dict(v) for k, v in source.items()}


def _suggest_params(trial, space):
    """Sample one hyperparameter set from an int/float/choice search space."""
    # Collect one sampled value per hyperparameter name.
    params = {}
    # Dispatch each spec type to the matching Optuna suggestion method.
    for name, spec in space.items():
        kind = spec["type"]
        if kind == "int":
            # Integer bounds are cast defensively in case JSON loaded floats.
            params[name] = trial.suggest_int(name, int(spec["low"]), int(spec["high"]))
        elif kind == "float":
            # Float specs may request a log-uniform distribution.
            params[name] = trial.suggest_float(
                name, float(spec["low"]), float(spec["high"]), log=bool(spec.get("log", False))
            )
        elif kind == "choice":
            # Categorical specs provide an explicit allowed value list.
            params[name] = trial.suggest_categorical(name, list(spec["values"]))
        else:
            # Unknown types are a configuration error, not a skippable trial.
            raise ValueError(f"Unsupported search space type '{kind}' for '{name}'.")
    return params


def run_tuning(n_trials=N_TRIALS, data_dir=None, output_dir=None, artifact_dir=None, space=None):
    """Run Optuna TPE hyperparameter search on 5-fold train CV and compare against untuned baseline."""
    # Resolve all directories and allow tests to shrink/override the space.
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    artifact_dir = Path(artifact_dir) if artifact_dir is not None else ARTIFACT_DIR
    space = SEARCH_SPACE if space is None else space

    # Load only train and validation; the test split is never read here.
    X_train, X_val, y_train, y_val = load_regression_splits(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    # Shuffled 5-fold KFold is shared by the search and baseline CV.
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    # Silence Optuna's per-trial logging so command output stays concise.
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # One record is appended per trial and later turned into the CV results table.
    trial_records = []

    def objective(trial):
        """Score one Optuna trial with 5-fold train CV and return mean RMSE."""
        # Sample this trial's hyperparameters from the active search space.
        params = _suggest_params(trial, space)
        # Evaluate the trial with a fresh untuned model per fold on train only.
        scores = cross_validate(
            build_model(**params),
            X_train,
            y_train,
            cv=cv,
            scoring=SCORING,
            return_train_score=False,
            n_jobs=1,
        )
        # Start the row with the Optuna trial number and sampled params.
        record = {"trial": trial.number}
        for p_name, p_val in params.items():
            record[f"param_{p_name}"] = p_val
        # Record mean/std CV scores for all four metrics, flipping error signs.
        for metric in SCORING:
            sign = 1.0 if metric == "R2" else -1.0
            vals = sign * scores[f"test_{metric}"]
            record[f"mean_test_{metric}"] = float(vals.mean())
            record[f"std_test_{metric}"] = float(vals.std())
        # Also record mean fold fit time for the results table.
        record["mean_fit_time"] = float(scores["fit_time"].mean())
        trial_records.append(record)
        # Optuna minimises the returned mean CV RMSE.
        return record[f"mean_test_{OPTIMISATION_METRIC}"]

    # Fixed TPE seed and baseline enqueue keep the search reproducible.
    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    # Only enqueue defaults when using the real full search space, not tiny test spaces.
    enqueued_default = space is SEARCH_SPACE
    # Always evaluate the untuned baseline first as trial 0.
    if enqueued_default:
        study.enqueue_trial(default_enqueue_params())
    # Time only the Optuna optimisation loop.
    started = time.perf_counter()
    study.optimize(objective, n_trials=n_trials)
    search_time = time.perf_counter() - started

    # Rank trials by the optimisation metric (RMSE, lower is better).
    results = pd.DataFrame(trial_records).sort_values(
        f"mean_test_{OPTIMISATION_METRIC}", ascending=True
    ).reset_index(drop=True)
    # Add explicit 1-based ranks for the Streamlit tuning table.
    results[f"rank_test_{OPTIMISATION_METRIC}"] = range(1, len(results) + 1)
    results.to_csv(output_dir / f"{MODEL_NAME}_tuning_cv_results.csv", index=False)

    # Read the best CV row and coerce best params to plain JSON-native types.
    best_row = results.iloc[0]
    best_params = {
        k: (int(v) if space[k]["type"] == "int" else (float(v) if space[k]["type"] == "float" else v))
        for k, v in study.best_params.items()
    }

    # Build the tuning summary metadata stored alongside the search.
    summary = {
        "model": MODEL_NAME,
        "optimiser": "Optuna (TPESampler)",
        "optimisation_metric": OPTIMISATION_METRIC,
        "cv_folds": CV_FOLDS,
        "n_trials": n_trials,
        "seed": RANDOM_STATE,
        "search_time_s": search_time,
        "search_space": describe_search_space(space),
        "default_trial_enqueued": enqueued_default,
        "default_params": default_enqueue_params(),
        "best_params": best_params,
        "best_cv_RMSE": float(best_row["mean_test_RMSE"]),
        "best_cv_MAE": float(best_row["mean_test_MAE"]),
        "best_cv_R2": float(best_row["mean_test_R2"]),
    }
    # Persist the best parameters and search metadata as indented JSON.
    (output_dir / f"{MODEL_NAME}_tuning_best.json").write_text(json.dumps(summary, indent=2))

    # Extract the best trial's CV metrics in the page's expected column names.
    best_cv = {
        "cv_MAE_mean": float(best_row["mean_test_MAE"]),
        "cv_MAE_std": float(best_row["std_test_MAE"]),
        "cv_RMSE_mean": float(best_row["mean_test_RMSE"]),
        "cv_RMSE_std": float(best_row["std_test_RMSE"]),
        "cv_R2_mean": float(best_row["mean_test_R2"]),
        "cv_R2_std": float(best_row["std_test_R2"]),
    }

    # Reuse saved baseline CV metrics when available; otherwise recompute on the same folds.
    baseline_cv_path = output_dir / f"{MODEL_NAME}_baseline_cv_metrics.csv"
    if baseline_cv_path.exists():
        # Read the single saved baseline row and keep only the CV stats keys.
        b_series = pd.read_csv(baseline_cv_path).iloc[0]
        baseline_cv = {k: float(b_series[k]) for k in best_cv if k in b_series}
    else:
        # If no saved baseline table exists, rerun baseline cross-validation here.
        base_scores = cross_validate(
            build_model(), X_train, y_train, cv=cv, scoring=SCORING, n_jobs=1
        )
        baseline_cv = {}
        for metric in SCORING:
            # Flip sklearn's sign for error metrics before aggregating.
            sign = 1.0 if metric == "R2" else -1.0
            vals = sign * base_scores[f"test_{metric}"]
            baseline_cv[f"cv_{metric}_mean"] = float(vals.mean())
            baseline_cv[f"cv_{metric}_std"] = float(vals.std())

    # Fit untuned and tuned models on train and compare on validation.
    started = time.perf_counter()
    baseline = build_model().fit(X_train, y_train)
    baseline_fit = time.perf_counter() - started

    # Fit a fresh model with the winning Optuna parameters.
    started = time.perf_counter()
    tuned = build_model(**best_params).fit(X_train, y_train)
    tuned_fit = time.perf_counter() - started

    # Build one comparison row for the untuned baseline and tuned model.
    rows = []
    for config, model, fit_time, cv_stats in (
        ("baseline (untuned)", baseline, baseline_fit, baseline_cv),
        ("tuned", tuned, tuned_fit, best_cv),
    ):
        # Each row starts with identity metadata and fit duration.
        row = {"model": MODEL_NAME, "config": config, "fit_time_s": fit_time}
        # Attach the CV stats belonging to that configuration.
        row.update(cv_stats)
        # Compute train and validation metrics for the fitted model.
        row.update({f"train_{k}": v for k, v in regression_metrics(y_train, model.predict(X_train)).items()})
        row.update({f"val_{k}": v for k, v in regression_metrics(y_val, model.predict(X_val)).items()})
        # Save tuned params only on the tuned row; baseline params stay empty JSON.
        row["params"] = json.dumps(best_params if config == "tuned" else {})
        rows.append(row)

    # Persist the baseline-vs-tuned table and the tuned bundle for inference.
    comparison = pd.DataFrame(rows)
    comparison.to_csv(output_dir / f"{MODEL_NAME}_baseline_vs_tuned.csv", index=False)
    # Save the tuned XGBoost pipeline for comparison and artifact inference.
    joblib.dump(tuned, artifact_dir / f"regression_{MODEL_NAME}_tuned.joblib")

    # Print the winning parameters and the main comparison columns.
    print("best Optuna params:", best_params)
    print(
        comparison[["config", "cv_RMSE_mean", "val_MAE", "val_RMSE", "val_R2", "train_R2", "fit_time_s"]]
        .round(4)
        .to_string(index=False)
    )
    return comparison


if __name__ == "__main__":
    # Running directly launches the full Optuna tuning and comparison pipeline.
    run_tuning()
