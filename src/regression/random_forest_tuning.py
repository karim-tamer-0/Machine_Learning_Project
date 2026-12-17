"""Hyperparameter tuning for the ADR Random Forest regressor.

Protocol
--------
* Randomized search with 5-fold cross-validation on the TRAINING split only.
* Optimisation metric: RMSE (the forest minimises squared error, and RMSE
  penalises large ADR misses). MAE, MSE-derived RMSE and R2 are recorded too.
* The validation split is used once, after tuning, to compare the baseline and
  the tuned forest. The test split is never loaded.
* Fixed seed everywhere, so the search is reproducible.

Run from the repository root:

    python main.py tune --task regression --model random_forest
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint
from sklearn.model_selection import KFold, RandomizedSearchCV

from src.regression.baseline_M2 import (
    DATA_DIR,
    OUTPUT_DIR,
    PROJECT_ROOT,
    SCORING,
    load_regression_splits,
    regression_metrics,
)
from src.regression.random_forest import CV_FOLDS, MODEL_NAME, RANDOM_STATE, build_model

# =====================================================================
# SECTION 1: SEARCH BUDGET, OPTIMISATION METRIC & HYPERPARAMETER SPACE
# =====================================================================
# [DESIGN CHOICE] RandomizedSearchCV with N_ITER=15 (15 configs x 5 folds = 75 fits)
# is used instead of GridSearchCV: an exhaustive grid over 5 hyperparameters would need
# thousands of expensive forest fits on 35k rows, while random sampling explores wider.
N_ITER = 15
# [DESIGN CHOICE] Optimize RMSE because CART regression trees minimize squared error and
# RMSE stays in ADR dollar units while penalizing large misses more strongly than MAE.
OPTIMISATION_METRIC = "RMSE"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

# [VARIABLE / PARAM] Note: scipy.stats.randint(low, high) is half-open [low, high),
# so it samples integers uniformly from `low` up to `high - 1` inclusive:
# - n_estimators [100..300]: number of trees (more trees reduce variance; best=157).
# - max_depth [8..40]: cap on tree depth to regularize unpruned baseline trees (best=37).
# - min_samples_leaf [1..10]: min bookings per leaf; smooths outlier leaves (best=2).
# - min_samples_split [2..20]: min bookings needed to split an internal node (best=2).
# - max_features [0.3, 0.5, 0.7, 1.0]: fraction of 57 features tested per split.
# [ML CONCEPT] Feature subsampling (max_features < 1.0, best=0.5 ~ 28 features/split)
# decorrelates trees so dominant predictors don't monopolize every tree's root split.
SEARCH_SPACE = {
    "n_estimators": randint(100, 301),
    "max_depth": randint(8, 41),
    "min_samples_leaf": randint(1, 11),
    "min_samples_split": randint(2, 21),
    "max_features": [0.3, 0.5, 0.7, 1.0],
}


# =====================================================================
# SECTION 2: SEARCH-SPACE SERIALIZATION HELPER
# =====================================================================
def describe_search_space(space=None):
    """Return the search space as plain JSON-friendly text."""
    space = SEARCH_SPACE if space is None else space
    described = {}
    for name, dist in space.items():
        if isinstance(dist, list):
            described[name] = {"type": "choice", "values": dist}
        else:
            # Convert scipy randint(low, high) to inclusive [low, high - 1] bounds.
            low, high = dist.args
            described[name] = {"type": "int", "low": int(low), "high": int(high) - 1}
    return described


# =====================================================================
# SECTION 3: 5-FOLD TRAIN CV SEARCH, VALIDATION CHECK & ARTIFACT EXPORT
# =====================================================================
def run_tuning(n_iter=N_ITER, data_dir=None, output_dir=None, artifact_dir=None, space=None):
    """Tune the forest on train CV, then score baseline and tuned on validation."""
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    artifact_dir = Path(artifact_dir) if artifact_dir is not None else ARTIFACT_DIR
    space = SEARCH_SPACE if space is None else space
    X_train, X_val, y_train, y_val = load_regression_splits(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    # [LEAKAGE CONTROL] Same 5-fold KFold on X_train ONLY; X_val is never seen during search.
    # refit=OPTIMISATION_METRIC ranks trials by mean CV RMSE and refits best_estimator_ on train.
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        build_model(),
        param_distributions=space,
        n_iter=n_iter,
        scoring=SCORING,
        refit=OPTIMISATION_METRIC,
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        return_train_score=False,
    )
    started = time.perf_counter()
    search.fit(X_train, y_train)
    search_time = time.perf_counter() - started

    best = search.best_estimator_
    best_index = search.best_index_
    results = pd.DataFrame(search.cv_results_)
    keep = [c for c in results.columns if c.startswith(("param_", "mean_test_", "std_test_", "rank_test_"))]
    results = results[keep + ["mean_fit_time"]]
    # Flip negative sklearn error scores back to positive dollar units before saving CSV.
    for metric in ("MAE", "RMSE"):  # sklearn stores these scores negated
        results[f"mean_test_{metric}"] = -results[f"mean_test_{metric}"]
    results.sort_values(f"rank_test_{OPTIMISATION_METRIC}").to_csv(
        output_dir / f"{MODEL_NAME}_tuning_cv_results.csv", index=False
    )

    # Convert NumPy scalars (e.g., np.int64) via .item() so json.dumps succeeds cleanly.
    best_params = {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()}
    summary = {
        "model": MODEL_NAME,
        "optimisation_metric": OPTIMISATION_METRIC,
        "cv_folds": CV_FOLDS,
        "n_iter": n_iter,
        "seed": RANDOM_STATE,
        "search_time_s": search_time,
        "search_space": describe_search_space(space),
        "best_params": best_params,
        "best_cv_RMSE": float(-search.cv_results_["mean_test_RMSE"][best_index]),
    }
    (output_dir / f"{MODEL_NAME}_tuning_best.json").write_text(json.dumps(summary, indent=2))

    # Extract CV mean and fold-to-fold std for the winning trial (used by comparison.py).
    best_cv = {}
    for metric in SCORING:
        sign = 1 if metric == "R2" else -1
        best_cv[f"cv_{metric}_mean"] = float(sign * search.cv_results_[f"mean_test_{metric}"][best_index])
        best_cv[f"cv_{metric}_std"] = float(search.cv_results_[f"std_test_{metric}"][best_index])

    # Fit both untuned baseline and tuned RF on full X_train for a clean validation comparison.
    started = time.perf_counter()
    baseline = build_model().fit(X_train, y_train)
    baseline_fit = time.perf_counter() - started
    started = time.perf_counter()
    tuned = build_model(**best_params).fit(X_train, y_train)
    tuned_fit = time.perf_counter() - started

    # Reuse saved baseline CV stats if available so comparison.py has CV metrics for both rows.
    baseline_cv_path = output_dir / f"{MODEL_NAME}_baseline_cv_metrics.csv"
    baseline_cv = pd.read_csv(baseline_cv_path).iloc[0] if baseline_cv_path.exists() else None

    rows = []
    for config, model, fit_time, cv_stats in (
        ("baseline (untuned)", baseline, baseline_fit, None),
        ("tuned", tuned, tuned_fit, best_cv),
    ):
        row = {"model": MODEL_NAME, "config": config, "fit_time_s": fit_time}
        if config == "tuned":
            row.update(cv_stats)
        elif baseline_cv is not None:
            row.update({k: baseline_cv[k] for k in best_cv if k in baseline_cv})
        row.update({f"train_{k}": v for k, v in regression_metrics(y_train, model.predict(X_train)).items()})
        row.update({f"val_{k}": v for k, v in regression_metrics(y_val, model.predict(X_val)).items()})
        row["params"] = json.dumps(best_params if config == "tuned" else {})
        rows.append(row)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(output_dir / f"{MODEL_NAME}_baseline_vs_tuned.csv", index=False)

    # Save tuned Random Forest artifact so comparison.py or inference can load it directly.
    joblib.dump(tuned, artifact_dir / f"regression_{MODEL_NAME}_tuned.joblib")

    print("best params:", best_params)
    print(comparison[["config", "cv_RMSE_mean", "val_MAE", "val_RMSE", "val_R2", "train_R2", "fit_time_s"]]
          .round(4).to_string(index=False))
    return comparison


if __name__ == "__main__":
    run_tuning()
