"""Untuned Random Forest baseline for the ADR regression task (Milestone 2 data).

The baseline uses scikit-learn defaults except for the fixed seed. It is fitted
on the training split, evaluated with five-fold cross-validation on the
training split, and then scored on the validation split. The test split is
never loaded.

Run from the repository root:

    python -m src.regression.random_forest
    python main.py baseline --task regression --model random_forest
    python main.py evaluate --task regression --model random_forest
"""
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_validate

# =====================================================================
# SECTION 1: SHARED DATA & METRIC HELPERS + MODEL CONFIGURATION
# =====================================================================
# [VARIABLE / PARAM] Imported from baseline_M2.py (shared utilities across regression models):
# - DATA_DIR / OUTPUT_DIR: Milestone 2 split folder and outputs/regression/Milestone 2.
# - SCORING: {"MAE": "neg_mean_absolute_error", "MSE": "neg_mean_squared_error",
#   "RMSE": "neg_root_mean_squared_error", "R2": "r2"} — sklearn CV maximizes scores,
#   so error metrics are negative internally and flipped back to positive dollars below.
# - load_regression_splits(): loads ONLY train_regression.csv and val_regression.csv
#   (checks ADR exists, no NaNs, identical columns); test_regression.csv is never read.
# - regression_metrics(y_true, y_pred): returns MAE, MSE, RMSE = sqrt(MSE), and R2.
from src.regression.baseline_M2 import (
    DATA_DIR,
    OUTPUT_DIR,
    SCORING,
    load_regression_splits,
    regression_metrics,
)

MODEL_NAME = "random_forest"
RANDOM_STATE = 42
CV_FOLDS = 5
FEATURE_SET = "Milestone 2 splits (train-only CV, validation held for selection)"


def build_model(**params):
    """Return an unfitted Random Forest. With no params this is the untuned baseline."""
    # [ML CONCEPT] Random Forest Regressor (Bagging = Bootstrap Aggregating):
    # Fits an ensemble of independent CART regression trees on bootstrap samples (rows
    # drawn with replacement from X_train) and averages predictions to reduce variance.
    # [VARIABLE / PARAM] Untuned sklearn defaults:
    # - n_estimators=100 trees, max_depth=None (trees grow until pure or min_samples_split=2),
    # - min_samples_leaf=1, max_features=1.0 (considers all 57 features at every split).
    # - random_state=42 fixes bootstrap & split randomness; n_jobs=-1 uses all CPU cores.
    settings = {"random_state": RANDOM_STATE, "n_jobs": -1}
    settings.update(params)
    return RandomForestRegressor(**settings)


# =====================================================================
# SECTION 2: 5-FOLD TRAINING CROSS-VALIDATION (UNTUNED BASELINE)
# =====================================================================
def run_baseline_cv(data_dir=None, output_dir=None):
    """Five-fold CV of the untuned Random Forest on the training split."""
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    # [LEAKAGE CONTROL] Load only X_train, y_train; discard X_val, y_val during CV.
    X_train, _, y_train, _ = load_regression_splits(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # [ML CONCEPT] 5-fold KFold CV splits the 35,329 training rows into 5 shuffled folds
    # (~28,263 fit / ~7,066 fold-val each) so every training booking is scored out-of-fold.
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    started = time.perf_counter()
    # [DESIGN CHOICE] n_jobs=1 on cross_validate prevents nested multiprocessing contention
    # because RandomForestRegressor inside build_model() already parallelizes with n_jobs=-1.
    # return_train_score=True records train_R2 to diagnose overfitting (unpruned trees ~0.975
    # train R2 vs ~0.8156 CV R2, motivating depth/leaf/max_features regularization in tuning).
    result = cross_validate(
        build_model(), X_train, y_train, cv=cv,
        scoring=SCORING, return_train_score=True, n_jobs=1,
    )
    row = {
        "model": MODEL_NAME,
        "config": "baseline (untuned)",
        "feature_set": FEATURE_SET,
        "n_features": X_train.shape[1],
        "n_train": len(X_train),
        "cv_folds": cv.get_n_splits(),
    }
    for metric in SCORING:
        values = result[f"test_{metric}"]
        # Negate sklearn's negative error scores back to positive ADR dollar magnitudes.
        if metric != "R2":
            values = -values
        row[f"cv_{metric}_mean"] = values.mean()
        row[f"cv_{metric}_std"] = values.std()
    row["train_R2_mean"] = result["train_R2"].mean()
    row["fit_time_per_fold_s"] = result["fit_time"].mean()
    row["total_time_s"] = time.perf_counter() - started

    table = pd.DataFrame([row])
    path = output_dir / f"{MODEL_NAME}_baseline_cv_metrics.csv"
    table.to_csv(path, index=False)
    print(table.set_index("model").T.round(4).to_string())
    print("saved:", path)
    return table


# =====================================================================
# SECTION 3: VALIDATION EVALUATION, RESIDUALS & FEATURE IMPORTANCE
# =====================================================================
def run_validation_report(data_dir=None, output_dir=None):
    """Fit on train, score train and validation, save predictions and importances."""
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    X_train, X_val, y_train, y_val = load_regression_splits(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Fit on 100% of X_train, then evaluate generalization gap between train and val splits.
    model = build_model()
    started = time.perf_counter()
    model.fit(X_train, y_train)
    fit_time = time.perf_counter() - started
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)

    row = {
        "model": MODEL_NAME,
        "config": "baseline (untuned)",
        "feature_set": FEATURE_SET,
        "n_features": X_train.shape[1],
        "n_train": len(X_train),
        "n_validation": len(X_val),
        "fit_time_s": fit_time,
    }
    row.update({f"train_{k}": v for k, v in regression_metrics(y_train, train_pred).items()})
    row.update({f"val_{k}": v for k, v in regression_metrics(y_val, val_pred).items()})
    table = pd.DataFrame([row])
    metrics_path = output_dir / f"{MODEL_NAME}_baseline_validation_metrics.csv"
    table.to_csv(metrics_path, index=False)

    # [ML CONCEPT] Residual = ActualADR - PredictedADR:
    # Positive = underpredicted ADR; Negative = overpredicted ADR. Used to check bias and
    # whether error variance grows for expensive bookings (heteroscedasticity).
    predictions = pd.DataFrame({
        "ActualADR": y_val.to_numpy(),
        "PredictedADR": val_pred,
        "Residual": y_val.to_numpy() - val_pred,
    })
    predictions.to_csv(output_dir / f"{MODEL_NAME}_baseline_predictions_val.csv", index=False)

    # [ML CONCEPT] Impurity-based importance (Mean Decrease in Impurity / MSE):
    # Total squared-error reduction from splits on each feature, averaged across all 100 trees
    # and normalized to sum to 1.0 (note: MDI can slightly favor high-cardinality numeric vars).
    importances = (
        pd.Series(model.feature_importances_, index=X_train.columns, name="importance")
        .sort_values(ascending=False)
        .rename_axis("feature")
        .reset_index()
    )
    importances.to_csv(output_dir / f"{MODEL_NAME}_baseline_feature_importances.csv", index=False)

    # Save two-panel diagnostics plot: Top-15 importances (left) and Residuals vs Predicted (right).
    top = importances.head(15).iloc[::-1]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].barh(top["feature"], top["importance"], color="#2a78d6")
    axes[0].set_title("Top 15 feature importances")
    axes[0].set_xlabel("Impurity-based importance")
    axes[1].scatter(val_pred, predictions["Residual"], s=8, alpha=0.3)
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].set_xlabel("Predicted ADR")
    axes[1].set_ylabel("Residual")
    axes[1].set_title("Validation residuals")
    figure.tight_layout()
    figure.savefig(output_dir / f"{MODEL_NAME}_baseline_diagnostics.png", dpi=150)
    plt.close(figure)

    print(table.set_index("model").T.round(4).to_string())
    print("saved:", metrics_path)
    return table


if __name__ == "__main__":
    run_baseline_cv()
    run_validation_report()
