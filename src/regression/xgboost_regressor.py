"""Untuned XGBoost Regressor baseline for the ADR regression task (Milestone 2 data).

The untuned baseline uses library default hyperparameters with a fixed random
seed (random_state=42). It is evaluated with five-fold cross-validation on the
training split and then scored on the validation split. The final test split is
never loaded here. Hyperparameter tuning is in `src/regression/xgboost_tuning.py`.

Run from the repository root:

    python -m src.regression.xgboost_regressor
    python main.py baseline --task regression --model xgboost
    python main.py evaluate --task regression --model xgboost
"""
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import KFold, cross_validate
from xgboost import XGBRegressor

from src.regression.baseline_M2 import (
    DATA_DIR,
    OUTPUT_DIR,
    SCORING,
    load_regression_splits,
    regression_metrics,
)

MODEL_NAME = "xgboost"
RANDOM_STATE = 42
CV_FOLDS = 5
FEATURE_SET = "Milestone 2 splits (train-only CV, validation held for selection)"


def build_model(**params):
    """Return an unfitted XGBRegressor. With no params this is the untuned baseline."""
    # Fixed seed and hist tree method keep baseline and tuned models reproducible.
    settings = {
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "tree_method": "hist",
    }
    settings.update(params)
    return XGBRegressor(**settings)


def run_baseline_cv(data_dir=None, output_dir=None):
    """Five-fold CV of the untuned XGBoost Regressor on the training split."""
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    X_train, _, y_train, _ = load_regression_splits(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Training-split-only shuffled 5-fold CV; the test split is never loaded.
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    started = time.perf_counter()
    result = cross_validate(
        build_model(),
        X_train,
        y_train,
        cv=cv,
        scoring=SCORING,
        return_train_score=True,
        n_jobs=1,
    )
    row = {
        "model": MODEL_NAME,
        "config": "baseline (untuned)",
        "feature_set": FEATURE_SET,
        "n_features": X_train.shape[1],
        "n_train": len(X_train),
        "cv_folds": cv.get_n_splits(),
    }
    # sklearn returns negated error scores, so flip them to positive metrics.
    for metric in SCORING:
        values = result[f"test_{metric}"]
        if metric != "R2":
            values = -values
        row[f"cv_{metric}_mean"] = float(values.mean())
        row[f"cv_{metric}_std"] = float(values.std())
    row["train_R2_mean"] = float(result["train_R2"].mean())
    row["fit_time_per_fold_s"] = float(result["fit_time"].mean())
    row["total_time_s"] = time.perf_counter() - started

    table = pd.DataFrame([row])
    path = output_dir / f"{MODEL_NAME}_baseline_cv_metrics.csv"
    table.to_csv(path, index=False)
    print(table.set_index("model").T.round(4).to_string())
    print("saved:", path)
    return table


def run_validation_report(data_dir=None, output_dir=None):
    """Fit untuned XGBoost on train, score validation, save predictions and importances."""
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    X_train, X_val, y_train, y_val = load_regression_splits(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Fit on train only, then score train and validation without touching test.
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

    # Save validation predictions, feature importances and diagnostics for the page.
    predictions = pd.DataFrame({
        "ActualADR": y_val.to_numpy(),
        "PredictedADR": val_pred,
        "Residual": y_val.to_numpy() - val_pred,
    })
    predictions.to_csv(output_dir / f"{MODEL_NAME}_baseline_predictions_val.csv", index=False)

    importances = (
        pd.Series(model.feature_importances_, index=X_train.columns, name="importance")
        .sort_values(ascending=False)
        .rename_axis("feature")
        .reset_index()
    )
    importances.to_csv(output_dir / f"{MODEL_NAME}_baseline_feature_importances.csv", index=False)

    top = importances.head(15).iloc[::-1]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].barh(top["feature"], top["importance"], color="#2a78d6")
    axes[0].set_title("Top 15 feature importances (Untuned XGBoost)")
    axes[0].set_xlabel("Gain-based importance")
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
