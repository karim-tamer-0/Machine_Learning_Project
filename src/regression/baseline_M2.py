"""Untuned Linear Regression baseline on the Milestone 2 regression splits.

The baseline is fitted on the training split and evaluated with five-fold
cross-validation on the training split and on the validation split. Train-only
ADR caps can be compared with `run_adr_cap_experiment`. The locked test split is
only read by `run_final_test_evaluation`, after the cap has been selected.

Run from the repository root:

    python -m src.regression.baseline_M2
    python -c "from src.regression.baseline_M2 import run_validation_report; run_validation_report('all')"
    python -c "from src.regression.baseline_M2 import run_adr_cap_experiment; run_adr_cap_experiment()"
    python -c "from src.regression.baseline_M2 import run_final_test_evaluation; run_final_test_evaluation()"
"""
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
#M2 - Load regression splits from the Milestone 2 directory
DATA_DIR = PROJECT_ROOT / "src" / "data" / "regression_data" / "Milestone 2"
#M2 - Save Milestone 2 baseline outputs into outputs/regression/Milestone 2
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "regression" / "Milestone 2"
MODEL_NAME = "linear_regression"
SCORING = {
    "MAE": "neg_mean_absolute_error",
    "MSE": "neg_mean_squared_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2",
}
# M2 - Train-only ADR cap config: None (no cap), 350, or 300.
ADR_CAP = None
# M2 - Candidate caps for the validation/CV-only outlier sensitivity experiment.
ADR_CAP_VARIANTS = (None, 350, 300)


def load_regression_splits(data_dir=None):
    """Load the Milestone 2 train and validation splits. The test split is not read."""
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    train_path = data_dir / "train_regression.csv"
    val_path = data_dir / "val_regression.csv"
    if not train_path.exists() or not val_path.exists():
        raise SystemExit(
            f"Milestone 2 regression splits not found in {data_dir}. "
            "Run: python src/Preprocessing/Regression/Regression_M2.py"
        )

    train = pd.read_csv(train_path)
    val = pd.read_csv(val_path)
    for name, frame in (("train", train), ("validation", val)):
        if "ADR" not in frame.columns:
            raise SystemExit(f"ADR is missing from the {name} split.")
        if frame.isna().any().any():
            raise SystemExit(f"The {name} split contains missing values.")

    train = train.rename(columns=lambda column: str(column).strip())
    val = val.rename(columns=lambda column: str(column).strip())
    X_train = train.drop(columns="ADR")
    y_train = train["ADR"]
    X_val = val.drop(columns="ADR")
    y_val = val["ADR"]

    if list(X_train.columns) != list(X_val.columns):
        raise SystemExit("Train and validation feature columns do not match.")
    return X_train, X_val, y_train, y_val


# M2 - Apply a train-only ADR cap by dropping rows, not clipping values.
# M2 - Validation and test are never passed through this function.
def apply_train_adr_cap(X_train, y_train, adr_cap=None):
    """Drop training rows with ADR above adr_cap; return the capped train split."""
    if adr_cap is None:
        return X_train, y_train
    # M2 - Reject nonsensical cap values early.
    if not isinstance(adr_cap, (int, float)) or adr_cap <= 0:
        raise SystemExit(f"ADR cap must be None or a positive number, got {adr_cap!r}.")
    keep = y_train <= adr_cap
    return X_train.loc[keep], y_train.loc[keep]


def build_pipeline():
    """Return the unfitted baseline pipeline."""
    return Pipeline([
        ("variance", VarianceThreshold(threshold=0.0)),
        ("model", LinearRegression()),
    ])


def regression_metrics(y_true, y_pred):
    """Return MAE, MSE, RMSE and R-squared."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(y_true, y_pred),
    }


def select_model(model_name):
    """Return the requested regression model names."""
    if model_name == "all":
        return [MODEL_NAME]
    if model_name != MODEL_NAME:
        raise SystemExit(
            f"Unknown regression model '{model_name}'. "
            f"Choose from: all, {MODEL_NAME}"
        )
    return [MODEL_NAME]


def run_baseline_cv(model_name="all", data_dir=None, output_dir=None, adr_cap=ADR_CAP):
    """Run five-fold CV on the training split and save the metrics table."""
    select_model(model_name)
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    X_train, _, y_train, _ = load_regression_splits(data_dir)
    # M2 - Apply the train-only ADR cap before cross-validation.
    X_train, y_train = apply_train_adr_cap(X_train, y_train, adr_cap)
    output_dir.mkdir(parents=True, exist_ok=True)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    started = time.perf_counter()
    result = cross_validate(
        build_pipeline(),
        X_train,
        y_train,
        cv=cv,
        scoring=SCORING,
        return_train_score=True,
        n_jobs=1,
    )
    row = {
        "model": MODEL_NAME,
        # M2 - Record which train-only ADR cap produced these CV metrics.
        "config": "baseline (untuned, train ADR cap=none)" if adr_cap is None
        else f"baseline (untuned, train ADR cap={adr_cap:g})",
        "feature_set": "Milestone 2 (repaired HasAgent/HasCompany, stripped strings, pre-split deduplicated)",
        "adr_cap_train": "none" if adr_cap is None else adr_cap,
        "n_features": X_train.shape[1],
        "n_train": len(X_train),
        "cv_folds": cv.get_n_splits(),
    }
    for metric in SCORING:
        values = result[f"test_{metric}"]
        if metric != "R2":
            values = -values
        row[f"cv_{metric}_mean"] = values.mean()
        row[f"cv_{metric}_std"] = values.std()
    row["train_R2_mean"] = result["train_R2"].mean()
    row["fit_time_per_fold_s"] = result["fit_time"].mean()
    row["total_time_s"] = time.perf_counter() - started

    table = pd.DataFrame([row])
    # M2 - Keep capped variants separate from the primary no-cap baseline output.
    suffix = "" if adr_cap is None else f"_cap_{adr_cap:g}"
    path = output_dir / f"baseline_cv_metrics{suffix}.csv"
    table.to_csv(path, index=False)
    print(table.set_index("model").T.round(4).to_string())
    print("saved:", path)
    return table


def run_validation_report(model_name="all", data_dir=None, output_dir=None, adr_cap=ADR_CAP):
    """Fit on train, evaluate on validation, and save predictions and diagnostics."""
    select_model(model_name)
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    X_train, X_val, y_train, y_val = load_regression_splits(data_dir)
    # M2 - Apply the train-only ADR cap before fitting; validation is untouched.
    X_train, y_train = apply_train_adr_cap(X_train, y_train, adr_cap)
    output_dir.mkdir(parents=True, exist_ok=True)

    pipeline = build_pipeline()
    started = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_time = time.perf_counter() - started
    train_pred = pipeline.predict(X_train)
    val_pred = pipeline.predict(X_val)

    train_metrics = regression_metrics(y_train, train_pred)
    val_metrics = regression_metrics(y_val, val_pred)
    row = {
        "model": MODEL_NAME,
        # M2 - Record which train-only ADR cap produced these validation metrics.
        "config": "baseline (untuned, train ADR cap=none)" if adr_cap is None
        else f"baseline (untuned, train ADR cap={adr_cap:g})",
        "feature_set": "Milestone 2 (repaired HasAgent/HasCompany, stripped strings, pre-split deduplicated)",
        "adr_cap_train": "none" if adr_cap is None else adr_cap,
        "n_features": int(pipeline.named_steps["variance"].get_support().sum()),
        "n_train": len(X_train),
        "n_validation": len(X_val),
        "fit_time_s": fit_time,
    }
    row.update({f"train_{metric}": value for metric, value in train_metrics.items()})
    row.update({f"val_{metric}": value for metric, value in val_metrics.items()})

    table = pd.DataFrame([row])
    # M2 - Keep capped variants separate from the primary no-cap baseline output.
    suffix = "" if adr_cap is None else f"_cap_{adr_cap:g}"
    metrics_path = output_dir / f"baseline_validation_metrics{suffix}.csv"
    table.to_csv(metrics_path, index=False)

    predictions = pd.DataFrame({
        "ActualADR": y_val.to_numpy(),
        "PredictedADR": val_pred,
        "Residual": y_val.to_numpy() - val_pred,
    })
    predictions_path = output_dir / f"linear_regression_predictions_val{suffix}.csv"
    predictions.to_csv(predictions_path, index=False)

    support = pipeline.named_steps["variance"].get_support()
    coefficients = pd.Series(
        pipeline.named_steps["model"].coef_,
        index=X_train.columns[support],
        name="coefficient",
    ).sort_values(key=lambda values: values.abs(), ascending=False)
    coefficients_path = output_dir / f"linear_regression_coefficients{suffix}.csv"
    coefficients.rename_axis("feature").reset_index().to_csv(coefficients_path, index=False)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(val_pred, predictions["Residual"], s=8, alpha=0.35)
    axes[0].axhline(0, color="black", linewidth=1)
    axes[0].set_xlabel("Predicted ADR")
    axes[0].set_ylabel("Residual")
    axes[0].set_title("Validation residuals")
    axes[1].hist(predictions["Residual"], bins=50, color="#2a78d6")
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Bookings")
    axes[1].set_title("Residual distribution")
    figure.tight_layout()
    plot_path = output_dir / f"linear_regression_residuals{suffix}.png"
    figure.savefig(plot_path, dpi=150)
    plt.close(figure)

    print(table.set_index("model").T.round(4).to_string())
    print("saved:", metrics_path)
    print("saved:", predictions_path)
    print("saved:", coefficients_path)
    print("saved:", plot_path)
    return table


# M2 - Compare train-only ADR caps using validation and five-fold CV only.
# M2 - This function deliberately never loads test_regression.csv.
def run_adr_cap_experiment(data_dir=None, output_dir=None, caps=ADR_CAP_VARIANTS):
    """Score no-cap and train-only ADR caps on validation and 5-fold CV."""
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    X_train_original, X_val, y_train_original, y_val = load_regression_splits(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for adr_cap in caps:
        # M2 - Drop train rows above the cap; validation stays unchanged.
        X_train, y_train = apply_train_adr_cap(
            X_train_original, y_train_original, adr_cap
        )
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        # M2 - Five-fold CV on the capped training split judges whether gaps exceed fold noise.
        cv_result = cross_validate(
            build_pipeline(),
            X_train,
            y_train,
            cv=cv,
            scoring=SCORING,
            n_jobs=1,
        )
        # M2 - Fit one untuned baseline per cap and score the same validation set.
        pipeline = build_pipeline().fit(X_train, y_train)
        val_metrics = regression_metrics(y_val, pipeline.predict(X_val))

        row = {
            "adr_cap_train": "none" if adr_cap is None else adr_cap,
            "n_train_original": len(X_train_original),
            "n_train_after_cap": len(X_train),
            "n_train_dropped": len(X_train_original) - len(X_train),
            "n_features": int(pipeline.named_steps["variance"].get_support().sum()),
            "n_validation": len(X_val),
        }
        for metric in SCORING:
            values = cv_result[f"test_{metric}"]
            if metric != "R2":
                values = -values
            row[f"cv_{metric}_mean"] = values.mean()
            row[f"cv_{metric}_std"] = values.std()
        row.update({f"val_{metric}": value for metric, value in val_metrics.items()})
        rows.append(row)

    table = pd.DataFrame(rows)
    path = output_dir / "adr_cap_experiment.csv"
    table.to_csv(path, index=False)
    print(table.round(4).to_string(index=False))
    print("saved:", path)
    return table


# M2 - Load the locked test split only for the single final evaluation.
def load_final_test_split(data_dir=None):
    """Load the Milestone 2 test split for the already-selected cap variant."""
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    test_path = data_dir / "test_regression.csv"
    if not test_path.exists():
        raise SystemExit(f"Milestone 2 test split not found: {test_path}")

    test = pd.read_csv(test_path)
    test = test.rename(columns=lambda column: str(column).strip())
    if "ADR" not in test.columns:
        raise SystemExit("ADR is missing from the test split.")
    if test.isna().any().any():
        raise SystemExit("The test split contains missing values.")
    return test.drop(columns="ADR"), test["ADR"]


# M2 - Evaluate the chosen train-only ADR cap on test exactly once.
def run_final_test_evaluation(adr_cap=ADR_CAP, data_dir=None, output_dir=None):
    """Fit the selected cap on train and evaluate the locked test split once."""
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    X_train, _, y_train, _ = load_regression_splits(data_dir)
    X_train, y_train = apply_train_adr_cap(X_train, y_train, adr_cap)
    X_test, y_test = load_final_test_split(data_dir)
    if list(X_train.columns) != list(X_test.columns):
        raise SystemExit("Train and test feature columns do not match.")
    output_dir.mkdir(parents=True, exist_ok=True)

    pipeline = build_pipeline().fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    metrics = regression_metrics(y_test, predictions)
    row = {
        "model": MODEL_NAME,
        "config": "baseline (untuned, final selected ADR cap=none)" if adr_cap is None
        else f"baseline (untuned, final selected ADR cap={adr_cap:g})",
        "adr_cap_train": "none" if adr_cap is None else adr_cap,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }
    row.update({f"test_{metric}": value for metric, value in metrics.items()})

    table = pd.DataFrame([row])
    metrics_path = output_dir / "adr_cap_final_test_metrics.csv"
    table.to_csv(metrics_path, index=False)
    predictions_path = output_dir / "adr_cap_final_test_predictions.csv"
    pd.DataFrame({
        "ActualADR": y_test.to_numpy(),
        "PredictedADR": predictions,
        "Residual": y_test.to_numpy() - predictions,
    }).to_csv(predictions_path, index=False)

    print(table.set_index("model").T.round(4).to_string())
    print("saved:", metrics_path)
    print("saved:", predictions_path)
    return table


if __name__ == "__main__":
    run_baseline_cv("all")
