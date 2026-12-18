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

# Use a non-interactive backend for saving diagnostic figures headlessly.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline

# Project root lets all scripts resolve the same split and output folders.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
#M2 - Load regression splits from the Milestone 2 directory
DATA_DIR = PROJECT_ROOT / "src" / "data" / "regression_data" / "Milestone 2"
#M2 - Save Milestone 2 baseline outputs into outputs/regression/Milestone 2
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "regression" / "Milestone 2"
# Single model name used in output tables and CLI selection helpers.
MODEL_NAME = "linear_regression"
# Scoring dictionary maps readable metric names to sklearn scorer strings.
SCORING = {
    "MAE": "neg_mean_absolute_error",
    "MSE": "neg_mean_squared_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2",
}
# Default cap is disabled; explicit caps are explored by the cap experiment.
ADR_CAP = None
# Candidate train-only caps compared before choosing the final variant.
ADR_CAP_VARIANTS = (None, 350, 300)


def load_regression_splits(data_dir=None):
    """Load the Milestone 2 train and validation splits. The test split is not read."""
    # Resolve the split directory, allowing tests to point to a temporary folder.
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    # Build the exact paths for the two allowed Milestone 2 splits.
    train_path = data_dir / "train_regression.csv"
    val_path = data_dir / "val_regression.csv"
    # Fail early with the regeneration command if either split is missing.
    if not train_path.exists() or not val_path.exists():
        raise SystemExit(
            f"Milestone 2 regression splits not found in {data_dir}. "
            "Run: python src/Preprocessing/Regression/Regression_M2.py"
        )

    # Load only train and validation; the test split is reserved for final evaluation.
    train = pd.read_csv(train_path)
    val = pd.read_csv(val_path)
    # Validate both allowed splits before any feature/target separation.
    for name, frame in (("train", train), ("validation", val)):
        # The target column must exist for regression metric calculations.
        if "ADR" not in frame.columns:
            raise SystemExit(f"ADR is missing from the {name} split.")
        # Missing cells would break sklearn estimators, so reject them explicitly.
        if frame.isna().any().any():
            raise SystemExit(f"The {name} split contains missing values.")

    # Strip accidental whitespace from CSV header names before matching columns.
    train = train.rename(columns=lambda column: str(column).strip())
    val = val.rename(columns=lambda column: str(column).strip())
    # Separate features and target while keeping the original row alignment.
    X_train = train.drop(columns="ADR")
    y_train = train["ADR"]
    # Validation keeps the same feature/target layout as training.
    X_val = val.drop(columns="ADR")
    y_val = val["ADR"]

    # Train and validation feature columns must align exactly for prediction.
    if list(X_train.columns) != list(X_val.columns):
        raise SystemExit("Train and validation feature columns do not match.")
    # Return the four arrays expected by the evaluation helpers.
    return X_train, X_val, y_train, y_val


def apply_train_adr_cap(X_train, y_train, adr_cap=None):
    """Drop training rows with ADR above adr_cap; return the capped train split."""
    # No cap means return the original training split unchanged.
    if adr_cap is None:
        return X_train, y_train
    # Reject invalid caps instead of silently filtering with bad values.
    if not isinstance(adr_cap, (int, float)) or adr_cap <= 0:
        raise SystemExit(f"ADR cap must be None or a positive number, got {adr_cap!r}.")
    # Keep training rows at or below the cap; validation rows are never filtered.
    keep = y_train <= adr_cap
    # Apply the same boolean mask to features and target to preserve pairing.
    return X_train.loc[keep], y_train.loc[keep]


def build_pipeline():
    """Return the unfitted baseline pipeline."""
    # Drop zero-variance columns first, then fit ordinary least squares.
    return Pipeline([
        ("variance", VarianceThreshold(threshold=0.0)),
        ("model", LinearRegression()),
    ])


def regression_metrics(y_true, y_pred):
    """Return MAE, MSE, RMSE and R-squared."""
    # Compute MSE once and take its square root for RMSE.
    mse = mean_squared_error(y_true, y_pred)
    # Return the four headline regression metrics in a consistent dictionary.
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(y_true, y_pred),
    }


def select_model(model_name):
    """Return the requested regression model names."""
    # "all" maps to the single regression baseline model.
    if model_name == "all":
        return [MODEL_NAME]
    # Any other name except the exact baseline is rejected.
    if model_name != MODEL_NAME:
        raise SystemExit(
            f"Unknown regression model '{model_name}'. "
            f"Choose from: all, {MODEL_NAME}"
        )
    # Return the validated model name as a one-element list.
    return [MODEL_NAME]


def run_baseline_cv(model_name="all", data_dir=None, output_dir=None, adr_cap=ADR_CAP):
    """Run five-fold CV on the training split and save the metrics table."""
    # Validate the requested model name before doing any work.
    select_model(model_name)
    # Resolve input and output directories, allowing temporary test paths.
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    # Load train and validation, but ignore validation for this CV-only report.
    X_train, _, y_train, _ = load_regression_splits(data_dir)
    # Optionally trim high-ADR training rows according to the requested cap.
    X_train, y_train = apply_train_adr_cap(X_train, y_train, adr_cap)
    # Ensure the destination folder exists before writing outputs.
    output_dir.mkdir(parents=True, exist_ok=True)

    # Training-only shuffled 5-fold CV leaves validation and test untouched.
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    # Start timing the whole cross-validation run.
    started = time.perf_counter()
    # cross_validate fits a fresh baseline pipeline for each of the five folds.
    result = cross_validate(
        build_pipeline(),
        X_train,
        y_train,
        cv=cv,
        scoring=SCORING,
        return_train_score=True,
        n_jobs=1,
    )
    # Build one metadata + metric row for the saved CV metrics table.
    row = {
        "model": MODEL_NAME,
        "config": "baseline (untuned, train ADR cap=none)" if adr_cap is None
        else f"baseline (untuned, train ADR cap={adr_cap:g})",
        "feature_set": "Milestone 2 (repaired HasAgent/HasCompany, stripped strings, pre-split deduplicated)",
        "adr_cap_train": "none" if adr_cap is None else adr_cap,
        "n_features": X_train.shape[1],
        "n_train": len(X_train),
        "cv_folds": cv.get_n_splits(),
    }
    # Convert sklearn's negated error scores back to positive means/stds.
    for metric in SCORING:
        values = result[f"test_{metric}"]
        # R2 is already higher-is-better, so only error metrics need sign flip.
        if metric != "R2":
            values = -values
        row[f"cv_{metric}_mean"] = values.mean()
        row[f"cv_{metric}_std"] = values.std()
    # Record the mean training R2, per-fold fit time and total experiment time.
    row["train_R2_mean"] = result["train_R2"].mean()
    row["fit_time_per_fold_s"] = result["fit_time"].mean()
    row["total_time_s"] = time.perf_counter() - started

    # Save the single-row CV table, adding a cap suffix only when a cap was used.
    table = pd.DataFrame([row])
    suffix = "" if adr_cap is None else f"_cap_{adr_cap:g}"
    path = output_dir / f"baseline_cv_metrics{suffix}.csv"
    table.to_csv(path, index=False)
    # Print a transposed summary so the metric columns are easy to read.
    print(table.set_index("model").T.round(4).to_string())
    print("saved:", path)
    return table


def run_validation_report(model_name="all", data_dir=None, output_dir=None, adr_cap=ADR_CAP):
    """Fit on train, evaluate on validation, and save predictions and diagnostics."""
    # Validate the model selector before loading data or writing outputs.
    select_model(model_name)
    # Resolve the split and report output directories.
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    # Load both train and validation splits for this one-time validation report.
    X_train, X_val, y_train, y_val = load_regression_splits(data_dir)
    # Apply the optional training-only ADR cap before fitting.
    X_train, y_train = apply_train_adr_cap(X_train, y_train, adr_cap)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Fit the baseline on train and score it on validation.
    pipeline = build_pipeline()
    # Time only the model fit so it can be reported alongside metrics.
    started = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_time = time.perf_counter() - started
    # Predict both training and validation rows for residuals and metrics.
    train_pred = pipeline.predict(X_train)
    val_pred = pipeline.predict(X_val)

    # Compute train and validation metrics with the shared helper.
    train_metrics = regression_metrics(y_train, train_pred)
    val_metrics = regression_metrics(y_val, val_pred)
    # Assemble the metadata and metric row for the validation metrics CSV.
    row = {
        "model": MODEL_NAME,
        "config": "baseline (untuned, train ADR cap=none)" if adr_cap is None
        else f"baseline (untuned, train ADR cap={adr_cap:g})",
        "feature_set": "Milestone 2 (repaired HasAgent/HasCompany, stripped strings, pre-split deduplicated)",
        "adr_cap_train": "none" if adr_cap is None else adr_cap,
        "n_features": int(pipeline.named_steps["variance"].get_support().sum()),
        "n_train": len(X_train),
        "n_validation": len(X_val),
        "fit_time_s": fit_time,
    }
    # Add prefixed train and validation metrics (train_MAE, val_MAE, ...).
    row.update({f"train_{metric}": value for metric, value in train_metrics.items()})
    row.update({f"val_{metric}": value for metric, value in val_metrics.items()})

    # Save validation metrics, predictions, coefficients and the residual plot.
    table = pd.DataFrame([row])
    # Use the same cap-aware suffix naming convention as CV outputs.
    suffix = "" if adr_cap is None else f"_cap_{adr_cap:g}"
    metrics_path = output_dir / f"baseline_validation_metrics{suffix}.csv"
    table.to_csv(metrics_path, index=False)

    # Build per-row validation predictions and signed residuals for plotting.
    predictions = pd.DataFrame({
        "ActualADR": y_val.to_numpy(),
        "PredictedADR": val_pred,
        "Residual": y_val.to_numpy() - val_pred,
    })
    predictions_path = output_dir / f"linear_regression_predictions_val{suffix}.csv"
    predictions.to_csv(predictions_path, index=False)

    # Map fitted coefficients back to the features retained by VarianceThreshold.
    support = pipeline.named_steps["variance"].get_support()
    coefficients = pd.Series(
        pipeline.named_steps["model"].coef_,
        index=X_train.columns[support],
        name="coefficient",
    ).sort_values(key=lambda values: values.abs(), ascending=False)
    coefficients_path = output_dir / f"linear_regression_coefficients{suffix}.csv"
    coefficients.rename_axis("feature").reset_index().to_csv(coefficients_path, index=False)

    # Plot predicted-vs-residual and a residual histogram in two panels.
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    # Left panel: residual scatter around the zero-error reference line.
    axes[0].scatter(val_pred, predictions["Residual"], s=8, alpha=0.35)
    axes[0].axhline(0, color="black", linewidth=1)
    axes[0].set_xlabel("Predicted ADR")
    axes[0].set_ylabel("Residual")
    axes[0].set_title("Validation residuals")
    # Right panel: distribution shape of validation residuals.
    axes[1].hist(predictions["Residual"], bins=50, color="#2a78d6")
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Bookings")
    axes[1].set_title("Residual distribution")
    figure.tight_layout()
    plot_path = output_dir / f"linear_regression_residuals{suffix}.png"
    figure.savefig(plot_path, dpi=150)
    plt.close(figure)

    # Print the validation summary and every saved path.
    print(table.set_index("model").T.round(4).to_string())
    print("saved:", metrics_path)
    print("saved:", predictions_path)
    print("saved:", coefficients_path)
    print("saved:", plot_path)
    return table


def run_adr_cap_experiment(data_dir=None, output_dir=None, caps=ADR_CAP_VARIANTS):
    """Score no-cap and train-only ADR caps on validation and 5-fold CV."""
    # Resolve the data and output directories for this comparison run.
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    # Keep the uncapped arrays so every candidate cap starts from the same rows.
    X_train_original, X_val, y_train_original, y_val = load_regression_splits(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Compare no-cap and capped variants on the same train/validation split.
    rows = []
    # Evaluate every candidate cap on identical folds and validation data.
    for adr_cap in caps:
        # Produce a capped copy of the training split for this candidate.
        X_train, y_train = apply_train_adr_cap(
            X_train_original, y_train_original, adr_cap
        )
        # Rebuild the same shuffled 5-fold splitter for every candidate.
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        # Run training-only cross-validation for the capped candidate.
        cv_result = cross_validate(
            build_pipeline(),
            X_train,
            y_train,
            cv=cv,
            scoring=SCORING,
            n_jobs=1,
        )
        # Refit the same candidate on full train to score validation once.
        pipeline = build_pipeline().fit(X_train, y_train)
        val_metrics = regression_metrics(y_val, pipeline.predict(X_val))

        # Record cap metadata and the number of training rows kept/dropped.
        row = {
            "adr_cap_train": "none" if adr_cap is None else adr_cap,
            "n_train_original": len(X_train_original),
            "n_train_after_cap": len(X_train),
            "n_train_dropped": len(X_train_original) - len(X_train),
            "n_features": int(pipeline.named_steps["variance"].get_support().sum()),
            "n_validation": len(X_val),
        }
        # Convert negated CV scores to positive means/stds for every metric.
        for metric in SCORING:
            values = cv_result[f"test_{metric}"]
            if metric != "R2":
                values = -values
            row[f"cv_{metric}_mean"] = values.mean()
            row[f"cv_{metric}_std"] = values.std()
        # Add the validation metrics for this candidate cap.
        row.update({f"val_{metric}": value for metric, value in val_metrics.items()})
        rows.append(row)

    # Save the cap comparison table and print it for the discussion notes.
    table = pd.DataFrame(rows)
    path = output_dir / "adr_cap_experiment.csv"
    table.to_csv(path, index=False)
    print(table.round(4).to_string(index=False))
    print("saved:", path)
    return table


def load_final_test_split(data_dir=None):
    """Load the Milestone 2 test split for the already-selected cap variant."""
    # Resolve the split directory and exact test-split path.
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    test_path = data_dir / "test_regression.csv"
    # Refuse to continue if the locked test split has not been generated.
    if not test_path.exists():
        raise SystemExit(f"Milestone 2 test split not found: {test_path}")

    # Read the test split only for the final evaluation entry point.
    test = pd.read_csv(test_path)
    # Normalise column names exactly as done for train/validation.
    test = test.rename(columns=lambda column: str(column).strip())
    # Verify the target column and absence of missing values before scoring.
    if "ADR" not in test.columns:
        raise SystemExit("ADR is missing from the test split.")
    if test.isna().any().any():
        raise SystemExit("The test split contains missing values.")
    # Return test features and target separately for prediction/metrics.
    return test.drop(columns="ADR"), test["ADR"]


def run_final_test_evaluation(adr_cap=ADR_CAP, data_dir=None, output_dir=None):
    """Fit the selected cap on train and evaluate the locked test split once."""
    # Resolve directories; this function is the only path that reads test data.
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    # The locked test split is loaded only here for the already-selected cap variant.
    X_train, _, y_train, _ = load_regression_splits(data_dir)
    # Apply the final selected train-only ADR cap before fitting.
    X_train, y_train = apply_train_adr_cap(X_train, y_train, adr_cap)
    # Load the test split once for this final held-out evaluation.
    X_test, y_test = load_final_test_split(data_dir)
    # Guard against feature-order or feature-set mismatches before predicting.
    if list(X_train.columns) != list(X_test.columns):
        raise SystemExit("Train and test feature columns do not match.")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Fit the chosen baseline variant on the capped training split.
    pipeline = build_pipeline().fit(X_train, y_train)
    # Predict held-out ADR values and compute final test metrics.
    predictions = pipeline.predict(X_test)
    metrics = regression_metrics(y_test, predictions)
    # Assemble the final test metadata + metric row.
    row = {
        "model": MODEL_NAME,
        "config": "baseline (untuned, final selected ADR cap=none)" if adr_cap is None
        else f"baseline (untuned, final selected ADR cap={adr_cap:g})",
        "adr_cap_train": "none" if adr_cap is None else adr_cap,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }
    # Add final test metrics with the test_ prefix.
    row.update({f"test_{metric}": value for metric, value in metrics.items()})

    # Save final test metrics and per-row predictions/residuals.
    table = pd.DataFrame([row])
    metrics_path = output_dir / "adr_cap_final_test_metrics.csv"
    table.to_csv(metrics_path, index=False)
    predictions_path = output_dir / "adr_cap_final_test_predictions.csv"
    pd.DataFrame({
        "ActualADR": y_test.to_numpy(),
        "PredictedADR": predictions,
        "Residual": y_test.to_numpy() - predictions,
    }).to_csv(predictions_path, index=False)

    # Print the final test summary and saved output paths.
    print(table.set_index("model").T.round(4).to_string())
    print("saved:", metrics_path)
    print("saved:", predictions_path)
    return table


if __name__ == "__main__":
    # Running the module directly executes the baseline CV report.
    run_baseline_cv("all")
