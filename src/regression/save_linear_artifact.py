"""Fit and save the baseline Linear Regression artifact.

The model is fitted on the training split only. The validation and test splits
are not read here.

Run from the repository root:
    python src/regression/save_linear_artifact.py
"""
import sys
from pathlib import Path

import joblib

# Run as a script (`python src/regression/save_linear_artifact.py`): put the repo root on the
# import path so `from src...` works.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.loader import PROJECT_ROOT
from src.regression.baseline_M2 import build_pipeline, load_regression_splits

# Standard artifact path read by saved-artifact inference and the page.
ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "regression_linear_regression.pkl"


def save_linear_artifact(artifact_path=None, data_dir=None):
    """Fit the OLS baseline on train and save a prediction-ready bundle."""
    # Read the training split only; validation and test are never loaded.
    X_train, _, y_train, _ = load_regression_splits(data_dir)
    # Fit the same VarianceThreshold + OLS pipeline used by the baseline reports.
    estimator = build_pipeline().fit(X_train, y_train)
    # Bundle model metadata with the fitted pipeline for saved-artifact inference.
    payload = {
        "model_name": "linear_regression",
        "config": "baseline",
        "params": {},
        # Store exact training column order so inference can align input features.
        "feature_columns": list(X_train.columns),
        "estimator": estimator,
    }
    # Resolve the target path, allowing tests to redirect to a temp directory.
    path = Path(artifact_path) if artifact_path is not None else ARTIFACT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    # Persist the prediction-ready bundle under artifacts/.
    joblib.dump(payload, path)
    print("saved:", path)
    return path


if __name__ == "__main__":
    # Running directly fits and writes the default baseline artifact.
    save_linear_artifact()
