"""Gain and validation permutation importance for the untuned B+D XGBoost baseline."""
from pathlib import Path
import pandas as pd
from sklearn.inspection import permutation_importance
from src.regression.baseline_M2 import DATA_DIR, OUTPUT_DIR, load_regression_splits
from src.regression.xgboost_regressor import build_model
# Seed fixes the random feature shuffles used for permutation importance.
RANDOM_STATE = 42
# Average each feature's permutation effect over five shuffled repeats.
N_REPEATS = 5
# Number of top-ranked features saved to the compact top-15 tables.
TOP_N = 15


def gain_importance_table(model, feature_names):
    """Return gain importance for every training feature."""
    # Read the booster's internal gain score keyed by feature name.
    scores = model.get_booster().get_score(importance_type="gain")
    # Reindex over all training columns so unused features appear with zero gain.
    values = pd.Series(scores, dtype=float).reindex(feature_names, fill_value=0.0)
    # Convert the Series to a tidy feature/score table sorted strongest first.
    return (
        values.rename("gain_importance")
        .rename_axis("feature")
        .reset_index()
        .sort_values("gain_importance", ascending=False)
    )


def run_importance_report(data_dir=None, output_dir=None):
    """Fit train-only XGBoost, then report gain and validation permutation importance."""
    # Resolve the split and output directories for this report.
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    # Load train and validation only; the test split is never touched.
    X_train, X_val, y_train, y_val = load_regression_splits(data_dir)
    # Fit on train only; permutation importance is measured on validation.
    model = build_model()
    model.fit(X_train, y_train)
    # Compute gain importance over all training features from the fitted booster.
    gain = gain_importance_table(model, X_train.columns)
    # Measure validation RMSE degradation when each feature is shuffled.
    permutation = permutation_importance(
        model,
        X_val,
        y_val,
        scoring="neg_root_mean_squared_error",
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    # Build a tidy permutation table sorted by mean importance (largest first).
    perm_table = (
        pd.DataFrame({
            "feature": X_val.columns,
            "permutation_importance_mean": permutation.importances_mean,
            "permutation_importance_std": permutation.importances_std,
        })
        .sort_values("permutation_importance_mean", ascending=False)
    )
    # Save the full and top-15 importance tables for both methods.
    gain_path = output_dir / "xgboost_baseline_gain_importance.csv"
    gain_top_path = output_dir / "xgboost_baseline_gain_importance_top15.csv"
    perm_path = output_dir / "xgboost_baseline_permutation_importance.csv"
    perm_top_path = output_dir / "xgboost_baseline_permutation_importance_top15.csv"
    gain.to_csv(gain_path, index=False)
    gain.head(TOP_N).to_csv(gain_top_path, index=False)
    perm_table.to_csv(perm_path, index=False)
    perm_table.head(TOP_N).to_csv(perm_top_path, index=False)
    # Print both top-15 tables so the run log shows the leading drivers.
    print("Top 15 gain importance")
    print(gain.head(TOP_N).to_string(index=False))
    print("\nTop 15 validation permutation importance")
    print(perm_table.head(TOP_N).to_string(index=False))
    # Report every saved path and return the two full importance tables.
    for path in (gain_path, gain_top_path, perm_path, perm_top_path):
        print("saved:", path)
    return gain, perm_table


if __name__ == "__main__":
    # Running directly generates both gain and permutation importance reports.
    run_importance_report()
