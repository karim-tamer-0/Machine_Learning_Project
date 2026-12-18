"""Gain and validation permutation importance for the untuned B+D XGBoost baseline."""
from pathlib import Path
import pandas as pd
from sklearn.inspection import permutation_importance
from src.regression.baseline_M2 import DATA_DIR, OUTPUT_DIR, load_regression_splits
from src.regression.xgboost_regressor import build_model
RANDOM_STATE = 42
N_REPEATS = 5
TOP_N = 15
def gain_importance_table(model, feature_names):
    """Return gain importance for every training feature."""
    scores = model.get_booster().get_score(importance_type="gain")
    # Reindex over all training columns so unused features appear with zero gain.
    values = pd.Series(scores, dtype=float).reindex(feature_names, fill_value=0.0)
    return (
        values.rename("gain_importance")
        .rename_axis("feature")
        .reset_index()
        .sort_values("gain_importance", ascending=False)
    )
def run_importance_report(data_dir=None, output_dir=None):
    """Fit train-only XGBoost, then report gain and validation permutation importance."""
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    X_train, X_val, y_train, y_val = load_regression_splits(data_dir)
    # Fit on train only; permutation importance is measured on validation.
    model = build_model()
    model.fit(X_train, y_train)
    gain = gain_importance_table(model, X_train.columns)
    permutation = permutation_importance(
        model,
        X_val,
        y_val,
        scoring="neg_root_mean_squared_error",
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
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
    print("Top 15 gain importance")
    print(gain.head(TOP_N).to_string(index=False))
    print("\nTop 15 validation permutation importance")
    print(perm_table.head(TOP_N).to_string(index=False))
    for path in (gain_path, gain_top_path, perm_path, perm_top_path):
        print("saved:", path)
    return gain, perm_table
if __name__ == "__main__":
    run_importance_report()
