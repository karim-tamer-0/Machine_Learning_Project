"""Validation-only XGBoost ablation rebuilt in memory from cleaned Milestone 2 data."""
import time
from pathlib import Path
import pandas as pd
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.Preprocessing.Regression.features_M2 import ALL_FEATURE_GROUPS, add_engineered_features, select_feature_groups
from src.regression.baseline_M2 import (
    DATA_DIR,
    OUTPUT_DIR,
    SCORING,
    regression_metrics,
)
from src.regression.xgboost_regressor import CV_FOLDS, RANDOM_STATE, build_model
VARIANTS = (
    ("baseline", ()),
    ("A", ("A",)),
    ("A+B", ("A", "B")),
    ("A+B+C", ("A", "B", "C")),
    ("A+B+C+D", ("A", "B", "C", "D")),
    ("A+B+D (follow-up)", ("A", "B", "D")),
    ("B+D (follow-up)", ("B", "D")),
)
CATEGORICAL_COLS = (
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "DepositType",
    "CustomerType",
)
def _split_cleaned(data_dir):
    """Rebuild the unchanged train/validation split from cleaned data."""
    cleaned = pd.read_csv(data_dir / "regression_cleaned.csv")
    features = add_engineered_features(cleaned.drop(columns=["ADR"]), ALL_FEATURE_GROUPS)
    target = cleaned["ADR"]
    # Same seeded two-stage split as Regression_M2.py, rebuilt in memory only.
    X_temp, _, y_temp, _ = train_test_split(features, target, test_size=0.15, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.1765, random_state=42
    )
    return X_train, X_val, y_train, y_val
def _transform_variant(train, val, groups):
    """Apply the existing train-only scaler/encoder convention to one variant."""
    train_selected = select_feature_groups(train, groups)
    val_selected = select_feature_groups(val, groups)
    numerical_cols = [col for col in train_selected.columns if col not in CATEGORICAL_COLS]
    # Encoders and scalers are fitted on the training variant only.
    encoder = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
    encoder.fit(train_selected[list(CATEGORICAL_COLS)])
    scaler = StandardScaler()
    scaler.fit(train_selected[numerical_cols])
    train_matrix = _combine(train_selected, numerical_cols, scaler, encoder)
    val_matrix = _combine(val_selected, numerical_cols, scaler, encoder)
    return train_matrix, val_matrix
def _combine(frame, numerical_cols, scaler, encoder):
    """Combine scaled numeric columns and one-hot columns."""
    num_df = pd.DataFrame(
        scaler.transform(frame[numerical_cols]),
        columns=numerical_cols,
        index=frame.index,
    )
    cat_df = pd.DataFrame(
        encoder.transform(frame[list(CATEGORICAL_COLS)]),
        columns=encoder.get_feature_names_out(list(CATEGORICAL_COLS)),
        index=frame.index,
    )
    return pd.concat([num_df, cat_df], axis=1)
def run_feature_group_ablation(data_dir=None, output_dir=None):
    """Score each sequential feature group with CV and validation, never reading test."""
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    X_train, X_val, y_train, y_val = _split_cleaned(data_dir)
    # Each variant uses identical shuffled folds for paired CV comparisons.
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    fold_rows = []
    for name, groups in VARIANTS:
        train_variant, val_variant = _transform_variant(X_train, X_val, groups)
        # CV stays on train; validation is scored after fitting the variant.
        started = time.perf_counter()
        cv_result = cross_validate(
            build_model(),
            train_variant,
            y_train,
            cv=cv,
            scoring=SCORING,
            return_train_score=False,
            n_jobs=1,
        )
        for fold_index, fold_rmse in enumerate(-cv_result["test_RMSE"], start=1):
            fold_rows.append({
                "feature_set": name,
                "fold": fold_index,
                "cv_RMSE": float(fold_rmse),
            })
        model = build_model()
        model.fit(train_variant, y_train)
        val_pred = model.predict(val_variant)
        val_metrics = regression_metrics(y_val, val_pred)
        row = {
            "model": "xgboost",
            "config": "default untuned",
            "feature_set": name,
            "added_groups": ",".join(groups) if groups else "none",
            "n_features": train_variant.shape[1],
            "n_train": len(train_variant),
            "n_validation": len(val_variant),
            "cv_folds": cv.get_n_splits(),
        }
        for metric in SCORING:
            values = cv_result[f"test_{metric}"]
            if metric != "R2":
                values = -values
            row[f"cv_{metric}_mean"] = float(values.mean())
            row[f"cv_{metric}_std"] = float(values.std())
        row.update({f"val_{metric}": value for metric, value in val_metrics.items()})
        row["total_time_s"] = time.perf_counter() - started
        rows.append(row)
    # Persist full variant metrics and per-fold CV RMSE tables.
    table = pd.DataFrame(rows)
    path = output_dir / "xgboost_feature_group_ablation.csv"
    table.to_csv(path, index=False)
    folds = pd.DataFrame(fold_rows)
    folds_path = output_dir / "xgboost_feature_group_ablation_folds.csv"
    folds.to_csv(folds_path, index=False)
    baseline_folds = folds[folds["feature_set"] == "baseline"].set_index("fold")["cv_RMSE"]
    print("Paired CV RMSE deltas vs baseline (positive is better):")
    for name, _ in VARIANTS[1:]:
        variant_folds = folds[folds["feature_set"] == name].set_index("fold")["cv_RMSE"]
        deltas = baseline_folds - variant_folds
        print(f"  {name:20s} mean={deltas.mean():.5f} se={deltas.std() / len(deltas) ** 0.5:.5f} "
              f"wins={(deltas > 0).sum()}/{len(deltas)}")
    print(table[[
        "feature_set", "n_features", "cv_RMSE_mean", "cv_RMSE_std",
        "val_MAE", "val_RMSE", "val_R2",
    ]].round(5).to_string(index=False))
    print("saved:", path)
    print("saved:", folds_path)
    return table
if __name__ == "__main__":
    run_feature_group_ablation()
