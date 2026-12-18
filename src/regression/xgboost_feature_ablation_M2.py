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
# Ordered variants show the cumulative effect of adding feature groups.
VARIANTS = (
    ("baseline", ()),
    ("A", ("A",)),
    ("A+B", ("A", "B")),
    ("A+B+C", ("A", "B", "C")),
    ("A+B+C+D", ("A", "B", "C", "D")),
    ("A+B+D (follow-up)", ("A", "B", "D")),
    ("B+D (follow-up)", ("B", "D")),
)
# Categorical columns are one-hot encoded; all other selected columns are scaled.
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
    # Read the cleaned regression table; ADR is separated as the target below.
    cleaned = pd.read_csv(data_dir / "regression_cleaned.csv")
    # Recreate engineered features from raw cleaned columns using Milestone 2 groups.
    features = add_engineered_features(cleaned.drop(columns=["ADR"]), ALL_FEATURE_GROUPS)
    target = cleaned["ADR"]
    # Same seeded two-stage split as Regression_M2.py, rebuilt in memory only.
    X_temp, _, y_temp, _ = train_test_split(features, target, test_size=0.15, random_state=42)
    # Split the remaining 85% into train/validation using the matching ratio/seed.
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.1765, random_state=42
    )
    return X_train, X_val, y_train, y_val


def _transform_variant(train, val, groups):
    """Apply the existing train-only scaler/encoder convention to one variant."""
    # Keep only the selected feature groups in the same order for train and val.
    train_selected = select_feature_groups(train, groups)
    val_selected = select_feature_groups(val, groups)
    # Every selected column not listed as categorical is treated as numerical.
    numerical_cols = [col for col in train_selected.columns if col not in CATEGORICAL_COLS]
    # Encoders and scalers are fitted on the training variant only.
    encoder = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
    encoder.fit(train_selected[list(CATEGORICAL_COLS)])
    # Standardise numerical columns using training-only moments.
    scaler = StandardScaler()
    scaler.fit(train_selected[numerical_cols])
    # Transform both splits with the same fitted preprocessing objects.
    train_matrix = _combine(train_selected, numerical_cols, scaler, encoder)
    val_matrix = _combine(val_selected, numerical_cols, scaler, encoder)
    return train_matrix, val_matrix


def _combine(frame, numerical_cols, scaler, encoder):
    """Combine scaled numeric columns and one-hot columns."""
    # Transform numeric columns and keep their original names and row index.
    num_df = pd.DataFrame(
        scaler.transform(frame[numerical_cols]),
        columns=numerical_cols,
        index=frame.index,
    )
    # Transform categorical columns into named one-hot indicator columns.
    cat_df = pd.DataFrame(
        encoder.transform(frame[list(CATEGORICAL_COLS)]),
        columns=encoder.get_feature_names_out(list(CATEGORICAL_COLS)),
        index=frame.index,
    )
    # Concatenate numeric and categorical blocks side by side into one matrix.
    return pd.concat([num_df, cat_df], axis=1)


def run_feature_group_ablation(data_dir=None, output_dir=None):
    """Score each sequential feature group with CV and validation, never reading test."""
    # Resolve data/output paths and ensure the output directory exists.
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    # Rebuild the fixed train/validation split without reading the locked test set.
    X_train, X_val, y_train, y_val = _split_cleaned(data_dir)
    # Each variant uses identical shuffled folds for paired CV comparisons.
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    # Collect one aggregate row per variant and one row per CV fold.
    rows = []
    fold_rows = []
    # Evaluate each feature-group variant with the same XGBoost defaults.
    for name, groups in VARIANTS:
        # Build train/validation matrices using this variant's selected groups.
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
        # Record each fold's positive RMSE so paired deltas can be computed later.
        for fold_index, fold_rmse in enumerate(-cv_result["test_RMSE"], start=1):
            fold_rows.append({
                "feature_set": name,
                "fold": fold_index,
                "cv_RMSE": float(fold_rmse),
            })
        # Refit the variant on the full training matrix to score validation once.
        model = build_model()
        model.fit(train_variant, y_train)
        val_pred = model.predict(val_variant)
        val_metrics = regression_metrics(y_val, val_pred)
        # Start the aggregate row with variant metadata and fold count.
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
        # Convert negated sklearn CV scores to positive means/stds.
        for metric in SCORING:
            values = cv_result[f"test_{metric}"]
            if metric != "R2":
                values = -values
            row[f"cv_{metric}_mean"] = float(values.mean())
            row[f"cv_{metric}_std"] = float(values.std())
        # Add validation metrics and total elapsed time for this variant.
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
    # Align each variant's folds against the baseline folds for paired deltas.
    baseline_folds = folds[folds["feature_set"] == "baseline"].set_index("fold")["cv_RMSE"]
    print("Paired CV RMSE deltas vs baseline (positive is better):")
    for name, _ in VARIANTS[1:]:
        # Positive delta means the variant has lower CV RMSE than baseline.
        variant_folds = folds[folds["feature_set"] == name].set_index("fold")["cv_RMSE"]
        deltas = baseline_folds - variant_folds
        # Report mean delta, standard error and win count across folds.
        print(f"  {name:20s} mean={deltas.mean():.5f} se={deltas.std() / len(deltas) ** 0.5:.5f} "
              f"wins={(deltas > 0).sum()}/{len(deltas)}")
    # Print the compact main results table and saved paths.
    print(table[[
        "feature_set", "n_features", "cv_RMSE_mean", "cv_RMSE_std",
        "val_MAE", "val_RMSE", "val_R2",
    ]].round(5).to_string(index=False))
    print("saved:", path)
    print("saved:", folds_path)
    return table


if __name__ == "__main__":
    # Running directly executes the feature-group ablation report.
    run_feature_group_ablation()
