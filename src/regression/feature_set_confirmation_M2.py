"""Repeated-CV confirmation for the Milestone 2 ADR feature set."""
import time
from pathlib import Path
import pandas as pd
from sklearn.model_selection import KFold, cross_validate
from src.regression.baseline_M2 import DATA_DIR, OUTPUT_DIR, SCORING, regression_metrics
from src.regression.random_forest import build_model as build_random_forest
from src.regression.xgboost_feature_ablation_M2 import _split_cleaned, _transform_variant
from src.regression.xgboost_regressor import build_model as build_xgboost
MODEL_BUILDERS = {
    "random_forest": build_random_forest,
    "xgboost": build_xgboost,
}
VARIANTS = (
    ("baseline", ()),
    ("B+D", ("B", "D")),
    ("A+B+D", ("A", "B", "D")),
)
SPLIT_SEEDS = (42, 43, 44)
N_SPLITS = 5
REFERENCE_VARIANT = "A+B+D"
BASELINE_VARIANT = "baseline"
SWITCH_VARIANT = "B+D"
VALIDATION_RMSE_GUARD = 0.10
def _build_repeated_splits(X_train):
    """Build identical 5x3 fold assignments for all variants and models."""
    splits = []
    split_metadata = []
    # Build the same fold order for every model and variant from each seed.
    for seed in SPLIT_SEEDS:
        kfold = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for fold_index, (train_index, validation_index) in enumerate(kfold.split(X_train), start=1):
            splits.append((train_index, validation_index))
            split_metadata.append((seed, fold_index))
    return splits, split_metadata
def _fold_metrics(cv_result, fold_index):
    """Return one fold's non-negative CV metrics."""
    metrics = {}
    # sklearn stores error scores negated, so flip MAE/MSE/RMSE back to positive.
    for metric in SCORING:
        value = float(cv_result[f"test_{metric}"][fold_index])
        if metric != "R2":
            value = -value
        metrics[metric] = value
    return metrics
def _paired_summary(folds, model_name, variant_name, reference_name, reference_column):
    """Return paired RMSE delta statistics versus one reference variant."""
    model_folds = folds[folds["model"] == model_name]
    variant = model_folds[model_folds["feature_set"] == variant_name].set_index(["repeat_seed", "fold"])
    reference = model_folds[model_folds["feature_set"] == reference_name].set_index(["repeat_seed", "fold"])
    # Positive delta means the candidate variant has lower CV RMSE than the reference.
    deltas = reference["cv_RMSE"] - variant["cv_RMSE"]
    summary = {
        f"{reference_column}_mean": float(deltas.mean()),
        f"{reference_column}_se": float(deltas.std() / len(deltas) ** 0.5),
        f"{reference_column}_wins": f"{int((deltas > 0).sum())}/{len(deltas)}",
    }
    for seed in SPLIT_SEEDS:
        seed_deltas = deltas[deltas.index.get_level_values("repeat_seed") == seed]
        summary[f"{reference_column}_repeat_{seed}"] = float(seed_deltas.mean())
    return summary
def _metric(table, model_name, variant_name, column):
    """Read one metric from the confirmation table."""
    selected = table[(table["model"] == model_name) & (table["feature_set"] == variant_name)]
    return float(selected[column].iloc[0])
def run_feature_set_confirmation(data_dir=None, output_dir=None):
    """Run repeated train-only CV and fixed-validation confirmation without test access."""
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    # Rebuild the fixed train/validation split from cleaned data; test is not read.
    X_train_raw, X_validation_raw, y_train, y_validation = _split_cleaned(data_dir)
    splits, split_metadata = _build_repeated_splits(X_train_raw)
    rows = []
    fold_rows = []
    # Evaluate every model/variant on the same 5x3 repeated KFold splits.
    for model_name, model_builder in MODEL_BUILDERS.items():
        for variant_name, groups in VARIANTS:
            print(f"START {model_name} {variant_name}", flush=True)
            started = time.perf_counter()
            train_variant, validation_variant = _transform_variant(
                X_train_raw, X_validation_raw, groups
            )
            cv_result = cross_validate(
                model_builder(),
                train_variant,
                y_train,
                cv=splits,
                scoring=SCORING,
                return_train_score=False,
                n_jobs=1,
            )
            for fold_index, (repeat_seed, fold_number) in enumerate(split_metadata):
                metrics = _fold_metrics(cv_result, fold_index)
                fold_row = {
                    "model": model_name,
                    "feature_set": variant_name,
                    "repeat_seed": repeat_seed,
                    "fold": fold_number,
                }
                fold_row.update({f"cv_{metric}": value for metric, value in metrics.items()})
                fold_row["fit_time_s"] = float(cv_result["fit_time"][fold_index])
                fold_rows.append(fold_row)
            # Score validation once after CV; rows are saved after all variants finish.
            model = model_builder()
            model.fit(train_variant, y_train)
            validation_metrics = regression_metrics(y_validation, model.predict(validation_variant))
            row = {
                "model": model_name,
                "config": "default untuned",
                "feature_set": variant_name,
                "added_groups": ",".join(groups) if groups else "none",
                "n_features": train_variant.shape[1],
                "n_train": len(train_variant),
                "n_validation": len(validation_variant),
                "cv_folds": len(splits),
                "repeats": len(SPLIT_SEEDS),
                "training_time_s": time.perf_counter() - started,
            }
            for metric in SCORING:
                values = cv_result[f"test_{metric}"]
                if metric != "R2":
                    values = -values
                row[f"cv_{metric}_mean"] = float(values.mean())
                row[f"cv_{metric}_std"] = float(values.std())
            row.update({f"val_{metric}": value for metric, value in validation_metrics.items()})
            rows.append(row)
            print(
                f"DONE {model_name} {variant_name} n={train_variant.shape[1]} "
                f"cvRMSE={row['cv_RMSE_mean']:.5f} valRMSE={row['val_RMSE']:.5f} "
                f"time={row['training_time_s']:.1f}s",
                flush=True,
            )
    table = pd.DataFrame(rows)
    folds = pd.DataFrame(fold_rows)
    for model_name in MODEL_BUILDERS:
        for variant_name, _ in VARIANTS:
            baseline_summary = _paired_summary(
                folds, model_name, variant_name, BASELINE_VARIANT, "delta_vs_baseline"
            )
            reference_summary = _paired_summary(
                folds, model_name, variant_name, REFERENCE_VARIANT, "delta_vs_abdp"
            )
            mask = (table["model"] == model_name) & (table["feature_set"] == variant_name)
            for column, value in {**baseline_summary, **reference_summary}.items():
                table.loc[mask, column] = value
    table["val_rmse_minus_baseline"] = table["val_RMSE"] - table["val_RMSE"].where(
        table["feature_set"] == BASELINE_VARIANT
    ).groupby(table["model"]).transform("first")
    # Save confirmation tables and derive the pre-registered switch conditions.
    main_path = output_dir / "feature_set_confirmation.csv"
    folds_path = output_dir / "feature_set_confirmation_folds.csv"
    table.to_csv(main_path, index=False)
    folds.to_csv(folds_path, index=False)
    conditions = {
        "rf_bd_cv_delta_vs_baseline_positive": _metric(
            table, "random_forest", SWITCH_VARIANT, "delta_vs_baseline_mean"
        ) > 0,
        "xgb_bd_cv_delta_vs_baseline_positive": _metric(
            table, "xgboost", SWITCH_VARIANT, "delta_vs_baseline_mean"
        ) > 0,
        "rf_bd_cv_delta_vs_abdp_positive": _metric(
            table, "random_forest", SWITCH_VARIANT, "delta_vs_abdp_mean"
        ) > 0,
        "xgb_bd_cv_delta_vs_abdp_positive": _metric(
            table, "xgboost", SWITCH_VARIANT, "delta_vs_abdp_mean"
        ) > 0,
        "rf_bd_validation_rmse_guard": _metric(
            table, "random_forest", SWITCH_VARIANT, "val_rmse_minus_baseline"
        ) <= VALIDATION_RMSE_GUARD,
        "xgb_bd_validation_rmse_guard": _metric(
            table, "xgboost", SWITCH_VARIANT, "val_rmse_minus_baseline"
        ) <= VALIDATION_RMSE_GUARD,
    }
    print("\n=== Repeated-CV confirmation ===", flush=True)
    print(
        table[[
            "model", "feature_set", "n_features", "cv_RMSE_mean", "cv_RMSE_std",
            "val_MAE", "val_MSE", "val_RMSE", "val_R2", "training_time_s",
        ]].round(5).to_string(index=False),
        flush=True,
    )
    print("\n=== B+D paired deltas ===", flush=True)
    print(
        table[
            table["feature_set"] == SWITCH_VARIANT
        ][[
            "model", "delta_vs_baseline_mean", "delta_vs_baseline_se",
            "delta_vs_baseline_wins", "delta_vs_baseline_repeat_42",
            "delta_vs_baseline_repeat_43", "delta_vs_baseline_repeat_44",
            "delta_vs_abdp_mean", "delta_vs_abdp_se", "delta_vs_abdp_wins",
            "delta_vs_abdp_repeat_42", "delta_vs_abdp_repeat_43",
            "delta_vs_abdp_repeat_44", "val_rmse_minus_baseline",
        ]].round(5).to_string(index=False),
        flush=True,
    )
    print("\n=== Decision conditions ===", flush=True)
    for condition, passed in conditions.items():
        print(f"  {condition}: {passed}", flush=True)
    decision = "SWITCH TO B+D" if all(conditions.values()) else "KEEP CURRENT SET"
    print(f"\nDECISION: {decision}", flush=True)
    print("saved:", main_path, flush=True)
    print("saved:", folds_path, flush=True)
    return table, folds, conditions
if __name__ == "__main__":
    run_feature_set_confirmation()
