"""Repeated-CV confirmation for the Milestone 2 ADR feature set."""
import time
from pathlib import Path
import pandas as pd
from sklearn.model_selection import KFold, cross_validate
from src.regression.baseline_M2 import DATA_DIR, OUTPUT_DIR, SCORING, regression_metrics
from src.regression.random_forest import build_model as build_random_forest
from src.regression.xgboost_feature_ablation_M2 import _split_cleaned, _transform_variant
from src.regression.xgboost_regressor import build_model as build_xgboost
# Both model families are evaluated on the exact same repeated folds.
MODEL_BUILDERS = {
    "random_forest": build_random_forest,
    "xgboost": build_xgboost,
}
# Three variants compare the baseline, candidate switch B+D and reference A+B+D.
VARIANTS = (
    ("baseline", ()),
    ("B+D", ("B", "D")),
    ("A+B+D", ("A", "B", "D")),
)
# Three KFold seeds create 15 fold fits per variant/model (3 repeats x 5 folds).
SPLIT_SEEDS = (42, 43, 44)
# Each repeated KFold uses the standard five folds.
N_SPLITS = 5
# Reference feature set used to test B+D against the current best variant.
REFERENCE_VARIANT = "A+B+D"
# Baseline feature set used for the main switch comparison.
BASELINE_VARIANT = "baseline"
# Candidate feature set considered for switching.
SWITCH_VARIANT = "B+D"
# B+D validation RMSE may not be worse than baseline by more than this guard.
VALIDATION_RMSE_GUARD = 0.10


def _build_repeated_splits(X_train):
    """Build identical 5x3 fold assignments for all variants and models."""
    # Store fold index pairs and their (seed, fold number) metadata separately.
    splits = []
    split_metadata = []
    # Build the same fold order for every model and variant from each seed.
    for seed in SPLIT_SEEDS:
        # Seeded shuffled KFold defines one repeat of five folds.
        kfold = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for fold_index, (train_index, validation_index) in enumerate(kfold.split(X_train), start=1):
            # Append the fold's row indices and identifying metadata.
            splits.append((train_index, validation_index))
            split_metadata.append((seed, fold_index))
    return splits, split_metadata


def _fold_metrics(cv_result, fold_index):
    """Return one fold's non-negative CV metrics."""
    metrics = {}
    # sklearn stores error scores negated, so flip MAE/MSE/RMSE back to positive.
    for metric in SCORING:
        value = float(cv_result[f"test_{metric}"][fold_index])
        # R2 keeps its sign because higher is already better.
        if metric != "R2":
            value = -value
        metrics[metric] = value
    return metrics


def _paired_summary(folds, model_name, variant_name, reference_name, reference_column):
    """Return paired RMSE delta statistics versus one reference variant."""
    # Restrict the fold table to the current model family.
    model_folds = folds[folds["model"] == model_name]
    # Index candidate and reference folds by (repeat seed, fold) for pairing.
    variant = model_folds[model_folds["feature_set"] == variant_name].set_index(["repeat_seed", "fold"])
    reference = model_folds[model_folds["feature_set"] == reference_name].set_index(["repeat_seed", "fold"])
    # Positive delta means the candidate variant has lower CV RMSE than the reference.
    deltas = reference["cv_RMSE"] - variant["cv_RMSE"]
    # Summarise mean, standard error and win count across all repeated folds.
    summary = {
        f"{reference_column}_mean": float(deltas.mean()),
        f"{reference_column}_se": float(deltas.std() / len(deltas) ** 0.5),
        f"{reference_column}_wins": f"{int((deltas > 0).sum())}/{len(deltas)}",
    }
    # Also report the mean delta separately for each repeat seed.
    for seed in SPLIT_SEEDS:
        seed_deltas = deltas[deltas.index.get_level_values("repeat_seed") == seed]
        summary[f"{reference_column}_repeat_{seed}"] = float(seed_deltas.mean())
    return summary


def _metric(table, model_name, variant_name, column):
    """Read one metric from the confirmation table."""
    # Match both model and feature-set labels before taking the single row.
    selected = table[(table["model"] == model_name) & (table["feature_set"] == variant_name)]
    # Return the requested numeric metric from that row.
    return float(selected[column].iloc[0])


def run_feature_set_confirmation(data_dir=None, output_dir=None):
    """Run repeated train-only CV and fixed-validation confirmation without test access."""
    # Resolve directories and ensure outputs can be written.
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    # Rebuild the fixed train/validation split from cleaned data; test is not read.
    X_train_raw, X_validation_raw, y_train, y_validation = _split_cleaned(data_dir)
    # Create one shared list of 5x3 folds used by every model/variant pair.
    splits, split_metadata = _build_repeated_splits(X_train_raw)
    # Collect one aggregate row per model/variant and one row per fold fit.
    rows = []
    fold_rows = []
    # Evaluate every model/variant on the same 5x3 repeated KFold splits.
    for model_name, model_builder in MODEL_BUILDERS.items():
        for variant_name, groups in VARIANTS:
            # Log the start of each long-running combination for progress tracking.
            print(f"START {model_name} {variant_name}", flush=True)
            started = time.perf_counter()
            # Rebuild this variant's train/validation matrices with train-only fitting.
            train_variant, validation_variant = _transform_variant(
                X_train_raw, X_validation_raw, groups
            )
            # Run 15 fold fits (3 repeats x 5 folds) on the training variant only.
            cv_result = cross_validate(
                model_builder(),
                train_variant,
                y_train,
                cv=splits,
                scoring=SCORING,
                return_train_score=False,
                n_jobs=1,
            )
            # Convert each of the 15 fold results into a row for paired analysis.
            for fold_index, (repeat_seed, fold_number) in enumerate(split_metadata):
                metrics = _fold_metrics(cv_result, fold_index)
                fold_row = {
                    "model": model_name,
                    "feature_set": variant_name,
                    "repeat_seed": repeat_seed,
                    "fold": fold_number,
                }
                # Add all four CV metrics for this fold fit and its fit time.
                fold_row.update({f"cv_{metric}": value for metric, value in metrics.items()})
                fold_row["fit_time_s"] = float(cv_result["fit_time"][fold_index])
                fold_rows.append(fold_row)
            # Score validation once after CV; rows are saved after all variants finish.
            model = model_builder()
            model.fit(train_variant, y_train)
            validation_metrics = regression_metrics(y_validation, model.predict(validation_variant))
            # Assemble aggregate metadata for this model/variant combination.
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
            # Aggregate the 15 fold scores into positive means and standard deviations.
            for metric in SCORING:
                values = cv_result[f"test_{metric}"]
                if metric != "R2":
                    values = -values
                row[f"cv_{metric}_mean"] = float(values.mean())
                row[f"cv_{metric}_std"] = float(values.std())
            # Add the one-shot validation metrics and append the aggregate row.
            row.update({f"val_{metric}": value for metric, value in validation_metrics.items()})
            rows.append(row)
            # Log a compact completion line with feature count and key scores.
            print(
                f"DONE {model_name} {variant_name} n={train_variant.shape[1]} "
                f"cvRMSE={row['cv_RMSE_mean']:.5f} valRMSE={row['val_RMSE']:.5f} "
                f"time={row['training_time_s']:.1f}s",
                flush=True,
            )
    # Convert accumulated records into the main and per-fold confirmation tables.
    table = pd.DataFrame(rows)
    folds = pd.DataFrame(fold_rows)
    # Attach paired delta summaries against baseline and the A+B+D reference.
    for model_name in MODEL_BUILDERS:
        for variant_name, _ in VARIANTS:
            # Compare this variant's fold RMSEs against baseline folds.
            baseline_summary = _paired_summary(
                folds, model_name, variant_name, BASELINE_VARIANT, "delta_vs_baseline"
            )
            # Compare the same folds against the current A+B+D reference.
            reference_summary = _paired_summary(
                folds, model_name, variant_name, REFERENCE_VARIANT, "delta_vs_abdp"
            )
            # Locate the matching aggregate row before merging summary columns.
            mask = (table["model"] == model_name) & (table["feature_set"] == variant_name)
            for column, value in {**baseline_summary, **reference_summary}.items():
                table.loc[mask, column] = value
    # Compute each row's validation RMSE difference from that model's baseline.
    table["val_rmse_minus_baseline"] = table["val_RMSE"] - table["val_RMSE"].where(
        table["feature_set"] == BASELINE_VARIANT
    ).groupby(table["model"]).transform("first")
    # Save confirmation tables and derive the pre-registered switch conditions.
    main_path = output_dir / "feature_set_confirmation.csv"
    folds_path = output_dir / "feature_set_confirmation_folds.csv"
    table.to_csv(main_path, index=False)
    folds.to_csv(folds_path, index=False)
    # Every switch condition must pass before recommending a feature-set change.
    conditions = {
        # Both models must improve CV RMSE over baseline when using B+D.
        "rf_bd_cv_delta_vs_baseline_positive": _metric(
            table, "random_forest", SWITCH_VARIANT, "delta_vs_baseline_mean"
        ) > 0,
        "xgb_bd_cv_delta_vs_baseline_positive": _metric(
            table, "xgboost", SWITCH_VARIANT, "delta_vs_baseline_mean"
        ) > 0,
        # B+D must also beat the current A+B+D reference on the paired folds.
        "rf_bd_cv_delta_vs_abdp_positive": _metric(
            table, "random_forest", SWITCH_VARIANT, "delta_vs_abdp_mean"
        ) > 0,
        "xgb_bd_cv_delta_vs_abdp_positive": _metric(
            table, "xgboost", SWITCH_VARIANT, "delta_vs_abdp_mean"
        ) > 0,
        # Validation RMSE degradation must stay within the pre-registered guard.
        "rf_bd_validation_rmse_guard": _metric(
            table, "random_forest", SWITCH_VARIANT, "val_rmse_minus_baseline"
        ) <= VALIDATION_RMSE_GUARD,
        "xgb_bd_validation_rmse_guard": _metric(
            table, "xgboost", SWITCH_VARIANT, "val_rmse_minus_baseline"
        ) <= VALIDATION_RMSE_GUARD,
    }
    # Print the full confirmation table for the discussion/report.
    print("\n=== Repeated-CV confirmation ===", flush=True)
    print(
        table[[
            "model", "feature_set", "n_features", "cv_RMSE_mean", "cv_RMSE_std",
            "val_MAE", "val_MSE", "val_RMSE", "val_R2", "training_time_s",
        ]].round(5).to_string(index=False),
        flush=True,
    )
    # Print the detailed paired deltas for the candidate B+D variant.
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
    # Print each condition and the final decision derived from their conjunction.
    print("\n=== Decision conditions ===", flush=True)
    for condition, passed in conditions.items():
        print(f"  {condition}: {passed}", flush=True)
    decision = "SWITCH TO B+D" if all(conditions.values()) else "KEEP CURRENT SET"
    print(f"\nDECISION: {decision}", flush=True)
    print("saved:", main_path, flush=True)
    print("saved:", folds_path, flush=True)
    return table, folds, conditions


if __name__ == "__main__":
    # Running directly executes the repeated-CV confirmation experiment.
    run_feature_set_confirmation()
