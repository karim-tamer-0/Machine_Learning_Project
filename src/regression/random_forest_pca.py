"""PCA experiments for the ADR Random Forest (baseline and tuned configurations).

For each Random Forest configuration (untuned baseline, tuned) the forest is
fitted on:

* the original 57 features (Milestone 2 B+D splits, no PCA), and
* PCA projections that keep 80%, 90%, 95% and 99% of the training variance.

Leakage control: the scaler and the PCA are fitted on the TRAINING split only
(inside one sklearn Pipeline) and merely applied to the validation split. The
number of components for each variance target is therefore chosen from training
data only. The validation split is used for comparison; the test split is never
loaded. The tuned hyperparameters come from the tuning run
(`random_forest_tuning_best.json`) and are not re-tuned for PCA features, so the
comparison isolates the effect of the representation.

Run from the repository root:

    python main.py pca --task regression --model random_forest
"""
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.regression.baseline_M2 import DATA_DIR, OUTPUT_DIR, load_regression_splits, regression_metrics
from src.regression.random_forest import MODEL_NAME, RANDOM_STATE, build_model

# =====================================================================
# SECTION 1: VARIANCE TARGETS & TUNED PARAMETER LOADER
# =====================================================================
# [VARIABLE / PARAM] Cumulative training-variance thresholds tested against None (all 57 features).
VARIANCE_TARGETS = (0.80, 0.90, 0.95, 0.99)


def load_tuned_params(output_dir=None):
    """Read the best Random Forest parameters saved by the tuning step."""
    # [DESIGN CHOICE] Reuse tuned hyperparameters from random_forest_tuning_best.json without
    # re-tuning per PCA threshold (ceteris paribus): isolates the effect of PCA representation.
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    path = output_dir / f"{MODEL_NAME}_tuning_best.json"
    if not path.exists():
        raise SystemExit(
            f"{path} not found. Run first: python main.py tune --task regression --model random_forest"
        )
    return json.loads(path.read_text())["best_params"]


# =====================================================================
# SECTION 2: LEAK-FREE PCA + RANDOM FOREST PIPELINE
# =====================================================================
def build_pipeline(rf_params, variance_target=None):
    """Return the unfitted pipeline: forest on original features, or on PCA scores."""
    if variance_target is None:
        return Pipeline([("model", build_model(**rf_params))])
    # [LEAKAGE CONTROL] Wrapping steps inside sklearn.pipeline.Pipeline guarantees that
    # VarianceThreshold, StandardScaler, and PCA learn statistics ONLY on X_train during
    # .fit(), and apply .transform() strictly without refitting on X_val during .predict().
    # [ML CONCEPT] Why each pre-PCA step is needed on top of Regression_M2.py splits:
    # 1. VarianceThreshold(0.0): removes any zero-variance column on train to prevent /0.
    # 2. StandardScaler(): Regression_M2 scaled numericals (std~1) but left 35 one-hot
    #    dummies as 0/1 (std < 0.5). Because PCA maximizes variance, re-standardizing all 57
    #    columns puts binary dummies and continuous features on equal variance footing.
    # 3. PCA(n_components=float, svd_solver="full"): runs exact SVD and retains the fewest
    #    orthogonal components k whose cumulative explained variance >= variance_target
    #    (yielding k = 31, 37, 42, 47 components for 80%, 90%, 95%, 99% on B+D train).
    return Pipeline([
        ("variance", VarianceThreshold(threshold=0.0)),
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=variance_target, svd_solver="full", random_state=RANDOM_STATE)),
        ("model", build_model(**rf_params)),
    ])


# =====================================================================
# SECTION 3: PCA VS ORIGINAL-FEATURE EXPERIMENT & DIAGNOSTIC PLOT
# =====================================================================
def run_pca_comparison(variance_targets=VARIANCE_TARGETS, tuned_params=None,
                       data_dir=None, output_dir=None):
    """Compare each forest configuration with and without PCA on the validation split."""
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    X_train, X_val, y_train, y_val = load_regression_splits(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if tuned_params is None:
        tuned_params = load_tuned_params(output_dir)

    # Evaluate 2 RF configs (untuned, tuned) x 5 representations (original + 4 PCA targets) = 10 runs.
    configs = [("baseline (untuned)", {}), ("tuned", tuned_params)]
    rows = []
    for config_name, params in configs:
        for target in (None,) + tuple(variance_targets):
            pipeline = build_pipeline(params, target)
            started = time.perf_counter()
            pipeline.fit(X_train, y_train)
            fit_time = time.perf_counter() - started
            train_metrics = regression_metrics(y_train, pipeline.predict(X_train))
            val_metrics = regression_metrics(y_val, pipeline.predict(X_val))
            if target is None:
                representation, n_components, retained = "original features", X_train.shape[1], 1.0
            else:
                # Inspect the train-fitted PCA step to record exact retained components & variance.
                pca = pipeline.named_steps["pca"]
                representation = f"PCA {int(round(target * 100))}% variance"
                n_components = int(pca.n_components_)
                retained = float(pca.explained_variance_ratio_.sum())
            row = {
                "model": MODEL_NAME,
                "config": config_name,
                "representation": representation,
                "n_components": n_components,
                "retained_variance": retained,
                "fit_time_s": fit_time,
                "train_R2": train_metrics["R2"],
            }
            row.update({f"val_{k}": v for k, v in val_metrics.items()})
            rows.append(row)
            print(f"{config_name:20s} {representation:22s} k={n_components:2d} "
                  f"val R2={val_metrics['R2']:.4f} MAE={val_metrics['MAE']:.3f}")

    # [ML CONCEPT - KEY DISCUSSION TAKEAWAY] Why PCA hurts Random Forest (tuned val R2 drops
    # from 0.8300 on 57 original features to 0.7408 at 99% / 47 PCs, and 0.6877 at 80% / 31 PCs):
    # 1. Axis-aligned vs rotated splits: CART trees split one coordinate at a time (x_j <= t),
    #    cleanly isolating binary room/segment dummies and calendar thresholds. PCA mixes
    #    features into dense rotated combinations (PCs), forcing inefficient staircase splits.
    # 2. Unsupervised objective: PCA preserves maximum X variance (correlations among one-hot
    #    dummies), not target (ADR) predictive power, so dropping 1-5% variance discards rare
    #    room-type/segment signals that drive high ADR bookings.
    table = pd.DataFrame(rows)
    baseline_rows = table[table["representation"] == "original features"].set_index("config")
    # Negative R2 change and positive RMSE change measure performance lost by PCA compression.
    table["val_R2_change_vs_original"] = table.apply(
        lambda r: r["val_R2"] - baseline_rows.loc[r["config"], "val_R2"], axis=1
    )
    table["val_RMSE_change_vs_original"] = table.apply(
        lambda r: r["val_RMSE"] - baseline_rows.loc[r["config"], "val_RMSE"], axis=1
    )
    table_path = output_dir / f"{MODEL_NAME}_pca_comparison.csv"
    table.to_csv(table_path, index=False)

    # Plot Validation R2 (higher is better) and Validation RMSE (lower is better) vs feature count.
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = {"baseline (untuned)": "#2a78d6", "tuned": "#d6702a"}
    for config_name, _ in configs:
        part = table[table["config"] == config_name].sort_values("n_components")
        axes[0].plot(part["n_components"], part["val_R2"], marker="o", label=config_name, color=colors[config_name])
        axes[1].plot(part["n_components"], part["val_RMSE"], marker="o", label=config_name, color=colors[config_name])
    axes[0].set_ylabel("Validation R²")
    axes[1].set_ylabel("Validation RMSE")
    for axis in axes:
        axis.set_xlabel("Number of features / principal components")
        axis.grid(alpha=0.3)
    axes[0].legend()
    figure.suptitle(
        f"Random Forest: original features vs PCA "
        f"(rightmost point = original {X_train.shape[1]} features)"
    )
    figure.tight_layout()
    plot_path = output_dir / f"{MODEL_NAME}_pca_comparison.png"
    figure.savefig(plot_path, dpi=150)
    plt.close(figure)

    print("saved:", table_path)
    print("saved:", plot_path)
    return table


if __name__ == "__main__":
    run_pca_comparison()
