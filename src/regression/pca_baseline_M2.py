"""PCA-Linear Regression experiments on the final B+D Milestone 2 split."""
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from src.regression.baseline_M2 import (
    DATA_DIR,
    OUTPUT_DIR,
    SCORING,
    build_pipeline as build_baseline_pipeline,
    load_regression_splits,
    regression_metrics,
)
RANDOM_STATE = 42
CV_FOLDS = 5
VARIANCE_LEVELS = (0.90, 0.95, 0.99)
CHOSEN_VARIANCE = 0.95
def build_pca_pipeline(n_components):
    """Return an unfitted PCA-Linear Regression pipeline."""
    return Pipeline([
        ("pca", PCA(n_components=n_components, random_state=RANDOM_STATE)),
        ("model", LinearRegression()),
    ])
def explained_variance_table(X_train):
    """Fit PCA on train only and return per-component explained variance."""
    pca = PCA(n_components=None, random_state=RANDOM_STATE)
    pca.fit(X_train)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    return pd.DataFrame({
        "component": np.arange(1, len(pca.explained_variance_ratio_) + 1),
        "eigenvalue": pca.explained_variance_,
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative_variance_ratio": cumulative,
    })
def minimum_components_for(explained, threshold):
    """Return smallest component count reaching a cumulative variance threshold."""
    cumulative = explained["cumulative_variance_ratio"].to_numpy()
    indices = np.flatnonzero(cumulative >= threshold)
    if indices.size == 0:
        return int(len(cumulative))
    return int(indices[0] + 1)
def save_variance_plot(explained, path):
    """Save scree and cumulative explained-variance plots."""
    components = explained["component"]
    ratios = explained["explained_variance_ratio"] * 100.0
    cumulative = explained["cumulative_variance_ratio"] * 100.0
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(components, ratios, color="#2a78d6")
    axes[0].set_xlabel("Principal component")
    axes[0].set_ylabel("Explained variance (%)")
    axes[0].set_title("Scree plot (B+D, train only)")
    axes[1].plot(components, cumulative, color="#2a78d6", marker="o", markersize=3)
    for level in (90, 95, 99):
        axes[1].axhline(level, color="0.65", linestyle="--", linewidth=0.7)
        axes[1].text(
            len(components), level + 0.8, f"{level}%",
            ha="right", va="bottom", fontsize=8, color="0.35",
        )
    axes[1].set_xlabel("Principal component")
    axes[1].set_ylabel("Cumulative explained variance (%)")
    axes[1].set_title("Cumulative variance (B+D, train only)")
    axes[1].set_ylim(0, 103)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
def evaluate_representation(name, pipeline, X_train, y_train, X_val, y_val):
    """Return CV and validation metrics for one representation."""
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    started = time.perf_counter()
    result = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=SCORING,
        n_jobs=1,
    )
    fit_time = time.perf_counter() - started
    validation_pipeline = pipeline.fit(X_train, y_train)
    pred = validation_pipeline.predict(X_val)
    metrics = regression_metrics(y_val, pred)
    row = {
        "representation": name,
        "cv_RMSE_mean": -float(result["test_RMSE"].mean()),
        "cv_RMSE_std": float(result["test_RMSE"].std()),
        "cv_R2_mean": float(result["test_R2"].mean()),
        "val_MAE": metrics["MAE"],
        "val_MSE": metrics["MSE"],
        "val_RMSE": metrics["RMSE"],
        "val_R2": metrics["R2"],
        "fit_time_s": fit_time,
    }
    return row
def run_pca_experiment(data_dir=None, output_dir=None):
    """Run B+D PCA analysis and PCA-Linear Regression experiments."""
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    X_train, X_val, y_train, y_val = load_regression_splits(data_dir)
    explained = explained_variance_table(X_train)
    component_counts = {
        level: minimum_components_for(explained, level)
        for level in VARIANCE_LEVELS
    }
    chosen = component_counts[CHOSEN_VARIANCE]
    explained_path = output_dir / "pca_bd_explained_variance.csv"
    plot_path = output_dir / "pca_bd_explained_variance.png"
    metrics_path = output_dir / "pca_bd_linear_regression_metrics.csv"
    explained.to_csv(explained_path, index=False)
    save_variance_plot(explained, plot_path)
    rows = []
    baseline_row = evaluate_representation(
        "No PCA (Linear Regression)", build_baseline_pipeline(), X_train, y_train, X_val, y_val
    )
    baseline_row.update({
        "n_components": int(X_train.shape[1]),
        "cumulative_explained_variance": 1.0,
        "note": "VarianceThreshold + Linear Regression baseline",
    })
    rows.append(baseline_row)
    for level, n_components in component_counts.items():
        row = evaluate_representation(
            f"PCA {level:.0%} variance ({n_components} components)",
            build_pca_pipeline(n_components),
            X_train,
            y_train,
            X_val,
            y_val,
        )
        row.update({
            "n_components": n_components,
            "cumulative_explained_variance": float(
                explained.loc[n_components - 1, "cumulative_variance_ratio"]
            ),
            "note": "PCA fitted inside pipeline on each train fold",
        })
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(metrics_path, index=False)
    print(table.round(4).to_string(index=False))
    print("chosen_components_95", chosen)
    for level, n_components in component_counts.items():
        print(f"components_{int(level * 100)}", n_components)
    print("saved:", explained_path)
    print("saved:", plot_path)
    print("saved:", metrics_path)
    return table
if __name__ == "__main__":
    run_pca_experiment()
