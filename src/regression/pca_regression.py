"""PCA baseline for Linear Regression; PCA is fitted on training data only."""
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
    DATA_DIR, PROJECT_ROOT, SCORING, load_regression_splits, regression_metrics,
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "regression" / "pca"
RANDOM_STATE = 42
CV_FOLDS = 5
VARIANCE_TARGETS = (0.80, 0.85, 0.90, 0.95, 0.99)
COMPONENT_COUNTS = (2, 3)

def new_pca(n_components=None):
    """Return an unfitted PCA transformer using the project seed."""
    return PCA(n_components=n_components, svd_solver="full",
               random_state=RANDOM_STATE)

def build_pca_pipeline(n_components):
    """Return a PCA-then-OLS pipeline with the requested component count."""
    return Pipeline([
        ("pca", new_pca(n_components)),
        ("model", LinearRegression()),
    ])

def build_baseline_pipeline():
    """Return the no-PCA Linear Regression baseline pipeline."""
    return Pipeline([("model", LinearRegression())])

def explained_variance_table(X_train):
    """Return eigenvalues and explained-variance ratios per component on train."""
    pca = new_pca().fit(X_train)
    ratios = pca.explained_variance_ratio_
    return pd.DataFrame({
        "component": np.arange(1, len(ratios) + 1),
        "eigenvalue": pca.explained_variance_,
        "explained_variance_ratio": ratios,
        "cumulative_variance_ratio": np.cumsum(ratios),
    })

def minimum_components_for(explained, threshold):
    """Return the smallest component count whose cumulative variance reaches threshold."""
    cumulative = explained["cumulative_variance_ratio"].to_numpy()
    indices = np.flatnonzero(cumulative >= threshold)
    return int(indices[0] + 1) if indices.size else int(len(cumulative))

def evaluate(name, pipeline, X_train, y_train, X_val, y_val, cv):
    """Cross-validate one representation on train, then score validation once."""
    started = time.perf_counter()
    # CV sees only the training split; validation is scored after refitting on train.
    result = cross_validate(pipeline, X_train, y_train, cv=cv,
                            scoring=SCORING, n_jobs=1)
    fit_time = time.perf_counter() - started
    fitted = pipeline.fit(X_train, y_train)
    metrics = regression_metrics(y_val, fitted.predict(X_val))
    return {
        "representation": name,
        "cv_RMSE_mean": -float(result["test_RMSE"].mean()),
        "cv_RMSE_std": float(result["test_RMSE"].std()),
        "cv_R2_mean": float(result["test_R2"].mean()),
        "cv_R2_std": float(result["test_R2"].std()),
        "val_MAE": metrics["MAE"],
        "val_MSE": metrics["MSE"],
        "val_RMSE": metrics["RMSE"],
        "val_R2": metrics["R2"],
        "fit_time_s": fit_time,
    }

def save_variance_plot(explained, path):
    """Save scree and cumulative explained-variance plots for every component."""
    components = explained["component"]
    ratios = explained["explained_variance_ratio"] * 100.0
    cumulative = explained["cumulative_variance_ratio"] * 100.0
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(components, ratios, color="#2a78d6")
    axes[0].set_xlabel("Principal component")
    axes[0].set_ylabel("Explained variance (%)")
    axes[0].set_title("Scree plot (B+D, train only)")
    axes[1].plot(components, cumulative, color="#2a78d6", marker="o",
                 markersize=3)
    for level in (80, 85, 90, 95, 99):
        axes[1].axhline(level, color="0.65", linestyle="--", linewidth=0.7)
        axes[1].text(len(components), level + 0.8, f"{level}%",
                     ha="right", va="bottom", fontsize=8, color="0.35")
    axes[1].set_xlabel("Principal component")
    axes[1].set_ylabel("Cumulative explained variance (%)")
    axes[1].set_title("Cumulative variance (B+D, train only)")
    axes[1].set_ylim(0, 103)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)

def save_projection_plot(pca, X_val, y_val, explained, path):
    """Save the validation PC1-PC2 scatter coloured by ADR."""
    projections = pca.transform(X_val)
    labels = [f"PC{i + 1} ({explained.iloc[i]['explained_variance_ratio']:.1%} var)"
              for i in range(2)]
    figure, axis = plt.subplots(figsize=(8, 6))
    scatter = axis.scatter(projections[:, 0], projections[:, 1],
                           c=np.asarray(y_val), cmap="viridis", s=10,
                           alpha=0.65, linewidths=0)
    figure.colorbar(scatter, ax=axis, label="ADR")
    axis.set_xlabel(labels[0])
    axis.set_ylabel(labels[1])
    axis.set_title("Validation bookings in PC1-PC2 space")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)

def top_loadings_table(pca, feature_names, explained, n_components=3, top_n=15):
    """Return the largest absolute loadings per component as a table."""
    rows = []
    for index in range(min(n_components, pca.n_components_)):
        values = pd.Series(pca.components_[index], index=feature_names)
        top = values.abs().sort_values(ascending=False).head(top_n).index
        for rank, feature in enumerate(top, start=1):
            rows.append({
                "component": f"PC{index + 1}",
                "rank": rank,
                "feature": feature,
                "loading": values[feature],
                "abs_loading": abs(values[feature]),
                "explained_variance_ratio":
                    explained.iloc[index]["explained_variance_ratio"],
            })
    return pd.DataFrame(rows)

def run_pca_experiment(data_dir=None, output_dir=None,
                       variance_targets=VARIANCE_TARGETS,
                       component_counts=COMPONENT_COUNTS,
                       cv_folds=CV_FOLDS):
    """Compare no-PCA, variance-target and fixed-component pipelines; save outputs."""
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    X_train, X_val, y_train, y_val = load_regression_splits(data_dir)
    explained = explained_variance_table(X_train)
    # Full PCA projection is fitted on the training split only.
    projection_pca = new_pca().fit(X_train)
    # Fixed shuffled folds keep comparisons paired across representations.
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)

    # Compare the no-PCA baseline with variance-target and fixed-count variants.
    rows = [evaluate("No PCA", build_baseline_pipeline(),
                     X_train, y_train, X_val, y_val, cv)]
    rows[0].update({"n_components": int(X_train.shape[1]),
                    "cumulative_explained_variance": 1.0})
    for target in variance_targets:
        n_components = minimum_components_for(explained, target)
        row = evaluate(f"PCA {int(round(target * 100))}% variance",
                       build_pca_pipeline(n_components),
                       X_train, y_train, X_val, y_val, cv)
        row.update({
            "n_components": n_components,
            "cumulative_explained_variance": float(
                explained.loc[n_components - 1, "cumulative_variance_ratio"]
            ),
        })
        rows.append(row)
    for n_components in component_counts:
        row = evaluate(f"PCA {n_components} components",
                       build_pca_pipeline(n_components),
                       X_train, y_train, X_val, y_val, cv)
        row.update({
            "n_components": int(n_components),
            "cumulative_explained_variance": float(
                explained.loc[n_components - 1, "cumulative_variance_ratio"]
            ),
        })
        rows.append(row)

    # Persist all tables and figures in the dedicated PCA output directory.
    table = pd.DataFrame(rows)
    explained_path = output_dir / "linear_regression_pca_explained_variance.csv"
    plot_path = output_dir / "linear_regression_pca_explained_variance.png"
    comparison_path = output_dir / "linear_regression_pca_model_comparison.csv"
    loadings_path = output_dir / "linear_regression_pca_top_loadings.csv"
    projection_path = output_dir / "linear_regression_pca_2d_adr.png"

    explained.to_csv(explained_path, index=False)
    table.to_csv(comparison_path, index=False)
    top_loadings_table(projection_pca, X_train.columns, explained).to_csv(
        loadings_path, index=False)
    save_variance_plot(explained, plot_path)
    save_projection_plot(projection_pca, X_val, y_val, explained, projection_path)

    print(table.round(4).to_string(index=False))
    print("chosen_components_95", minimum_components_for(explained, 0.95))
    for level in variance_targets:
        print(f"components_{int(round(level * 100))}",
              minimum_components_for(explained, level))
    for path in (explained_path, plot_path, comparison_path, loadings_path,
                 projection_path):
        print("saved:", path)
    return table


if __name__ == "__main__":
    run_pca_experiment()
