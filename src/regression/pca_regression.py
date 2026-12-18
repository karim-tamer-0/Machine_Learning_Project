"""PCA baseline for Linear Regression; PCA is fitted on training data only."""
import time
from pathlib import Path

import matplotlib

# Use a non-interactive backend so the script can save figures headlessly.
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

# Fixed output location for PCA tables and figures used by the Streamlit page.
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "regression" / "pca"
# Seed keeps the shuffled CV folds and PCA solver reproducible across runs.
RANDOM_STATE = 42
# Number of CV folds used to compare every representation on the same split.
CV_FOLDS = 5
# Variance levels to translate into the smallest sufficient component count.
VARIANCE_TARGETS = (0.80, 0.85, 0.90, 0.95, 0.99)
# Fixed component counts included as reference PCA variants.
COMPONENT_COUNTS = (2, 3)


def new_pca(n_components=None):
    """Return an unfitted PCA transformer using the project seed."""
    # svd_solver="full" gives exact explained variance for this small feature set.
    return PCA(n_components=n_components, svd_solver="full",
               random_state=RANDOM_STATE)


def build_pca_pipeline(n_components):
    """Return a PCA-then-OLS pipeline with the requested component count."""
    # PCA is fitted inside the pipeline, so CV fits it on each training fold only.
    return Pipeline([
        ("pca", new_pca(n_components)),
        ("model", LinearRegression()),
    ])


def build_baseline_pipeline():
    """Return the no-PCA Linear Regression baseline pipeline."""
    # The baseline has no projection step; it is the reference for PCA variants.
    return Pipeline([("model", LinearRegression())])


def explained_variance_table(X_train):
    """Return eigenvalues and explained-variance ratios per component on train."""
    # Fit a full PCA on the training split to measure every component's variance.
    pca = new_pca().fit(X_train)
    # explained_variance_ratio_ is already ordered from largest to smallest.
    ratios = pca.explained_variance_ratio_
    # Build a tidy table with component number, eigenvalue and cumulative variance.
    return pd.DataFrame({
        "component": np.arange(1, len(ratios) + 1),
        "eigenvalue": pca.explained_variance_,
        "explained_variance_ratio": ratios,
        "cumulative_variance_ratio": np.cumsum(ratios),
    })


def minimum_components_for(explained, threshold):
    """Return the smallest component count whose cumulative variance reaches threshold."""
    # Extract the cumulative variance ratios as a NumPy array in component order.
    cumulative = explained["cumulative_variance_ratio"].to_numpy()
    # Find the first position where cumulative variance reaches or exceeds the target.
    indices = np.flatnonzero(cumulative >= threshold)
    # Convert the zero-based position to a one-based component count; if the
    # threshold is never reached, keep all available components.
    return int(indices[0] + 1) if indices.size else int(len(cumulative))


def evaluate(name, pipeline, X_train, y_train, X_val, y_val, cv):
    """Cross-validate one representation on train, then score validation once."""
    # Record wall-clock time for the CV + refit + validation evaluation.
    started = time.perf_counter()
    # CV sees only the training split; validation is scored after refitting on train.
    result = cross_validate(pipeline, X_train, y_train, cv=cv,
                            scoring=SCORING, n_jobs=1)
    # Measure fit time and refit the same pipeline on the full training split.
    fit_time = time.perf_counter() - started
    fitted = pipeline.fit(X_train, y_train)
    # Score the fitted model once on validation; the test split is never loaded.
    metrics = regression_metrics(y_val, fitted.predict(X_val))
    # Return one flat row so all representations can be compared in a table.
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
    # Pull component numbers and convert ratios to percentages for plotting.
    components = explained["component"]
    ratios = explained["explained_variance_ratio"] * 100.0
    cumulative = explained["cumulative_variance_ratio"] * 100.0
    # Two side-by-side panels: per-component scree bars and cumulative curve.
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    # Left panel: variance explained by each individual principal component.
    axes[0].bar(components, ratios, color="#2a78d6")
    axes[0].set_xlabel("Principal component")
    axes[0].set_ylabel("Explained variance (%)")
    axes[0].set_title("Scree plot (B+D, train only)")
    # Right panel: cumulative variance with a marker at every component.
    axes[1].plot(components, cumulative, color="#2a78d6", marker="o",
                 markersize=3)
    # Draw reference lines at the variance targets used by the experiment.
    for level in (80, 85, 90, 95, 99):
        axes[1].axhline(level, color="0.65", linestyle="--", linewidth=0.7)
        axes[1].text(len(components), level + 0.8, f"{level}%",
                     ha="right", va="bottom", fontsize=8, color="0.35")
    axes[1].set_xlabel("Principal component")
    axes[1].set_ylabel("Cumulative explained variance (%)")
    axes[1].set_title("Cumulative variance (B+D, train only)")
    # Leave a small headroom above 100% so the 99% label stays visible.
    axes[1].set_ylim(0, 103)
    figure.tight_layout()
    # Save the figure to PNG and release the matplotlib figure memory.
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_projection_plot(pca, X_val, y_val, explained, path):
    """Save the validation PC1-PC2 scatter coloured by ADR."""
    # Project validation rows into the two-dimensional PCA coordinate space.
    projections = pca.transform(X_val)
    # Label each axis with the variance percentage of that component.
    labels = [f"PC{i + 1} ({explained.iloc[i]['explained_variance_ratio']:.1%} var)"
              for i in range(2)]
    # Create one scatter panel with a compact point size for thousands of rows.
    figure, axis = plt.subplots(figsize=(8, 6))
    scatter = axis.scatter(projections[:, 0], projections[:, 1],
                           c=np.asarray(y_val), cmap="viridis", s=10,
                           alpha=0.65, linewidths=0)
    # Colour bar maps point colour back to the actual ADR value.
    figure.colorbar(scatter, ax=axis, label="ADR")
    axis.set_xlabel(labels[0])
    axis.set_ylabel(labels[1])
    axis.set_title("Validation bookings in PC1-PC2 space")
    figure.tight_layout()
    # Save the projection figure and close it to free resources.
    figure.savefig(path, dpi=150)
    plt.close(figure)


def top_loadings_table(pca, feature_names, explained, n_components=3, top_n=15):
    """Return the largest absolute loadings per component as a table."""
    # Collect one row per (component, top-loaded feature) pair.
    rows = []
    # Cap at the number of components actually fitted in the PCA object.
    for index in range(min(n_components, pca.n_components_)):
        # Pair each loading weight with its source feature name.
        values = pd.Series(pca.components_[index], index=feature_names)
        # Rank features by absolute loading magnitude, regardless of sign.
        top = values.abs().sort_values(ascending=False).head(top_n).index
        # Emit ranked rows with both signed and absolute loading values.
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
    # Resolve defaults to the shared splits directory and dedicated PCA output folder.
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    # Load train and validation only; this experiment never reads the test split.
    X_train, X_val, y_train, y_val = load_regression_splits(data_dir)
    # Compute the variance spectrum on train to choose component counts.
    explained = explained_variance_table(X_train)
    # Full PCA projection is fitted on the training split only.
    projection_pca = new_pca().fit(X_train)
    # Fixed shuffled folds keep comparisons paired across representations.
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)

    # Compare the no-PCA baseline with variance-target and fixed-count variants.
    rows = [evaluate("No PCA", build_baseline_pipeline(),
                     X_train, y_train, X_val, y_val, cv)]
    # The baseline keeps every training feature and therefore explains 100% variance.
    rows[0].update({"n_components": int(X_train.shape[1]),
                    "cumulative_explained_variance": 1.0})
    # Evaluate one PCA pipeline for each requested cumulative variance target.
    for target in variance_targets:
        # Translate the target into the smallest sufficient component count.
        n_components = minimum_components_for(explained, target)
        # Build and evaluate a fresh pipeline for this component count.
        row = evaluate(f"PCA {int(round(target * 100))}% variance",
                       build_pca_pipeline(n_components),
                       X_train, y_train, X_val, y_val, cv)
        # Store the chosen component count and the exact variance it explains.
        row.update({
            "n_components": n_components,
            "cumulative_explained_variance": float(
                explained.loc[n_components - 1, "cumulative_variance_ratio"]
            ),
        })
        rows.append(row)
    # Evaluate the fixed component counts as additional reference points.
    for n_components in component_counts:
        # Explicit integer counts make it easy to compare low-dimensional models.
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

    # Write the variance table and the model-comparison metrics table.
    explained.to_csv(explained_path, index=False)
    table.to_csv(comparison_path, index=False)
    # Save the top loadings for the first three components using train features.
    top_loadings_table(projection_pca, X_train.columns, explained).to_csv(
        loadings_path, index=False)
    # Generate the scree/cumulative plot and the validation PC1-PC2 scatter.
    save_variance_plot(explained, plot_path)
    save_projection_plot(projection_pca, X_val, y_val, explained, projection_path)

    # Print a compact results summary and the selected component counts.
    print(table.round(4).to_string(index=False))
    print("chosen_components_95", minimum_components_for(explained, 0.95))
    for level in variance_targets:
        print(f"components_{int(round(level * 100))}",
              minimum_components_for(explained, level))
    # Report every saved artifact path for reproducibility logs.
    for path in (explained_path, plot_path, comparison_path, loadings_path,
                 projection_path):
        print("saved:", path)
    return table


if __name__ == "__main__":
    # Running the module directly executes the full PCA comparison.
    run_pca_experiment()
