"""Unified PCA experiments for the regression task on the Milestone 2 splits.

The input matrix is already the train-fitted scaled B+D matrix, so this module
does not add a second ``StandardScaler`` or a ``VarianceThreshold`` step. PCA is
always fitted inside a scikit-learn ``Pipeline``. During cross-validation each
fold therefore fits PCA on its own training portion only, and the final
validation fit uses the training split only. The test split is never loaded.

The core functions accept any scikit-learn regressor through ``estimator``; the
default is ``LinearRegression``. The model name is included in every output
filename so Linear Regression and Random Forest PCA runs can share this module
and the same output directory without overwriting each other.

Run from the repository root:

    python main.py pca --task regression
    python main.py pca --task regression --model random_forest
    python -m src.regression.pca_regression
"""
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline

from src.data.loader import load_config
from src.regression.baseline_M2 import (
    DATA_DIR,
    OUTPUT_DIR as MILESTONE_OUTPUT_DIR,
    PROJECT_ROOT,
    SCORING,
    load_regression_splits,
    regression_metrics,
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "regression" / "pca"
DEFAULT_VARIANCE_TARGETS = (0.80, 0.85, 0.90, 0.95, 0.99)
DEFAULT_COMPONENT_COUNTS = (2, 3)
DEFAULT_CV_FOLDS = 5
DEFAULT_MODEL_NAME = "linear_regression"


def load_seed():
    """Return the project seed from config.yaml, falling back to 42."""
    try:
        return int(load_config()["seed"])
    except Exception:
        return 42


def build_estimator(model_name, random_state=None):
    """Return an unfitted estimator for a CLI model name."""
    seed = load_seed() if random_state is None else int(random_state)
    if model_name in ("linear_regression", "linear"):
        return LinearRegression()
    if model_name == "ridge":
        return Ridge(alpha=0.001, random_state=seed)
    if model_name == "lasso":
        return Lasso(alpha=0.01, random_state=seed, max_iter=5000)
    if model_name == "elasticnet":
        return ElasticNet(alpha=0.01, l1_ratio=0.9, random_state=seed, max_iter=5000)
    if model_name == "random_forest":
        from src.regression.random_forest import build_model

        params = {}
        best_path = MILESTONE_OUTPUT_DIR / "random_forest_tuning_best.json"
        if best_path.exists():
            params = json.loads(best_path.read_text())["best_params"]
        return build_model(**params)
    if model_name == "xgboost":
        from src.regression.xgboost_regressor import build_model

        params = {}
        best_path = MILESTONE_OUTPUT_DIR / "xgboost_tuning_best.json"
        if best_path.exists():
            params = json.loads(best_path.read_text())["best_params"]
        return build_model(**params)
    raise SystemExit(
        f"Unknown regression PCA model '{model_name}'. Choose from: "
        "linear_regression, ridge, lasso, elasticnet, random_forest, xgboost."
    )


def build_projection_pipeline(random_state=None):
    """Return the unfitted train-only PCA projection/analysis pipeline."""
    seed = load_seed() if random_state is None else int(random_state)
    return Pipeline([
        ("pca", PCA(n_components=None, svd_solver="full", random_state=seed)),
    ])


def build_pca_pipeline(estimator, n_components, random_state=None):
    """Return an unfitted PCA -> estimator pipeline.

    ``n_components`` may be an integer or a cumulative-variance float. PCA is
    deliberately inside the pipeline so cross-validation refits it per fold.
    """
    seed = load_seed() if random_state is None else int(random_state)
    if estimator is None:
        estimator = LinearRegression()
    return Pipeline([
        ("pca", PCA(
            n_components=n_components,
            svd_solver="full",
            random_state=seed,
        )),
        ("model", clone(estimator)),
    ])


def build_no_pca_pipeline(estimator):
    """Return an unfitted comparison pipeline containing only the estimator."""
    if estimator is None:
        estimator = LinearRegression()
    return Pipeline([("model", clone(estimator))])


def explained_variance_table(pipeline):
    """Return per-component eigenvalues, variance ratios, and cumulative ratios."""
    pca = pipeline.named_steps["pca"]
    ratios = pca.explained_variance_ratio_
    return pd.DataFrame({
        "component": np.arange(1, len(ratios) + 1),
        "eigenvalue": pca.explained_variance_,
        "explained_variance_ratio": ratios,
        "cumulative_variance_ratio": np.cumsum(ratios),
    })


def component_loadings_table(pipeline, feature_names):
    """Return loadings with features as rows and components as columns."""
    pca = pipeline.named_steps["pca"]
    columns = [f"PC{index + 1}" for index in range(pca.n_components_)]
    return pd.DataFrame(pca.components_.T, index=feature_names, columns=columns)


def top_loadings_table(loadings, explained, n_components=3, top_n=15):
    """Return the largest absolute loadings for the leading components."""
    rows = []
    for index in range(min(n_components, loadings.shape[1])):
        column = loadings.iloc[:, index]
        for rank, feature in enumerate(
            column.abs().sort_values(ascending=False).head(top_n).index, start=1
        ):
            rows.append({
                "component": loadings.columns[index],
                "rank": rank,
                "feature": feature,
                "loading": column[feature],
                "abs_loading": abs(column[feature]),
                "explained_variance_ratio": explained.iloc[index][
                    "explained_variance_ratio"
                ],
            })
    return pd.DataFrame(rows)


def minimum_components_for(explained, threshold):
    """Return smallest component count reaching a cumulative variance threshold."""
    cumulative = explained["cumulative_variance_ratio"].to_numpy()
    indices = np.flatnonzero(cumulative >= threshold)
    if indices.size == 0:
        return int(len(cumulative))
    return int(indices[0] + 1)


def projection_frame(y_val, projections):
    """Return validation projections with ADR and ADR quartiles."""
    y_val = pd.Series(y_val).reset_index(drop=True)
    quartile_numbers = pd.qcut(
        y_val, q=4, labels=False, duplicates="drop"
    ).astype(int)
    frame = pd.DataFrame({
        "ActualADR": y_val,
        "ADRQuartile": [f"Q{number + 1}" for number in quartile_numbers],
    })
    for index in range(min(3, projections.shape[1])):
        frame[f"PC{index + 1}"] = projections[:, index]
    return frame


def adr_quartile_summary(projections):
    """Summarize the projected validation bookings by ADR quartile."""
    aggregations = {
        "n": ("ActualADR", "size"),
        "adr_min": ("ActualADR", "min"),
        "adr_mean": ("ActualADR", "mean"),
        "adr_max": ("ActualADR", "max"),
    }
    for column in ("PC1", "PC2", "PC3"):
        if column in projections.columns:
            aggregations[f"{column.lower()}_mean"] = (column, "mean")
    return (
        projections.groupby("ADRQuartile", sort=True)
        .agg(**aggregations)
        .reset_index()
    )


def _sign_adjusted_cv(result):
    metrics = {}
    for metric in SCORING:
        values = result[f"test_{metric}"]
        if metric != "R2":
            values = -values
        metrics[f"cv_{metric}_mean"] = float(values.mean())
        metrics[f"cv_{metric}_std"] = float(values.std())
    return metrics


def evaluate_representation(model_name, representation, pipeline, X_train, y_train,
                            X_val, y_val, cv):
    """Return CV and validation metrics for one representation."""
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

    fitted = clone(pipeline).fit(X_train, y_train)
    val_metrics = regression_metrics(y_val, fitted.predict(X_val))
    pca = fitted.named_steps.get("pca")
    if pca is None:
        n_components = int(X_train.shape[1])
        cumulative = 1.0
    else:
        n_components = int(pca.n_components_)
        cumulative = float(pca.explained_variance_ratio_.sum())

    row = {
        "model": model_name,
        "representation": representation,
        "n_components": n_components,
        "cumulative_explained_variance": cumulative,
        "fit_time_s": fit_time,
    }
    row.update(_sign_adjusted_cv(result))
    row.update({f"val_{metric}": value for metric, value in val_metrics.items()})
    return row


def save_explained_variance_plot(explained, path, model_name):
    """Save the scree plot and cumulative explained-variance plot."""
    components = explained["component"]
    ratios = explained["explained_variance_ratio"] * 100.0
    cumulative = explained["cumulative_variance_ratio"] * 100.0

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(components, ratios, color="#2a78d6")
    axes[0].set_xlabel("Principal component")
    axes[0].set_ylabel("Explained variance (%)")
    axes[0].set_title(f"Scree plot ({model_name}, train only)")

    axes[1].plot(components, cumulative, color="#2a78d6", marker="o", markersize=3)
    for level in (80, 85, 90, 95, 99):
        axes[1].axhline(level, color="0.65", linestyle="--", linewidth=0.7)
        axes[1].text(
            len(components), level + 0.8, f"{level}%",
            ha="right", va="bottom", fontsize=8, color="0.35",
        )
    axes[1].set_xlabel("Principal component")
    axes[1].set_ylabel("Cumulative explained variance (%)")
    axes[1].set_title(f"Cumulative variance ({model_name}, train only)")
    axes[1].set_ylim(0, 103)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_loading_plot(loadings, path, model_name, top_n=12):
    """Save the leading loadings for PC1 and PC2."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for index, axis in enumerate(axes):
        column = loadings.iloc[:, index]
        selected = column.abs().sort_values(ascending=False).head(top_n).index
        values = column.loc[selected].sort_values()
        colors = ["#d64545" if value < 0 else "#2a78d6" for value in values]
        axis.barh(values.index, values.values, color=colors)
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set_xlabel("Loading")
        axis.set_title(f"{loadings.columns[index]} loadings ({model_name})")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_projection_plots(projections, explained, output_dir, model_name):
    """Save 2D and 3D ADR-colored projections plus the ADR-quartile plot."""
    labels = [
        f"PC{index + 1} ({explained.iloc[index]['explained_variance_ratio']:.1%} var)"
        for index in range(3)
    ]
    actual = projections["ActualADR"]
    quartile = projections["ADRQuartile"]

    figure, axis = plt.subplots(figsize=(8, 6))
    scatter = axis.scatter(
        projections["PC1"], projections["PC2"],
        c=actual, cmap="viridis", s=10, alpha=0.65, linewidths=0,
    )
    figure.colorbar(scatter, ax=axis, label="ADR")
    axis.set_xlabel(labels[0])
    axis.set_ylabel(labels[1])
    axis.set_title(f"Validation bookings in PC1-PC2 space ({model_name})")
    figure.tight_layout()
    figure.savefig(output_dir / f"{model_name}_pca_2d_adr.png", dpi=150)
    plt.close(figure)

    figure = plt.figure(figsize=(9, 7))
    axis = figure.add_subplot(111, projection="3d")
    scatter = axis.scatter(
        projections["PC1"], projections["PC2"], projections["PC3"],
        c=actual, cmap="viridis", s=6, alpha=0.55, depthshade=False,
    )
    figure.colorbar(scatter, ax=axis, shrink=0.7, pad=0.1, label="ADR")
    axis.set_xlabel(labels[0])
    axis.set_ylabel(labels[1])
    axis.set_zlabel(labels[2])
    axis.set_title(f"Validation bookings in PC1-PC2-PC3 space ({model_name})")
    figure.tight_layout()
    figure.savefig(output_dir / f"{model_name}_pca_3d_adr.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 6))
    colors = {"Q1": "#4575b4", "Q2": "#91bfdb", "Q3": "#fc8d59", "Q4": "#d73027"}
    for group in sorted(quartile.unique()):
        mask = quartile == group
        values = actual[mask]
        axis.scatter(
            projections.loc[mask, "PC1"],
            projections.loc[mask, "PC2"],
            color=colors.get(group, "0.5"),
            s=10,
            alpha=0.65,
            linewidths=0,
            label=f"{group}: ADR {values.min():.0f}-{values.max():.0f}",
        )
    axis.set_xlabel(labels[0])
    axis.set_ylabel(labels[1])
    axis.set_title(f"Validation bookings by ADR quartile ({model_name})")
    axis.legend(fontsize=8, frameon=False)
    figure.tight_layout()
    figure.savefig(output_dir / f"{model_name}_pca_2d_adr_quartiles.png", dpi=150)
    plt.close(figure)


def run_pca_experiment(
    estimator=None,
    model_name=DEFAULT_MODEL_NAME,
    data_dir=None,
    output_dir=None,
    variance_targets=DEFAULT_VARIANCE_TARGETS,
    component_counts=DEFAULT_COMPONENT_COUNTS,
    cv_folds=DEFAULT_CV_FOLDS,
    random_state=None,
):
    """Run PCA analysis and PCA-vs-no-PCA regression experiments.

    PCA is fitted inside every cross-validation fold and inside the final
    training-only validation pipeline. The separate projection pipeline is
    fitted after the CV loop, only for loadings/explained-variance reporting.
    """
    seed = load_seed() if random_state is None else int(random_state)
    if estimator is None:
        estimator = build_estimator(model_name, seed)
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_val, y_train, y_val = load_regression_splits(data_dir)
    feature_names = X_train.columns
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    rows = [
        evaluate_representation(
            model_name,
            "No PCA",
            build_no_pca_pipeline(estimator),
            X_train,
            y_train,
            X_val,
            y_val,
            cv,
        )
    ]
    for target in variance_targets:
        rows.append(evaluate_representation(
            model_name,
            f"PCA {int(round(target * 100))}% variance",
            build_pca_pipeline(estimator, target, seed),
            X_train,
            y_train,
            X_val,
            y_val,
            cv,
        ))
    for n_components in component_counts:
        rows.append(evaluate_representation(
            model_name,
            f"PCA {n_components} components",
            build_pca_pipeline(estimator, n_components, seed),
            X_train,
            y_train,
            X_val,
            y_val,
            cv,
        ))
    comparison = pd.DataFrame(rows)

    projection_pipeline = build_projection_pipeline(seed).fit(X_train)
    explained = explained_variance_table(projection_pipeline)
    loadings = component_loadings_table(projection_pipeline, feature_names)
    top_loadings = top_loadings_table(loadings, explained)
    projections = projection_frame(
        y_val, projection_pipeline.transform(X_val)
    )

    explained_path = output_dir / f"{model_name}_pca_explained_variance.csv"
    loadings_path = output_dir / f"{model_name}_pca_component_loadings.csv"
    top_loadings_path = output_dir / f"{model_name}_pca_top_loadings.csv"
    projections_path = output_dir / f"{model_name}_pca_validation_projections.csv"
    quartile_path = output_dir / f"{model_name}_pca_adr_quartile_summary.csv"
    comparison_path = output_dir / f"{model_name}_pca_model_comparison.csv"
    explained_plot_path = output_dir / f"{model_name}_pca_explained_variance.png"
    loading_plot_path = output_dir / f"{model_name}_pca_loadings_pc1_pc2.png"

    explained.to_csv(explained_path, index=False)
    loadings.rename_axis("feature").to_csv(loadings_path)
    top_loadings.to_csv(top_loadings_path, index=False)
    projections.to_csv(projections_path, index=False)
    adr_quartile_summary(projections).to_csv(quartile_path, index=False)
    comparison.to_csv(comparison_path, index=False)

    save_explained_variance_plot(explained, explained_plot_path, model_name)
    save_loading_plot(loadings, loading_plot_path, model_name)
    save_projection_plots(projections, explained, output_dir, model_name)

    print(comparison.round(4).to_string(index=False))
    print("chosen_components_95", minimum_components_for(explained, 0.95))
    for level in variance_targets:
        print(
            f"components_{int(round(level * 100))}",
            minimum_components_for(explained, level),
        )
    for path in (
        explained_path,
        loadings_path,
        top_loadings_path,
        projections_path,
        quartile_path,
        comparison_path,
        explained_plot_path,
        loading_plot_path,
        output_dir / f"{model_name}_pca_2d_adr.png",
        output_dir / f"{model_name}_pca_3d_adr.png",
        output_dir / f"{model_name}_pca_2d_adr_quartiles.png",
    ):
        print("saved:", path)
    return comparison


if __name__ == "__main__":
    run_pca_experiment()
