"""
Gaussian Mixture Model (GMM) clustering baseline for the CSE382 Hotel Booking project.

Edit INPUT_CSV and OUTPUT_DIR before running.

Outputs:
- graphs/: candidate metrics, component sizes, posterior uncertainty, PCA and profiles
- profiling/: readable component and feature profiling reports (.txt)
- reports/: candidate sweep, stability, convergence, PCA and run reports
- gmm_model.joblib: fitted full-data Gaussian Mixture Model

No CSV files are written. The input dataset is never modified or re-exported.
"""

# =============================================================================
# PHASE 1 — USER SETTINGS
# =============================================================================
INPUT_CSV = r"F:\gasserds.csv"       # EDIT: full path to the preprocessed input CSV
OUTPUT_DIR = r"F:\gmmtrials"      # EDIT: folder where this run's results will be saved

RANDOM_STATE = 42
EVALUATION_SAMPLE_SIZE = 10_000
PCA_SAMPLE_SIZE = 5_000

COMPONENT_VALUES = range(2, 21)
COVARIANCE_TYPES = ["diag"]  # Add "full", "tied" or "spherical" for comparison

N_INIT = 3
MAX_ITER = 200
REG_COVAR = 1e-5
TOL = 1e-3

STABILITY_SEEDS = [42, 74, 123]
RUN_STABILITY_CHECK = True

EXCLUDE_CONSTANT_COLUMNS = True
INDEX_COLUMN_NAMES = {"unnamed: 0", "index", "level_0"}

# =============================================================================
# PHASE 2 — IMPORTS
# =============================================================================
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture


# =============================================================================
# PHASE 3 — PATHS, DATA VALIDATION AND OUTPUT FOLDERS
# =============================================================================
def validate_paths():
    if not INPUT_CSV.strip():
        raise ValueError("Set INPUT_CSV near the top of the script.")
    if not OUTPUT_DIR.strip():
        raise ValueError("Set OUTPUT_DIR near the top of the script.")

    source = Path(INPUT_CSV).expanduser()
    destination = Path(OUTPUT_DIR).expanduser()

    if not source.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {source}")

    # Avoid mixing results from different runs.
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(
            f"Output directory must be empty before running: {destination}\n"
            "Use a new output folder or move the previous results."
        )

    destination.mkdir(parents=True, exist_ok=True)
    graphs_dir = destination / "graphs"
    profiling_dir = destination / "profiling"
    reports_dir = destination / "reports"

    graphs_dir.mkdir(exist_ok=True)
    profiling_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)

    return source, destination, graphs_dir, profiling_dir, reports_dir


def load_and_validate(source):
    df = pd.read_csv(source)

    if df.empty:
        raise ValueError("The input CSV is empty.")

    duplicated_names = df.columns[df.columns.duplicated()].tolist()
    if duplicated_names:
        raise ValueError(f"Duplicate column names found: {duplicated_names}")

    possible_index = [
        column for column in df.columns
        if str(column).strip().lower() in INDEX_COLUMN_NAMES
        or str(column).strip().lower().startswith("unnamed:")
    ]
    if possible_index:
        raise ValueError(
            f"Possible exported index column(s) found: {possible_index}. "
            "Inspect and remove them manually only if they are not genuine features."
        )

    nonnumeric = df.select_dtypes(exclude=[np.number]).columns.tolist()
    if nonnumeric:
        raise TypeError(
            "Nonnumeric columns found; this script does not encode columns "
            f"automatically: {nonnumeric}"
        )

    missing_cells = int(df.isna().sum().sum())
    if missing_cells:
        raise ValueError(
            f"Missing values found ({missing_cells} cells). "
            "Resolve them explicitly during preprocessing."
        )

    values = df.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        invalid_count = int((~np.isfinite(values)).sum())
        raise ValueError(
            f"Found {invalid_count} infinite/non-finite values. "
            "Resolve them explicitly during preprocessing."
        )

    duplicate_rows = int(df.duplicated().sum())
    constant_columns = df.columns[
        df.nunique(dropna=False) <= 1
    ].tolist()

    if constant_columns and not EXCLUDE_CONSTANT_COLUMNS:
        raise ValueError(
            f"Constant columns found: {constant_columns}. "
            "Set EXCLUDE_CONSTANT_COLUMNS=True to exclude them explicitly."
        )

    feature_names = [
        column for column in df.columns if column not in constant_columns
    ]
    if len(feature_names) < 2:
        raise ValueError("Fewer than two non-constant numeric features remain.")

    X = df[feature_names].to_numpy(dtype=np.float64)

    metadata = {
        "rows": int(df.shape[0]),
        "original_features": int(df.shape[1]),
        "features_used": int(len(feature_names)),
        "feature_names": feature_names,
        "excluded_constant_columns": constant_columns,
        "duplicate_rows_detected_not_removed": duplicate_rows,
        "missing_cells": missing_cells,
        "nonnumeric_columns": nonnumeric,
        "non_finite_values": 0,
    }

    return X, feature_names, metadata


# =============================================================================
# PHASE 4 — METRICS AND REPORTING HELPERS
# =============================================================================
def calculate_internal_metrics(X, labels):
    unique_labels = np.unique(labels)

    if len(unique_labels) < 2 or len(unique_labels) >= len(labels):
        return {
            "silhouette": np.nan,
            "davies_bouldin": np.nan,
            "calinski_harabasz": np.nan,
        }

    return {
        "silhouette": float(silhouette_score(X, labels, metric="euclidean")),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
    }


def save_text_table(dataframe, path, title, index=True):
    """Save a readable pandas table as a plain-text file."""
    content = dataframe.to_string(index=index, max_rows=None, max_cols=None)
    path.write_text(f"{title}\n{'=' * len(title)}\n\n{content}\n", encoding="utf-8")


def fit_gmm_with_warnings(model, X):
    """Fit a GMM while capturing warnings generated during fitting."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X)
    warning_messages = [str(item.message) for item in caught]
    return model, warning_messages


# =============================================================================
# PHASE 5 — CANDIDATE COMPONENT/COVARIANCE SWEEP AND SELECTION
# =============================================================================
def run_candidate_sweep(X_train, X_eval):
    sweep_rows = []

    for covariance_type in COVARIANCE_TYPES:
        if covariance_type not in {"full", "tied", "diag", "spherical"}:
            raise ValueError(f"Invalid covariance type: {covariance_type}")

        for components in COMPONENT_VALUES:
            if components < 2:
                raise ValueError("Every candidate component count must be at least 2.")
            if components >= len(X_train):
                raise ValueError(
                    f"Candidate component count {components} must be smaller "
                    "than the training sample."
                )

            start_time = time.time()

            model = GaussianMixture(
                n_components=components,
                covariance_type=covariance_type,
                n_init=N_INIT,
                max_iter=MAX_ITER,
                reg_covar=REG_COVAR,
                tol=TOL,
                random_state=RANDOM_STATE,
                init_params="kmeans",
            )

            model, warning_messages = fit_gmm_with_warnings(model, X_train)

            evaluation_labels = model.predict(X_eval)
            metrics = calculate_internal_metrics(X_eval, evaluation_labels)
            component_counts = pd.Series(evaluation_labels).value_counts()

            sweep_rows.append({
                "components": int(components),
                "covariance_type": covariance_type,
                "aic_training": float(model.aic(X_train)),
                "bic_training": float(model.bic(X_train)),
                "silhouette_eval": metrics["silhouette"],
                "davies_bouldin_eval": metrics["davies_bouldin"],
                "calinski_harabasz_eval": metrics["calinski_harabasz"],
                "converged": bool(model.converged_),
                "iterations": int(model.n_iter_),
                "smallest_eval_component": int(component_counts.min()),
                "largest_eval_component": int(component_counts.max()),
                "smallest_eval_component_pct": float(
                    component_counts.min() / len(X_eval) * 100
                ),
                "fit_seconds": float(time.time() - start_time),
                "warnings": " | ".join(warning_messages),
            })

            print(
                f"Completed GMM: {components} components, "
                f"{covariance_type} covariance "
                f"(converged={model.converged_})"
            )

    sweep = pd.DataFrame(sweep_rows)

    # Select the lowest-BIC candidate among models that converged.
    converged_candidates = sweep[sweep["converged"]].copy()
    if converged_candidates.empty:
        raise RuntimeError(
            "None of the candidate GMMs converged. Do not select a final model "
            "from this sweep. Review convergence, initialization and regularization."
        )

    selected_index = converged_candidates["bic_training"].idxmin()
    selected_row = sweep.loc[selected_index]
    selected_components = int(selected_row["components"])
    selected_covariance = str(selected_row["covariance_type"])

    sweep["selected"] = (
        (sweep["components"] == selected_components)
        & (sweep["covariance_type"] == selected_covariance)
    )

    # A boundary warning is raised if BIC is still decreasing at the largest
    # tested component count for a covariance type.
    boundary_warnings = []
    for covariance_type in COVARIANCE_TYPES:
        part = sweep[
            sweep["covariance_type"] == covariance_type
        ].sort_values("components")

        if len(part) >= 2:
            last = part.iloc[-1]
            previous = part.iloc[-2]
            if last["bic_training"] < previous["bic_training"]:
                boundary_warnings.append(
                    f"{covariance_type}: BIC is still lower at the upper search "
                    f"boundary ({int(last['components'])} components). Extend "
                    "the component range before claiming an interior optimum."
                )

    return (
        sweep,
        selected_components,
        selected_covariance,
        boundary_warnings,
    )


# =============================================================================
# PHASE 6 — CANDIDATE METRIC GRAPHS
# =============================================================================
def save_candidate_graphs(sweep, graphs_dir):
    for covariance_type in COVARIANCE_TYPES:
        part = sweep[
            sweep["covariance_type"] == covariance_type
        ].sort_values("components")

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        plot_specs = [
            ("bic_training", "BIC on training split (lower is better)", axes[0, 0]),
            ("aic_training", "AIC on training split (lower is better)", axes[0, 1]),
            ("silhouette_eval", "Silhouette on fixed evaluation sample", axes[1, 0]),
            ("davies_bouldin_eval", "Davies-Bouldin on fixed evaluation sample", axes[1, 1]),
        ]

        for column, title, axis in plot_specs:
            axis.plot(part["components"], part[column], marker="o")
            axis.set_title(title)
            axis.set_xlabel("Number of components")

            selected = part[part["selected"]]
            if not selected.empty:
                axis.axvline(
                    int(selected.iloc[0]["components"]),
                    linestyle="--",
                    alpha=0.7,
                )

        fig.suptitle(f"GMM candidate diagnostics — {covariance_type} covariance")
        plt.tight_layout()
        plt.savefig(
            graphs_dir / f"gmm_candidate_metrics_{covariance_type}.png",
            dpi=180,
            bbox_inches="tight",
        )
        plt.close()

    # Convergence overview across all tested configurations.
    plt.figure(figsize=(10, 5))
    for covariance_type in COVARIANCE_TYPES:
        part = sweep[
            sweep["covariance_type"] == covariance_type
        ].sort_values("components")
        plt.plot(
            part["components"],
            part["iterations"],
            marker="o",
            label=covariance_type,
        )
    plt.title("GMM fitting iterations by component count")
    plt.xlabel("Number of components")
    plt.ylabel("Iterations")
    plt.legend(title="Covariance")
    plt.tight_layout()
    plt.savefig(
        graphs_dir / "gmm_candidate_iterations.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close()


# =============================================================================
# PHASE 7 — INITIALIZATION STABILITY
# =============================================================================
def run_stability_check(
    X_train, X_eval, selected_components, selected_covariance, reports_dir
):
    if not RUN_STABILITY_CHECK:
        return None

    stability_rows = []
    reference_labels = None

    for seed in STABILITY_SEEDS:
        model = GaussianMixture(
            n_components=3,
            covariance_type=selected_covariance,
            n_init=N_INIT,
            max_iter=MAX_ITER,
            reg_covar=REG_COVAR,
            tol=TOL,
            random_state=seed,
            init_params="kmeans",
        )
        model, warning_messages = fit_gmm_with_warnings(model, X_train)
        evaluation_labels = model.predict(X_eval)

        row = {
            "seed": int(seed),
            "converged": bool(model.converged_),
            "iterations": int(model.n_iter_),
            "lower_bound": float(model.lower_bound_),
            "warnings": " | ".join(warning_messages),
        }

        if reference_labels is None:
            reference_labels = evaluation_labels
            row["ari_vs_first_seed"] = np.nan
        else:
            row["ari_vs_first_seed"] = float(
                adjusted_rand_score(reference_labels, evaluation_labels)
            )

        stability_rows.append(row)

    stability = pd.DataFrame(stability_rows)
    save_text_table(
        stability,
        reports_dir / "stability_report.txt",
        (
            "Initialization stability for selected configuration: "
            f"{selected_components} components, {selected_covariance} covariance"
        ),
        index=False,
    )

    return stability


# =============================================================================
# PHASE 8 — COMPONENT AND POSTERIOR PROFILING
# =============================================================================
def save_component_diagnostics(
    X, labels, probabilities, confidence, entropy,
    feature_names, profiling_dir, graphs_dir
):
    n_rows = len(labels)
    component_count = probabilities.shape[1]

    # Component sizes and posterior certainty.
    counts = pd.Series(labels).value_counts().sort_index()
    size_df = pd.DataFrame({
        "component": np.arange(component_count),
        "count": [int(counts.get(component, 0)) for component in range(component_count)],
    })
    size_df["proportion"] = size_df["count"] / n_rows
    size_df["percentage"] = size_df["proportion"] * 100

    size_df["mean_max_posterior"] = [
        float(confidence[labels == component].mean())
        if np.any(labels == component) else np.nan
        for component in size_df["component"]
    ]
    size_df["median_max_posterior"] = [
        float(np.median(confidence[labels == component]))
        if np.any(labels == component) else np.nan
        for component in size_df["component"]
    ]
    size_df["mean_entropy"] = [
        float(entropy[labels == component].mean())
        if np.any(labels == component) else np.nan
        for component in size_df["component"]
    ]

    confidence_summary = pd.DataFrame({
        "confidence_band": [
            "High (>= 0.90)",
            "Moderate (0.60 to < 0.90)",
            "Low (< 0.60)",
        ],
        "count": [
            int((confidence >= 0.90).sum()),
            int(((confidence >= 0.60) & (confidence < 0.90)).sum()),
            int((confidence < 0.60).sum()),
        ],
    })
    confidence_summary["proportion"] = confidence_summary["count"] / n_rows
    confidence_summary["percentage"] = confidence_summary["proportion"] * 100

    save_text_table(
        size_df,
        profiling_dir / "component_sizes_and_confidence.txt",
        "Component sizes and assignment confidence",
        index=False,
    )
    save_text_table(
        confidence_summary,
        profiling_dir / "posterior_confidence_summary.txt",
        "Posterior assignment confidence bands",
        index=False,
    )

    # Hard-assignment feature profiles, matching the K-Means profiling outputs.
    profile = pd.DataFrame(X, columns=feature_names)
    profile["component"] = labels

    means = profile.groupby("component").mean()
    medians = profile.groupby("component").median()

    global_mean = pd.Series(X.mean(axis=0), index=feature_names)
    global_std = pd.Series(
        X.std(axis=0, ddof=0), index=feature_names
    ).replace(0, np.nan)

    differences = means.subtract(global_mean, axis=1)
    standardized = differences.divide(global_std, axis=1)

    save_text_table(
        means,
        profiling_dir / "component_feature_means.txt",
        "Mean of every feature in every GMM component",
    )
    save_text_table(
        medians,
        profiling_dir / "component_feature_medians.txt",
        "Median of every feature in every GMM component",
    )
    save_text_table(
        pd.DataFrame({"global_mean": global_mean, "global_std": global_std}),
        profiling_dir / "global_feature_statistics.txt",
        "Global feature statistics",
    )
    save_text_table(
        differences,
        profiling_dir / "component_vs_global_differences.txt",
        "Component feature means minus global feature means",
    )
    save_text_table(
        standardized,
        profiling_dir / "standardized_component_differences.txt",
        "Component vs global differences in global standard-deviation units",
    )

    # Strongest distinguishing features for each hard-assigned component.
    top_rows = []
    for component in standardized.index:
        component_scores = standardized.loc[component].dropna()
        strongest = (
            component_scores.abs().sort_values(ascending=False).head(10).index
        )

        for rank, feature in enumerate(strongest, start=1):
            top_rows.append({
                "component": int(component),
                "rank": rank,
                "feature": feature,
                "standardized_difference": float(component_scores[feature]),
                "component_mean": float(means.loc[component, feature]),
                "global_mean": float(global_mean[feature]),
            })

    top_features = pd.DataFrame(top_rows)
    if not top_features.empty:
        save_text_table(
            top_features,
            profiling_dir / "strongest_distinguishing_features.txt",
            "Ten strongest distinguishing features per component",
            index=False,
        )
    else:
        (profiling_dir / "strongest_distinguishing_features.txt").write_text(
            "No distinguishing features could be calculated.\n",
            encoding="utf-8",
        )

    between_component_spread = means.std(axis=0, ddof=0).divide(global_std)
    least_distinguishing = between_component_spread.sort_values().to_frame(
        "between_component_mean_spread_over_global_std"
    )
    save_text_table(
        least_distinguishing,
        profiling_dir / "least_distinguishing_features.txt",
        "Features with the least variation between component means",
    )

    # Heuristic grouping of possible one-hot columns from their names.
    binary_columns = []
    for position, column in enumerate(feature_names):
        unique_values = np.unique(X[:, position])
        if np.isin(unique_values, [0.0, 1.0]).all():
            binary_columns.append(column)

    one_hot_groups = {}
    for column in binary_columns:
        if "_" in column:
            group_name = column.rsplit("_", 1)[0]
            one_hot_groups.setdefault(group_name, []).append(column)

    categorical_rows = []
    for group_name, columns in one_hot_groups.items():
        if len(columns) < 2:
            continue

        for component in means.index:
            highest_activations = (
                means.loc[component, columns]
                .sort_values(ascending=False)
                .head(5)
            )
            for feature, prevalence in highest_activations.items():
                categorical_rows.append({
                    "possible_one_hot_group": group_name,
                    "component": int(component),
                    "feature": feature,
                    "mean_activation": float(prevalence),
                })

    categorical_table = pd.DataFrame(categorical_rows)
    if not categorical_table.empty:
        save_text_table(
            categorical_table,
            profiling_dir / "possible_one_hot_interpretation.txt",
            "Heuristic interpretation of possible one-hot feature groups",
            index=False,
        )
    else:
        (profiling_dir / "possible_one_hot_interpretation.txt").write_text(
            "No possible one-hot groups were identified by the naming heuristic.\n",
            encoding="utf-8",
        )

    # Component profile heatmap.
    plt.figure(figsize=(
        max(12, len(feature_names) * 0.32),
        max(4, len(means) * 1.0),
    ))
    sns.heatmap(standardized, cmap="vlag", center=0, robust=True)
    plt.title("GMM component vs global feature differences")
    plt.xlabel("Feature")
    plt.ylabel("Component")
    plt.tight_layout()
    plt.savefig(
        graphs_dir / "final_profile_heatmap.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close()

    # Strongest separating features plot.
    if not top_features.empty:
        top_plot = (
            top_features.groupby("feature")["standardized_difference"]
            .apply(lambda values: values.abs().max())
            .sort_values(ascending=False)
            .head(20)
        )

        plt.figure(figsize=(10, 7))
        top_plot.sort_values().plot(kind="barh")
        plt.title("Strongest GMM distinguishing features")
        plt.xlabel("Maximum absolute standardized difference")
        plt.tight_layout()
        plt.savefig(
            graphs_dir / "final_distinguishing_features.png",
            dpi=180,
            bbox_inches="tight",
        )
        plt.close()

    return size_df, confidence_summary


# =============================================================================
# PHASE 9 — FINAL FULL-DATASET MODEL AND VISUALIZATIONS
# =============================================================================
def fit_final_model(
    X, selected_components, selected_covariance, graphs_dir, reports_dir
):
    start_time = time.time()

    final_model = GaussianMixture(
        n_components=selected_components,
        covariance_type=selected_covariance,
        n_init=N_INIT,
        max_iter=MAX_ITER,
        reg_covar=REG_COVAR,
        tol=TOL,
        random_state=RANDOM_STATE,
        init_params="kmeans",
    )
    final_model, final_warnings = fit_gmm_with_warnings(final_model, X)
    runtime = time.time() - start_time

    labels = final_model.predict(X)
    probabilities = final_model.predict_proba(X)
    confidence = probabilities.max(axis=1)
    entropy = -(
        probabilities * np.log(np.clip(probabilities, 1e-15, 1.0))
    ).sum(axis=1)

    # Component-size plot.
    component_counts = pd.Series(labels).value_counts().sort_index()
    size_df = pd.DataFrame({
        "component": np.arange(selected_components),
        "count": [
            int(component_counts.get(component, 0))
            for component in range(selected_components)
        ],
    })

    plt.figure(figsize=(9, 5))
    sns.barplot(data=size_df, x="component", y="count")
    plt.title("Final GMM component sizes")
    plt.xlabel("Component")
    plt.ylabel("Number of observations")
    plt.tight_layout()
    plt.savefig(
        graphs_dir / "final_component_sizes.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close()

    # Posterior confidence and entropy distributions.
    plt.figure(figsize=(9, 5))
    plt.hist(confidence, bins=30)
    plt.title("Maximum posterior assignment probability")
    plt.xlabel("Maximum component probability")
    plt.ylabel("Observations")
    plt.tight_layout()
    plt.savefig(
        graphs_dir / "posterior_confidence_histogram.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close()

    plt.figure(figsize=(9, 5))
    plt.hist(entropy, bins=30)
    plt.title("Posterior assignment entropy (higher = more uncertainty)")
    plt.xlabel("Posterior entropy")
    plt.ylabel("Observations")
    plt.tight_layout()
    plt.savefig(
        graphs_dir / "posterior_entropy_histogram.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close()

    # PCA visualization only; PCA does not change the model's input features.
    rng = np.random.default_rng(RANDOM_STATE)
    pca_size = min(PCA_SAMPLE_SIZE, len(X))
    pca_indices = np.sort(
        rng.choice(len(X), size=pca_size, replace=False)
    )

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    projected = pca.fit_transform(X[pca_indices])

    plt.figure(figsize=(10, 7))
    scatter = plt.scatter(
        projected[:, 0],
        projected[:, 1],
        c=labels[pca_indices],
        s=8,
        alpha=0.55,
        cmap="tab20",
    )
    plt.colorbar(scatter, label="Most likely component")
    plt.title(
        "GMM assignments in 2D PCA projection\n"
        f"Explained variance: {pca.explained_variance_ratio_.sum():.1%}. "
        "2D projection may distort high-dimensional structure."
    )
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    plt.savefig(
        graphs_dir / "final_pca_components.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close()

    pca_report = (
        "PCA explained variance\n"
        "======================\n\n"
        f"PC1: {pca.explained_variance_ratio_[0]:.6f}\n"
        f"PC2: {pca.explained_variance_ratio_[1]:.6f}\n"
        f"Combined: {pca.explained_variance_ratio_.sum():.6f}\n"
        f"Rows used: {pca_size}\n"
        "\nThis PCA is a visualization only. It does not change the features "
        "used by the GMM.\n"
    )
    (reports_dir / "pca_explained_variance.txt").write_text(
        pca_report, encoding="utf-8"
    )

    # AIC and BIC are calculated on all rows for the final fitted model.
    final_summary = {
        "selected_components": int(selected_components),
        "selected_covariance_type": selected_covariance,
        "aic_full_dataset": float(final_model.aic(X)),
        "bic_full_dataset": float(final_model.bic(X)),
        "converged": bool(final_model.converged_),
        "iterations": int(final_model.n_iter_),
        "reached_max_iter": bool(final_model.n_iter_ >= MAX_ITER),
        "fit_runtime_seconds": float(runtime),
        "rows_fitted": int(len(X)),
        "mean_max_posterior": float(confidence.mean()),
        "median_max_posterior": float(np.median(confidence)),
        "percentage_max_posterior_at_least_0_90": float(
            (confidence >= 0.90).mean() * 100
        ),
        "percentage_max_posterior_below_0_60": float(
            (confidence < 0.60).mean() * 100
        ),
        "mean_posterior_entropy": float(entropy.mean()),
    }

    return (
        final_model,
        labels,
        probabilities,
        confidence,
        entropy,
        final_summary,
        final_warnings,
    )


# =============================================================================
# PHASE 10 — MAIN EXPERIMENT
# =============================================================================
def main():
    source, output, graphs_dir, profiling_dir, reports_dir = validate_paths()

    print("Loading and validating dataset...")
    X, feature_names, metadata = load_and_validate(source)

    n_rows = len(X)
    if n_rows < 20:
        raise ValueError("Dataset is too small for this evaluation procedure.")

    # One fixed holdout is shared by every candidate configuration.
    rng = np.random.default_rng(RANDOM_STATE)
    evaluation_size = min(EVALUATION_SAMPLE_SIZE, n_rows // 5)

    if evaluation_size < 2:
        raise ValueError("Evaluation sample must contain at least two rows.")

    evaluation_indices = np.sort(
        rng.choice(n_rows, size=evaluation_size, replace=False)
    )
    training_mask = np.ones(n_rows, dtype=bool)
    training_mask[evaluation_indices] = False

    training_indices = np.flatnonzero(training_mask)
    X_train = X[training_indices]
    X_eval = X[evaluation_indices]

    print(f"Dataset rows: {n_rows:,}")
    print(f"Features used: {len(feature_names)}")
    print(f"Training rows: {len(X_train):,}")
    print(f"Evaluation rows: {len(X_eval):,}")

    # Candidate sweep and BIC-based selection.
    print("\nRunning GMM candidate sweep...")
    (
        sweep,
        selected_components,
        selected_covariance,
        boundary_warnings,
    ) = run_candidate_sweep(X_train, X_eval)

    save_candidate_graphs(sweep, graphs_dir)

    selected_row = sweep[sweep["selected"]].iloc[0]

    print("\nSelected GMM configuration (lowest BIC among converged candidates):")
    print(f"Components: {selected_components}")
    print(f"Covariance: {selected_covariance}")
    print(f"Training BIC: {selected_row['bic_training']:.3f}")
    print(f"Training AIC: {selected_row['aic_training']:.3f}")
    print(f"Converged: {selected_row['converged']}")

    if boundary_warnings:
        print("\nWARNING: BIC boundary warning(s):")
        for warning_message in boundary_warnings:
            print(f"- {warning_message}")

    save_text_table(
        sweep,
        reports_dir / "candidate_gmm_sweep.txt",
        "Candidate GMM configurations",
        index=False,
    )

    # Stability check uses the selected configuration.
    print("\nChecking initialization stability...")
    run_stability_check(
        X_train,
        X_eval,
        selected_components,
        selected_covariance,
        reports_dir,
    )

    # Final model uses the selected configuration and fits all observations.
    print("\nFitting final GMM on the full dataset...")
    (
        final_model,
        labels,
        probabilities,
        confidence,
        entropy,
        final_summary,
        final_warnings,
    ) = fit_final_model(
        X,
        selected_components,
        selected_covariance,
        graphs_dir,
        reports_dir,
    )

    # Candidate holdout metrics are kept distinct from final in-sample results.
    final_metrics = calculate_internal_metrics(X_eval, final_model.predict(X_eval))
    final_metrics_text = (
        f"Silhouette: {final_metrics['silhouette']:.5f}\n"
        f"Davies-Bouldin: {final_metrics['davies_bouldin']:.5f}\n"
        f"Calinski-Harabasz: {final_metrics['calinski_harabasz']:.3f}\n"
    )

    # Full-data component and posterior profiling.
    print("\nGenerating component profiles...")
    size_df, confidence_summary = save_component_diagnostics(
        X,
        labels,
        probabilities,
        confidence,
        entropy,
        feature_names,
        profiling_dir,
        graphs_dir,
    )

    # Save the fitted model only; do not export per-row labels/probabilities as CSV.
    joblib.dump(final_model, output / "gmm_model.joblib")

    # Save metadata.
    metadata.update({
        "input_file": str(source),
        "random_state": RANDOM_STATE,
        "training_split_size": int(len(training_indices)),
        "evaluation_sample_size": int(len(evaluation_indices)),
        "candidate_components": list(COMPONENT_VALUES),
        "covariance_types_swept": list(COVARIANCE_TYPES),
        "selected_components": int(selected_components),
        "selected_covariance_type": selected_covariance,
        "selection_method": (
            "Lowest training BIC among converged candidate models. "
            "BIC values are compared on the same training observations "
            "and feature representation."
        ),
        "n_init": N_INIT,
        "max_iter": MAX_ITER,
        "reg_covar": REG_COVAR,
        "tol": TOL,
        "candidate_fit_protocol": (
            "All candidate models are fitted on the same training split. "
            "AIC/BIC are calculated on that training split; Silhouette, "
            "Davies-Bouldin and Calinski-Harabasz are calculated on the "
            "same fixed holdout using hard assignments."
        ),
        "final_fit_protocol": (
            "The selected configuration is refitted on the full dataset. "
            "Final AIC/BIC and posterior summaries describe the full-data fit. "
            "Candidate holdout metrics remain the selection diagnostics."
        ),
        "boundary_warnings": boundary_warnings,
        "final_convergence_warnings": final_warnings,
        "final_model": final_summary,
        "metrics_definitions": {
            "AIC": (
                "Likelihood-based information criterion penalizing model "
                "complexity; lower is preferred when comparing models fitted "
                "and evaluated on the same observations."
            ),
            "BIC": (
                "Likelihood-based information criterion with a stronger "
                "sample-size-dependent complexity penalty; lower is preferred "
                "when comparing models fitted and evaluated on the same observations."
            ),
            "silhouette": (
                "Within-cluster cohesion versus separation from the nearest "
                "alternative cluster; higher is generally better."
            ),
            "davies_bouldin": (
                "Average similarity to the most similar other cluster; "
                "lower is generally better."
            ),
            "calinski_harabasz": (
                "Between-cluster dispersion relative to within-cluster "
                "dispersion; higher is generally better."
            ),
            "posterior_confidence": (
                "Largest component membership probability for an observation; "
                "low values indicate ambiguous assignment."
            ),
            "posterior_entropy": (
                "Uncertainty across all component probabilities; higher values "
                "indicate more diffuse membership."
            ),
            "ARI": (
                "Agreement between assignments across seeds, adjusted for "
                "chance; 1 means identical partitions."
            ),
        },
    })

    with open(
        reports_dir / "run_metadata.json", "w", encoding="utf-8"
    ) as metadata_file:
        json.dump(metadata, metadata_file, indent=2)

    # Human-readable report.
    tiny_components = size_df[
        size_df["proportion"] < 0.01
    ]["component"].tolist()

    report = f"""# Gaussian Mixture Model baseline report

## Dataset
- Input: {source}
- Rows: {n_rows:,}
- Original features: {metadata['original_features']}
- Features used: {metadata['features_used']}
- Constant features excluded: {metadata['excluded_constant_columns']}
- Exact duplicate rows detected (not removed): {metadata['duplicate_rows_detected_not_removed']:,}
- Missing/non-finite values: none (execution stops if any are found).

## Experimental protocol
Candidate configurations were fitted on {len(training_indices):,} training rows
and evaluated on the same fixed holdout of {len(evaluation_indices):,} rows.
AIC/BIC were calculated on the candidate training split. The selected
configuration is the converged candidate with the lowest training BIC.

The selected configuration was then refitted on all {n_rows:,} observations.
Final AIC/BIC and posterior summaries describe that full-data fit.

## Selected configuration
- Components: {selected_components}
- Covariance type: {selected_covariance}
- Candidate training AIC: {selected_row['aic_training']:,.3f}
- Candidate training BIC: {selected_row['bic_training']:,.3f}
- Candidate converged: {selected_row['converged']}

## Final full-data model
- Components: {selected_components}
- Covariance type: {selected_covariance}
- Full-data AIC: {final_summary['aic_full_dataset']:,.3f}
- Full-data BIC: {final_summary['bic_full_dataset']:,.3f}
- Converged: {final_summary['converged']}
- Iterations: {final_summary['iterations']}
- Reached max_iter: {final_summary['reached_max_iter']}
- Fit runtime: {final_summary['fit_runtime_seconds']:.2f} seconds

## Holdout internal metrics for the selected configuration
{final_metrics_text}
These metrics are calculated on the fixed holdout using predictions from
the final full-data model. Because the final model was fitted on all rows,
including this holdout, these are in-sample diagnostics for the refitted
model, not independent validation. The candidate sweep's holdout metrics
are the out-of-training-sample comparisons used during selection.

## Component sizes and posterior certainty
{size_df.to_string(index=False)}

Components below 1% of the dataset: {tiny_components if tiny_components else "None"}.
Small components are not automatically invalid; investigate whether they are
stable and interpretable.

Maximum posterior confidence:
- Mean: {confidence.mean():.4f}
- Median: {np.median(confidence):.4f}
- At least 0.90: {(confidence >= 0.90).mean():.1%}
- Below 0.60: {(confidence < 0.60).mean():.1%}

Posterior probabilities are soft memberships. The component label is the
maximum-probability (hard) assignment. Low maximum probability or high
entropy indicates ambiguous assignment.

## BIC boundary warnings
{chr(10).join('- ' + item for item in boundary_warnings) if boundary_warnings else "No BIC boundary warning was detected in the tested range."}

A boundary warning means BIC was still decreasing at the largest tested
component count for that covariance type. Extend the search before claiming
that the selected configuration is an interior optimum.

## Final convergence warnings
{chr(10).join('- ' + item for item in final_warnings) if final_warnings else "No fitting warnings were captured for the final model."}

## Metric interpretation and limitations
- AIC/BIC balance likelihood and model complexity. Compare them only across
  models fitted and scored on the same observations and feature representation.
- Silhouette, Davies-Bouldin and Calinski-Harabasz evaluate hard assignments;
  they do not assess posterior probability calibration.
- Posterior confidence and entropy provide additional information about
  overlap and uncertain assignments.
- The feature matrix combines robust-scaled continuous variables and binary
  indicators. Gaussian mixture distributions may not describe binary
  indicators particularly naturally.
- Full covariance models require substantially more parameters than diagonal
  covariance models.
- PCA is a two-dimensional visualization only and may distort high-dimensional
  structure; it is not proof of separation.
- Standardized profile differences are measured relative to each feature's
  global standard deviation. Possible one-hot groups are inferred heuristically
  from column names.

## Interpretation checklist
1. Is BIC still decreasing at the upper component boundary?
2. Do AIC and BIC favor similar model complexity?
3. Are small components stable, converged and interpretable?
4. Are posterior assignments confident or heavily ambiguous?
5. Do seed stability results indicate materially different partitions?
6. Are a few one-hot features dominating the strongest distinguishing-feature list?
7. Does the model provide useful segmentation rather than simply fragmenting the data?

## Output organization
- graphs/: all generated graphs.
- profiling/: complete readable component and feature profiling tables.
- reports/: candidate sweep, stability, PCA information, metadata and summary.
- gmm_model.joblib: fitted final model.

No CSV files are generated. The input CSV is not modified or re-exported.
"""

    (reports_dir / "README_report.md").write_text(
        report, encoding="utf-8"
    )

    print("\nFinished successfully.")
    print(f"All results saved under: {output}")
    print(
        f"Selected configuration: {selected_components} components, "
        f"{selected_covariance} covariance"
    )
    print(f"Full-data BIC: {final_summary['bic_full_dataset']:,.3f}")


if __name__ == "__main__":
    main()
