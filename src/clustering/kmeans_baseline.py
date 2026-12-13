"""
K-Means clustering baseline for the CSE382 Hotel Booking project.

Edit INPUT_CSV and OUTPUT_DIR before running.

Outputs:
- graphs/: candidate metrics, cluster sizes, PCA projection, profile heatmaps
- profiling/: readable cluster and feature profiling reports (.txt)
- reports/: experiment summary, candidate sweep, stability and run metadata
- kmeans_model.joblib: fitted full-data K-Means model

No CSV files are written. The input dataset is never modified or re-exported.
"""

# =============================================================================
# PHASE 1 — USER SETTINGS
# =============================================================================
INPUT_CSV = r"F:\gasserds.csv"
OUTPUT_DIR = r"F:\kmtrials"

RANDOM_STATE = 42
EVALUATION_SAMPLE_SIZE = 10_000
PCA_SAMPLE_SIZE = 5_000

K_VALUES = range(2, 11)       # Candidate cluster counts
N_INIT = 10
MAX_ITER = 300
TOL = 1e-4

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

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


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
            "Inspect the columns and remove them manually only if they are "
            "not genuine features."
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

    return df, X, feature_names, metadata


# =============================================================================
# PHASE 4 — METRICS AND REPORTING HELPERS
# =============================================================================
def calculate_internal_metrics(X, labels):
    """Calculate internal clustering metrics on the supplied observations."""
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


def calculate_distortion(model, X):
    """
    Mean squared distance from each observation to its nearest centroid.

    This is distortion (average squared distance), not total inertia.
    """
    squared_distances = model.transform(X) ** 2
    nearest_squared_distance = np.min(squared_distances, axis=1)
    return float(np.mean(nearest_squared_distance))


def save_text_table(dataframe, path, title, index=True):
    """Save a readable pandas table as a plain-text file."""
    content = dataframe.to_string(index=index, max_rows=None, max_cols=None)
    path.write_text(f"{title}\n{'=' * len(title)}\n\n{content}\n", encoding="utf-8")


# =============================================================================
# PHASE 5 — CLUSTER PROFILING
# =============================================================================
def save_cluster_diagnostics(
    X, labels, feature_names, profiling_dir, graphs_dir
):
    sizes = pd.Series(labels, name="cluster").value_counts().sort_index()
    size_df = pd.DataFrame({
        "count": sizes.astype(int),
        "proportion": sizes / len(labels),
        "percentage": sizes / len(labels) * 100,
    })
    size_df.index.name = "cluster"

    profile = pd.DataFrame(X, columns=feature_names)
    profile["cluster"] = labels

    means = profile.groupby("cluster").mean()
    medians = profile.groupby("cluster").median()

    global_mean = pd.Series(X.mean(axis=0), index=feature_names)
    global_std = pd.Series(
        X.std(axis=0, ddof=0), index=feature_names
    ).replace(0, np.nan)

    differences = means.subtract(global_mean, axis=1)
    standardized = differences.divide(global_std, axis=1)

    # Save full profiles in readable text files.
    save_text_table(
        size_df, profiling_dir / "cluster_sizes.txt",
        "Cluster sizes and proportions"
    )
    save_text_table(
        means, profiling_dir / "cluster_feature_means.txt",
        "Mean of every feature in every cluster"
    )
    save_text_table(
        medians, profiling_dir / "cluster_feature_medians.txt",
        "Median of every feature in every cluster"
    )
    save_text_table(
        differences, profiling_dir / "cluster_vs_global_differences.txt",
        "Cluster feature means minus global feature means"
    )
    save_text_table(
        standardized, profiling_dir / "standardized_cluster_differences.txt",
        "Cluster vs global differences in global standard-deviation units"
    )

    global_stats = pd.DataFrame({
        "global_mean": global_mean,
        "global_std": global_std,
    })
    save_text_table(
        global_stats, profiling_dir / "global_feature_statistics.txt",
        "Global feature statistics"
    )

    # Identify the strongest features distinguishing each cluster.
    top_rows = []
    for cluster in standardized.index:
        cluster_scores = standardized.loc[cluster].dropna()
        strongest_features = (
            cluster_scores.abs().sort_values(ascending=False).head(10).index
        )

        for rank, feature in enumerate(strongest_features, start=1):
            top_rows.append({
                "cluster": int(cluster),
                "rank": rank,
                "feature": feature,
                "standardized_difference": float(
                    cluster_scores[feature]
                ),
                "cluster_mean": float(means.loc[cluster, feature]),
                "global_mean": float(global_mean[feature]),
            })

    top_features = pd.DataFrame(top_rows)
    if not top_features.empty:
        save_text_table(
            top_features,
            profiling_dir / "strongest_distinguishing_features.txt",
            "Ten strongest distinguishing features per cluster",
            index=False,
        )
    else:
        (profiling_dir / "strongest_distinguishing_features.txt").write_text(
            "No distinguishing features could be calculated.\n",
            encoding="utf-8",
        )

    # Features whose means vary least across clusters relative to global std.
    between_cluster_spread = means.std(axis=0, ddof=0).divide(global_std)
    least_distinguishing = between_cluster_spread.sort_values().to_frame(
        "between_cluster_mean_spread_over_global_std"
    )
    save_text_table(
        least_distinguishing,
        profiling_dir / "least_distinguishing_features.txt",
        "Features with the least variation between cluster means"
    )

    # Heuristic grouping of likely one-hot columns based on column names.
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

        for cluster in means.index:
            highest_activations = (
                means.loc[cluster, columns]
                .sort_values(ascending=False)
                .head(5)
            )
            for feature, prevalence in highest_activations.items():
                categorical_rows.append({
                    "possible_one_hot_group": group_name,
                    "cluster": int(cluster),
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

    # Heatmap of standardized differences.
    plt.figure(figsize=(
        max(12, len(feature_names) * 0.32),
        max(4, len(means) * 1.0),
    ))
    sns.heatmap(standardized, cmap="vlag", center=0, robust=True)
    plt.title("Final cluster vs global feature differences")
    plt.xlabel("Feature")
    plt.ylabel("Cluster")
    plt.tight_layout()
    plt.savefig(
        graphs_dir / "final_profile_heatmap.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close()

    # Plot features with the largest absolute standardized difference.
    if not top_features.empty:
        top_plot = (
            top_features.groupby("feature")["standardized_difference"]
            .apply(lambda values: values.abs().max())
            .sort_values(ascending=False)
            .head(20)
        )

        plt.figure(figsize=(10, 7))
        top_plot.sort_values().plot(kind="barh")
        plt.title("Strongest separating features")
        plt.xlabel("Maximum absolute standardized difference")
        plt.tight_layout()
        plt.savefig(
            graphs_dir / "final_distinguishing_features.png",
            dpi=180,
            bbox_inches="tight",
        )
        plt.close()

    return size_df, means, medians, standardized


# =============================================================================
# PHASE 6 — CANDIDATE K SWEEP AND AUTOMATIC K SELECTION
# =============================================================================
def run_candidate_sweep(X_train, X_eval):
    sweep_rows = []
    distortions = []

    for k in K_VALUES:
        if k < 2:
            raise ValueError("Every candidate K must be at least 2.")
        if k >= len(X_train):
            raise ValueError(
                f"Candidate K={k} must be smaller than the training sample."
            )

        start_time = time.time()

        model = KMeans(
            n_clusters=k,
            n_init=N_INIT,
            max_iter=MAX_ITER,
            tol=TOL,
            random_state=RANDOM_STATE,
            algorithm="lloyd",
        )
        model.fit(X_train)

        # Distortion is measured on the training observations.
        training_distortion = calculate_distortion(model, X_train)
        distortions.append(training_distortion)

        # Internal validation metrics are measured on the fixed holdout.
        evaluation_labels = model.predict(X_eval)
        metrics = calculate_internal_metrics(X_eval, evaluation_labels)

        cluster_counts = pd.Series(evaluation_labels).value_counts()

        sweep_rows.append({
            "k": int(k),
            "training_distortion": training_distortion,
            "silhouette_eval": metrics["silhouette"],
            "davies_bouldin_eval": metrics["davies_bouldin"],
            "calinski_harabasz_eval": metrics["calinski_harabasz"],
            "smallest_eval_cluster": int(cluster_counts.min()),
            "largest_eval_cluster": int(cluster_counts.max()),
            "smallest_eval_cluster_pct": float(
                cluster_counts.min() / len(X_eval) * 100
            ),
            "fit_seconds": float(time.time() - start_time),
            "reached_max_iter": bool(model.n_iter_ >= MAX_ITER),
        })

        print(f"Completed candidate K={k}")

    sweep = pd.DataFrame(sweep_rows)

    # Rank each metric. Best rank is 1.
    sweep["silhouette_rank"] = sweep["silhouette_eval"].rank(
        ascending=False, method="min"
    )
    sweep["davies_bouldin_rank"] = sweep["davies_bouldin_eval"].rank(
        ascending=True, method="min"
    )
    sweep["calinski_harabasz_rank"] = sweep[
        "calinski_harabasz_eval"
    ].rank(ascending=False, method="min")

    rank_columns = [
        "silhouette_rank",
        "davies_bouldin_rank",
        "calinski_harabasz_rank",
    ]
    sweep["average_rank"] = sweep[rank_columns].mean(axis=1)

    if sweep["average_rank"].isna().all():
        raise ValueError(
            "All candidate average ranks are invalid. Check the evaluation "
            "metrics and candidate K values."
        )

    best_row = sweep.loc[sweep["average_rank"].idxmin()]
    selected_k = int(best_row["k"])
    sweep["selected"] = sweep["k"] == selected_k

    return sweep, distortions, selected_k


def save_candidate_graphs(sweep, graphs_dir):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].plot(
        sweep["k"], sweep["training_distortion"], marker="o"
    )
    axes[0, 0].set_title("K-Means distortion (training split)")
    axes[0, 0].set_xlabel("Number of clusters (K)")
    axes[0, 0].set_ylabel(
        "Mean squared distance to nearest centroid"
    )

    metric_plots = [
        (
            "silhouette_eval",
            "Silhouette (fixed evaluation sample; higher is better)",
            axes[0, 1],
        ),
        (
            "davies_bouldin_eval",
            "Davies-Bouldin (fixed evaluation sample; lower is better)",
            axes[1, 0],
        ),
        (
            "calinski_harabasz_eval",
            "Calinski-Harabasz (fixed evaluation sample; higher is better)",
            axes[1, 1],
        ),
    ]

    for column, title, axis in metric_plots:
        axis.plot(sweep["k"], sweep[column], marker="o")
        axis.set_title(title)
        axis.set_xlabel("Number of clusters (K)")

        selected = sweep[sweep["selected"]]
        if not selected.empty:
            axis.axvline(
                int(selected.iloc[0]["k"]),
                linestyle="--",
                alpha=0.7,
            )

    plt.tight_layout()
    plt.savefig(
        graphs_dir / "kmeans_candidate_metrics.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close()


# =============================================================================
# PHASE 7 — INITIALIZATION STABILITY
# =============================================================================
def run_stability_check(X_train, X_eval, selected_k, reports_dir):
    if not RUN_STABILITY_CHECK:
        return None

    stability_rows = []
    reference_labels = None

    for seed in STABILITY_SEEDS:
        model = KMeans(
            n_clusters=selected_k,
            n_init=N_INIT,
            max_iter=MAX_ITER,
            tol=TOL,
            random_state=seed,
            algorithm="lloyd",
        )
        model.fit(X_train)

        evaluation_labels = model.predict(X_eval)

        row = {
            "seed": int(seed),
            "training_distortion": calculate_distortion(model, X_train),
            "reached_max_iter": bool(model.n_iter_ >= MAX_ITER),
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
        f"Initialization stability for selected K={selected_k}",
        index=False,
    )
    return stability


# =============================================================================
# PHASE 8 — FINAL FULL-DATASET MODEL AND VISUALIZATIONS
# =============================================================================
def fit_final_model(X, selected_k, graphs_dir, reports_dir):
    start_time = time.time()

    final_model = KMeans(
        n_clusters=selected_k,
        n_init=N_INIT,
        max_iter=MAX_ITER,
        tol=TOL,
        random_state=RANDOM_STATE,
        algorithm="lloyd",
    )
    final_model.fit(X)

    runtime = time.time() - start_time
    labels = final_model.labels_
    final_distortion = calculate_distortion(final_model, X)

    # Cluster sizes.
    sizes = pd.Series(labels).value_counts().sort_index()
    size_df = pd.DataFrame({
        "cluster": sizes.index.astype(int),
        "count": sizes.values.astype(int),
        "proportion": sizes.values / len(labels),
        "percentage": sizes.values / len(labels) * 100,
    })

    plt.figure(figsize=(9, 5))
    sns.barplot(data=size_df, x="cluster", y="count")
    plt.title("Final K-Means cluster sizes")
    plt.xlabel("Cluster")
    plt.ylabel("Number of observations")
    plt.tight_layout()
    plt.savefig(
        graphs_dir / "final_cluster_sizes.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close()

    # PCA visualization on a reproducible subset.
    rng = np.random.default_rng(RANDOM_STATE)
    pca_n = min(PCA_SAMPLE_SIZE, len(X))
    pca_indices = np.sort(
        rng.choice(len(X), size=pca_n, replace=False)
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
    plt.colorbar(scatter, label="Cluster")
    plt.title(
        "K-Means clusters in 2D PCA projection\n"
        f"Explained variance: "
        f"{pca.explained_variance_ratio_.sum():.1%}. "
        "2D projection may distort high-dimensional structure."
    )
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    plt.savefig(
        graphs_dir / "final_pca_clusters.png",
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
        f"Rows used: {pca_n}\n"
        "\nThis PCA is a visualization only. It does not change the "
        "features used by K-Means.\n"
    )
    (reports_dir / "pca_explained_variance.txt").write_text(
        pca_report, encoding="utf-8"
    )

    final_summary = {
        "selected_k": int(selected_k),
        "full_dataset_distortion": final_distortion,
        "iterations": int(final_model.n_iter_),
        "reached_max_iter": bool(final_model.n_iter_ >= MAX_ITER),
        "fit_runtime_seconds": float(runtime),
        "rows_fitted": int(len(X)),
    }

    return final_model, labels, size_df, final_summary


# =============================================================================
# PHASE 9 — MAIN EXPERIMENT
# =============================================================================
def main():
    source, output, graphs_dir, profiling_dir, reports_dir = validate_paths()

    print("Loading and validating dataset...")
    df, X, feature_names, metadata = load_and_validate(source)

    n_rows = len(X)
    if n_rows < 20:
        raise ValueError("Dataset is too small for this evaluation procedure.")

    # Create one fixed holdout sample. All candidate models use the same rows.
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

    # Candidate K sweep and selection.
    print("\nRunning candidate K sweep...")
    sweep, distortions, selected_k = run_candidate_sweep(
        X_train, X_eval
    )
    save_candidate_graphs(sweep, graphs_dir)

    selected_row = sweep.loc[sweep["selected"]].iloc[0]

    print("\nSelected K-Means configuration:")
    print(f"K = {selected_k}")
    print(f"Evaluation Silhouette = {selected_row['silhouette_eval']:.5f}")
    print(
        "Evaluation Davies-Bouldin = "
        f"{selected_row['davies_bouldin_eval']:.5f}"
    )
    print(
        "Evaluation Calinski-Harabasz = "
        f"{selected_row['calinski_harabasz_eval']:.3f}"
    )

    # Save candidate sweep as readable text, not CSV.
    save_text_table(
        sweep,
        reports_dir / "candidate_k_sweep.txt",
        "Candidate K sweep results",
        index=False,
    )

    # Initialization stability uses the selected K.
    print("\nChecking initialization stability...")
    stability = run_stability_check(
        X_train, X_eval, selected_k, reports_dir
    )

    # Final model uses selected K and is fitted on the full dataset.
    print("\nFitting final model on the full dataset...")
    final_model, labels, size_df, final_summary = fit_final_model(
        X, selected_k, graphs_dir, reports_dir
    )

    # Save profiling reports and graphs.
    print("\nGenerating cluster profiles...")
    save_cluster_diagnostics(
        X,
        labels,
        feature_names,
        profiling_dir,
        graphs_dir,
    )

    # Save fitted model.
    joblib.dump(final_model, output / "kmeans_model.joblib")

    # Final run metadata.
    metadata.update({
        "input_file": str(source),
        "random_state": RANDOM_STATE,
        "training_split_size": int(len(training_indices)),
        "evaluation_sample_size": int(len(evaluation_indices)),
        "candidate_k_values": list(K_VALUES),
        "selected_k": int(selected_k),
        "selection_method": (
            "Lowest average rank across holdout Silhouette, "
            "Davies-Bouldin and Calinski-Harabasz metrics."
        ),
        "n_init": N_INIT,
        "max_iter": MAX_ITER,
        "tol": TOL,
        "distortion_definition": (
            "Mean squared distance from each observation to its nearest "
            "centroid. This is average distortion, not total inertia."
        ),
        "candidate_evaluation_protocol": (
            "Candidate models are fitted on the training split and evaluated "
            "on one fixed holdout sample."
        ),
        "final_model_protocol": (
            "The selected K is refitted on the full dataset. Its full-data "
            "distortion and profiles are descriptive in-sample diagnostics."
        ),
        "final_model": final_summary,
        "evaluation_indices_saved": False,
    })

    with open(
        reports_dir / "run_metadata.json", "w", encoding="utf-8"
    ) as metadata_file:
        json.dump(metadata, metadata_file, indent=2)

    # Human-readable summary report.
    small_clusters = size_df[size_df["proportion"] < 0.01]["cluster"].tolist()
    selected_metrics_text = (
        f"Silhouette: {selected_row['silhouette_eval']:.5f}\n"
        f"Davies-Bouldin: {selected_row['davies_bouldin_eval']:.5f}\n"
        f"Calinski-Harabasz: {selected_row['calinski_harabasz_eval']:.3f}\n"
    )

    report = f"""# K-Means baseline report

## Dataset
- Input: {source}
- Rows: {n_rows:,}
- Original features: {metadata['original_features']}
- Features used: {metadata['features_used']}
- Constant features excluded: {metadata['excluded_constant_columns']}
- Exact duplicate rows detected (not removed): {metadata['duplicate_rows_detected_not_removed']:,}
- Missing/non-finite values: none (execution stops if any are found).

## Experimental protocol
Candidate models were fitted on {len(training_indices):,} training rows and
evaluated on the same fixed holdout of {len(evaluation_indices):,} rows.
The selected K was chosen using the average rank of three holdout metrics.
The final model was then refitted on all {n_rows:,} observations.

## Selected configuration
- Selected K: {selected_k}
- Selection method: lowest average rank across Silhouette, Davies-Bouldin,
  and Calinski-Harabasz.
{selected_metrics_text}
## Final full-data model
- K: {selected_k}
- Full-data distortion (mean squared nearest-centroid distance): {final_summary['full_dataset_distortion']:.6f}
- Iterations: {final_summary['iterations']}
- Reached max_iter: {final_summary['reached_max_iter']}
- Fit runtime: {final_summary['fit_runtime_seconds']:.2f} seconds

The final model's distortion and profiles are in-sample descriptive results.
The candidate holdout metrics above are the evaluation results used for K
selection. Do not interpret final full-data fitting as independent validation.

## Cluster sizes
{size_df.to_string(index=False)}

Clusters below 1% of the dataset: {small_clusters if small_clusters else "None"}.
A small cluster is a diagnostic flag, not an automatic reason to reject it.

## Metric interpretation
- Distortion is the mean squared distance to the nearest centroid. It
  generally decreases as K increases, so inspect its curve for diminishing
  returns rather than interpreting its absolute value alone.
- Silhouette compares within-cluster cohesion with separation from the
  nearest alternative cluster; higher is generally better.
- Davies-Bouldin measures similarity between clusters; lower is generally
  better.
- Calinski-Harabasz compares between-cluster dispersion with within-cluster
  dispersion; higher is generally better.
- The three metrics are combined by average rank. This gives each metric
  equal weight and is a selection heuristic, not proof of a uniquely optimal K.

## Important limitations
The matrix may combine robust-scaled continuous features and binary one-hot
indicators. Euclidean distances reflect that representation and its implicit
feature weighting. PCA is only a two-dimensional visualization and may
distort high-dimensional structure. Standardized profile differences are
measured relative to each feature's global standard deviation. Possible
one-hot groups are inferred heuristically from column names.

## Interpretation checklist
1. Is there a useful elbow or diminishing-return region in distortion?
2. Do Silhouette, Davies-Bouldin and Calinski-Harabasz agree or conflict?
3. Are small clusters reproducible and interpretable?
4. Do seed stability results indicate materially different partitions?
5. Are a few one-hot features dominating the strongest distinguishing features?
6. Do the profiles describe meaningful booking segments rather than artifacts?

## Output organization
- graphs/: all generated graphs.
- profiling/: complete readable feature and cluster profiling tables.
- reports/: candidate sweep, stability, PCA information, metadata and summary.
- kmeans_model.joblib: fitted final model.

No CSV files are generated. The input CSV is not modified or re-exported.
"""

    (reports_dir / "README_report.md").write_text(
        report, encoding="utf-8"
    )

    print("\nFinished successfully.")
    print(f"All results saved under: {output}")
    print(f"Selected K: {selected_k}")
    print(f"Full-data distortion: {final_summary['full_dataset_distortion']:.6f}")


if __name__ == "__main__":
    main()
