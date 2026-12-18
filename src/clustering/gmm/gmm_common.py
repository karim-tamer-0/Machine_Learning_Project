"""Shared helpers for dataset-independent GMM experiments."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score


def load_data(input_csv, reference_csv=""):
    if not input_csv:
        raise ValueError("Set INPUT_CSV.")
    df = pd.read_csv(input_csv)
    if df.empty:
        raise ValueError("Feature CSV is empty.")
    non_numeric = df.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        raise ValueError(f"Feature CSV must contain numeric columns only. Non-numeric: {non_numeric}")
    if df.columns.duplicated().any():
        raise ValueError("Feature CSV contains duplicate column names.")
    X = df.to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("Feature CSV contains missing or infinite values.")
    if np.any(df.nunique(dropna=False).to_numpy() <= 1):
        bad = df.columns[df.nunique(dropna=False) <= 1].tolist()
        raise ValueError(f"Remove constant columns before GMM: {bad}")
    reference = None
    if reference_csv:
        reference = pd.read_csv(reference_csv)
        if len(reference) != len(df):
            raise ValueError("Reference CSV row count differs from feature CSV. Row order/count must match exactly.")
    return X, list(df.columns), reference


class FeatureScaler:
    """Scale non-binary columns only. 0/1 columns remain unchanged."""
    def __init__(self, feature_names, scale_non_binary=True):
        self.feature_names = list(feature_names)
        self.scale_non_binary = scale_non_binary
        self.binary_idx = None
        self.other_idx = None
        self.scaler = StandardScaler()

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        binary = []
        for j in range(X.shape[1]):
            values = np.unique(X[:, j])
            binary.append(len(values) <= 2 and set(values.tolist()).issubset({0.0, 1.0}))
        self.binary_idx = np.flatnonzero(binary)
        self.other_idx = np.flatnonzero(~np.asarray(binary))
        if self.scale_non_binary and len(self.other_idx):
            self.scaler.fit(X[:, self.other_idx])
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        if self.scale_non_binary and len(self.other_idx):
            X[:, self.other_idx] = self.scaler.transform(X[:, self.other_idx])
        return X

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def split_indices(n, random_state=42, test_fraction=0.20, validation_fraction=0.15):
    rng = np.random.default_rng(random_state)
    indices = rng.permutation(n)
    n_test = max(1, int(n * test_fraction))
    n_val = max(1, int(n * validation_fraction))
    if n - n_test - n_val < 2:
        raise ValueError("Not enough rows for train/validation/test splits.")
    test = indices[:n_test]
    val = indices[n_test:n_test+n_val]
    train = indices[n_test+n_val:]
    return train, val, test


def sample_rows(X, max_rows=5000, random_state=42):
    if len(X) <= max_rows:
        return X
    rng = np.random.default_rng(random_state)
    return X[np.sort(rng.choice(len(X), max_rows, replace=False))]


def evaluate(X, labels, random_state=42, metric_sample_size=5000):
    Xs = sample_rows(np.asarray(X), metric_sample_size, random_state)
    # Use the same sampled rows for labels.
    if len(X) > metric_sample_size:
        rng = np.random.default_rng(random_state)
        idx = np.sort(rng.choice(len(X), metric_sample_size, replace=False))
        ys = np.asarray(labels)[idx]
    else:
        ys = np.asarray(labels)
    unique = np.unique(ys)
    if len(unique) < 2 or len(unique) >= len(ys):
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    return {
        "silhouette": float(silhouette_score(Xs, ys)),
        "davies_bouldin": float(davies_bouldin_score(Xs, ys)),
        "calinski_harabasz": float(calinski_harabasz_score(Xs, ys)),
    }


def save_outputs(output_dir, model, scaler, X_all, feature_names, reference, labels, metrics, summary):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "scaler": scaler, "feature_names": feature_names}, out / "gmm_model.joblib")
    pd.DataFrame([summary | metrics]).to_csv(out / "results_summary.csv", index=False)
    counts = pd.Series(labels).value_counts().sort_index().rename_axis("cluster").reset_index(name="rows")
    counts["percentage"] = counts["rows"] / len(labels) * 100
    counts.to_csv(out / "cluster_sizes.csv", index=False)

    # One compact PCA plot; PCA is only for visualization.
    X_plot = sample_rows(X_all, 8000, 42)
    if len(X_all) > len(X_plot):
        rng = np.random.default_rng(42)
        idx = np.sort(rng.choice(len(X_all), len(X_plot), replace=False))
        y_plot = np.asarray(labels)[idx]
    else:
        y_plot = np.asarray(labels)
    if X_plot.shape[1] >= 2 and len(X_plot) >= 3:
        coords = PCA(n_components=2, random_state=42).fit_transform(X_plot)
        fig, ax = plt.subplots(figsize=(8, 6))
        sc = ax.scatter(coords[:, 0], coords[:, 1], c=y_plot, cmap="tab20", s=9, alpha=0.65)
        ax.set(title="GMM clusters (PCA view)", xlabel="PC1", ylabel="PC2")
        fig.colorbar(sc, ax=ax, label="Cluster")
        fig.tight_layout()
        fig.savefig(out / "clusters_pca.png", dpi=180)
        plt.close(fig)

    if reference is not None:
        ref = reference.copy()
        ref["GMM_Cluster"] = labels
        ref.to_csv(out / "reference_with_clusters.csv", index=False)
        profile = {}
        for col in reference.columns:
            if pd.api.types.is_numeric_dtype(reference[col]):
                profile[col] = ref.groupby("GMM_Cluster")[col].median()
            else:
                profile[col] = ref.groupby("GMM_Cluster")[col].agg(
                    lambda s: s.mode(dropna=True).iloc[0] if not s.mode(dropna=True).empty else ""
                )
        pd.DataFrame(profile).T.to_csv(out / "reference_cluster_profile.csv")

    with open(out / "summary.txt", "w", encoding="utf-8") as f:
        f.write(f"Rows: {len(X_all):,}\n")
        f.write(f"Features: {X_all.shape[1]}\n")
        f.write(f"Clusters: {model.n_components}\n")
        f.write(f"Covariance: {model.covariance_type}\n")
        f.write(f"Test silhouette: {metrics.get('silhouette', float('nan')):.4f}\n")
        f.write(f"Test Davies-Bouldin: {metrics.get('davies_bouldin', float('nan')):.4f}\n")
        f.write(f"Test Calinski-Harabasz: {metrics.get('calinski_harabasz', float('nan')):.2f}\n")
        f.write("\nSee cluster_sizes.csv and clusters_pca.png for the clustering overview.\n")
