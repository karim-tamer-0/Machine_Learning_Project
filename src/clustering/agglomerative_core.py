"""Core deterministic utilities for the agglomerative clustering pipeline.

All selection thresholds and tie-breaks in this module are fixed by
``reports/agglomerative_spec.md`` and must not be tuned after seeing results.
"""

from __future__ import annotations

import time
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree

# ---------------------------------------------------------------------------
# Locked configuration constants
# ---------------------------------------------------------------------------

WEIGHTINGS = ["norm_based", "variance_matched"]

CONFIG_ORDER = [
    "ward_euclidean",
    "average_euclidean",
    "average_manhattan",
    "complete_euclidean",
    "complete_manhattan",
]

CONFIG_SPECS = {
    "ward_euclidean": {"linkage": "ward", "metric": "euclidean"},
    "average_euclidean": {"linkage": "average", "metric": "euclidean"},
    "average_manhattan": {"linkage": "average", "metric": "manhattan"},
    "complete_euclidean": {"linkage": "complete", "metric": "euclidean"},
    "complete_manhattan": {"linkage": "complete", "metric": "manhattan"},
}

K_VALUES = list(range(3, 13))
SAMPLE_SIZE = 10_000
PRIMARY_SEED = 42
STABILITY_SEEDS = [42, 43, 44, 45, 46]

MIN_CLUSTER_SHARE = 0.01
SILHOUETTE_TIE_TOLERANCE = 1e-12

BASELINE_CONFIG = "ward_euclidean"
BASELINE_K = 8

# Shared stability anchor equals the fixed baseline.
ANCHOR_CONFIG = BASELINE_CONFIG
ANCHOR_K = BASELINE_K

STABILITY_LEAD_THRESHOLD = 0.05
ADR_CONTRIBUTION_THRESHOLD = 0.30
ADR_ARI_THRESHOLD = 0.60
INTERPRETABILITY_SHARE_MARGIN = 0.05
INTERPRETABILITY_CONTINUOUS_MARGIN = 0.5
RARE_LEVEL_THRESHOLD = 0.01

PDIST_METRIC = {"euclidean": "euclidean", "manhattan": "cityblock"}


# ---------------------------------------------------------------------------
# Cluster-size and tree helpers
# ---------------------------------------------------------------------------


def cluster_counts(labels: Iterable[int]) -> np.ndarray:
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("labels must be a non-empty 1-D array")
    _, counts = np.unique(labels, return_counts=True)
    return counts


def min_cluster_share(labels: Iterable[int]) -> float:
    return float(cluster_counts(labels).min() / len(labels))


def is_valid_cluster_size(
    labels: Iterable[int], min_share: float = MIN_CLUSTER_SHARE
) -> bool:
    # Small tolerance so exactly 100/10000 passes the >= 0.01 boundary.
    return bool(min_cluster_share(labels) + 1e-12 >= min_share)


def compute_gap_table(
    Z: np.ndarray, k_values: Iterable[int] = K_VALUES
) -> pd.DataFrame:
    """Compute the locked merge-height gap definition.

    For an ``n``-observation 0-indexed SciPy linkage matrix ``Z``:

        Delta(k) = Z[n - k, 2] - Z[n - k - 1, 2]

    ``Delta(k)`` is the height of the merge reducing ``k`` clusters to
    ``k - 1`` minus the height of the merge reducing ``k + 1`` clusters to
    ``k``. ``gap_meaningful`` is true when ``Delta(k)`` is at least the
    third-largest gap for this configuration (ties at the cutoff included).
    """
    Z = np.asarray(Z, dtype=float)
    if Z.ndim != 2 or Z.shape[1] != 4:
        raise ValueError("Z must be a SciPy linkage matrix with 4 columns")
    n = Z.shape[0] + 1
    ks = [int(k) for k in k_values]
    if len(ks) < 3:
        raise ValueError("At least three k values are required for top-3 gaps")

    rows: list[dict[str, Any]] = []
    for k in ks:
        first = n - k
        second = n - k - 1
        if second < 0 or first >= Z.shape[0]:
            raise IndexError(f"k={k} is outside the valid range for n={n}")
        delta = float(Z[first, 2] - Z[second, 2])
        rows.append({"k": k, "delta_k": delta})

    gaps = np.array([row["delta_k"] for row in rows], dtype=float)
    threshold = float(np.sort(gaps)[-3])
    for row in rows:
        row["gap_top3_threshold"] = threshold
        row["gap_meaningful"] = bool(row["delta_k"] >= threshold)

    return pd.DataFrame(rows)


def cut_tree_all_k(
    Z: np.ndarray,
    k_values: Iterable[int] = K_VALUES,
    expected_n: int | None = None,
) -> tuple[dict[int, np.ndarray], float, float]:
    """Cut one linkage tree for all k values with a single ``cut_tree`` call.

    Returns ``(labels_by_k, batch_time_seconds, amortized_cut_time_per_k)``.
    """
    ks = [int(k) for k in k_values]
    start = time.perf_counter()
    raw = cut_tree(Z, n_clusters=ks)
    batch_time = float(time.perf_counter() - start)
    raw = np.asarray(raw)
    if raw.ndim == 1:
        raw = raw.reshape(-1, 1)
    if raw.shape[1] != len(ks):
        raise ValueError("cut_tree returned an unexpected number of columns")
    if expected_n is not None and raw.shape[0] != expected_n:
        raise ValueError("cut_tree returned an unexpected number of rows")

    labels_by_k: dict[int, np.ndarray] = {}
    for column, k in enumerate(ks):
        labels = raw[:, column].astype(np.int64)
        n_unique = int(np.unique(labels).size)
        if n_unique != k:
            raise ValueError(
                f"cut_tree produced {n_unique} clusters for k={k}, expected {k}"
            )
        labels_by_k[k] = labels
    amortized = float(batch_time / len(ks))
    return labels_by_k, batch_time, amortized


def top3_meaningful_flags(deltas: Iterable[float]) -> tuple[list[bool], float]:
    """Return meaningful flags and the third-largest value (ties included)."""
    values = np.asarray(list(deltas), dtype=float)
    if values.size < 3:
        raise ValueError("At least three gap values are required")
    threshold = float(np.sort(values)[-3])
    return [bool(v >= threshold) for v in values], threshold


# ---------------------------------------------------------------------------
# Deterministic selection rules
# ---------------------------------------------------------------------------


def _sort_candidates_for_selection(pool: pd.DataFrame) -> pd.DataFrame:
    ordered = pool.copy()
    ordered["_cfg_order"] = ordered["config_id"].map(
        {name: i for i, name in enumerate(CONFIG_ORDER)}
    )
    ordered["_cfg_order"] = ordered["_cfg_order"].fillna(len(CONFIG_ORDER))
    ordered["_sil_round"] = np.round(
        ordered["silhouette"].to_numpy(dtype=float), 12
    )
    ordered = ordered.sort_values(
        [
            "_sil_round",
            "davies_bouldin",
            "calinski_harabasz",
            "k",
            "_cfg_order",
        ],
        ascending=[False, True, False, True, True],
        kind="mergesort",
    )
    return ordered.drop(columns=["_cfg_order", "_sil_round"])


def select_deployed_candidate(candidates: pd.DataFrame, weighting: str) -> dict[str, Any]:
    """Apply the locked deployed-model selection rule for one weighting."""
    subset = candidates.loc[candidates["weighting"] == weighting].copy()
    if subset.empty:
        raise ValueError(f"No grid-search candidates found for {weighting!r}")

    valid = subset.loc[subset["valid"].astype(bool)].copy()
    if valid.empty:
        raise ValueError(
            f"No valid grid-search candidate for {weighting!r}; refusing to select a model"
        )

    meaningful = valid.loc[valid["gap_meaningful"].astype(bool)].copy()
    fallback_used = meaningful.empty
    pool = valid if fallback_used else meaningful
    chosen = _sort_candidates_for_selection(pool).iloc[0].to_dict()
    chosen["supported_by_merge_heights"] = bool(
        chosen.get("gap_meaningful", False)
    )
    chosen["selection_fallback_used"] = bool(fallback_used)
    return chosen


def best_valid_per_linkage(
    candidates: pd.DataFrame, weighting: str
) -> pd.DataFrame:
    """Informational best valid grid candidate per linkage (not a deployed model)."""
    subset = candidates.loc[candidates["weighting"] == weighting].copy()
    valid = subset.loc[subset["valid"].astype(bool)].copy()
    rows: list[dict[str, Any]] = []
    for linkage in ["ward", "average", "complete"]:
        group = valid.loc[valid["linkage"] == linkage].copy()
        if group.empty:
            rows.append(
                {
                    "weighting": weighting,
                    "linkage": linkage,
                    "available": False,
                    "config_id": None,
                    "metric": None,
                    "k": np.nan,
                    "silhouette": np.nan,
                    "davies_bouldin": np.nan,
                    "calinski_harabasz": np.nan,
                    "min_cluster_share": np.nan,
                    "gap_meaningful": None,
                }
            )
            continue
        group["_metric_order"] = group["metric"].map(
            {"euclidean": 0, "manhattan": 1}
        )
        group["_sil_round"] = np.round(
            group["silhouette"].to_numpy(dtype=float), 12
        )
        group = group.sort_values(
            [
                "_sil_round",
                "davies_bouldin",
                "calinski_harabasz",
                "k",
                "_metric_order",
            ],
            ascending=[False, True, False, True, True],
            kind="mergesort",
        )
        best = group.iloc[0]
        rows.append(
            {
                "weighting": weighting,
                "linkage": linkage,
                "available": True,
                "config_id": best["config_id"],
                "metric": best["metric"],
                "k": int(best["k"]),
                "silhouette": float(best["silhouette"]),
                "davies_bouldin": float(best["davies_bouldin"]),
                "calinski_harabasz": float(best["calinski_harabasz"]),
                "min_cluster_share": float(best["min_cluster_share"]),
                "gap_meaningful": bool(best["gap_meaningful"]),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Nearest-center assignment (used by later pipeline stages)
# ---------------------------------------------------------------------------


def fit_cluster_centers(
    X: np.ndarray, labels: Iterable[int], metric: str
) -> tuple[np.ndarray, np.ndarray]:
    """Fit cluster centers: mean for Euclidean, coordinate median for Manhattan."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    cluster_ids = np.unique(labels)
    centers = []
    for cid in cluster_ids:
        block = X[labels == cid]
        if metric == "euclidean":
            centers.append(block.mean(axis=0))
        elif metric == "manhattan":
            centers.append(np.median(block, axis=0))
        else:
            raise ValueError(f"Unsupported assignment metric: {metric!r}")
    return cluster_ids.astype(np.int64), np.vstack(centers)


def assign_nearest_centers(
    X_target: np.ndarray,
    cluster_ids: np.ndarray,
    centers: np.ndarray,
    metric: str,
) -> np.ndarray:
    """Assign rows to nearest center; ties go to the lowest cluster label."""
    X_target = np.asarray(X_target, dtype=float)
    centers = np.asarray(centers, dtype=float)
    order = np.argsort(cluster_ids)
    cluster_ids = np.asarray(cluster_ids)[order]
    centers = centers[order]
    n = X_target.shape[0]
    dists = np.empty((n, centers.shape[0]), dtype=float)
    for j, center in enumerate(centers):
        if metric == "euclidean":
            diff = X_target - center
            dists[:, j] = np.sum(diff * diff, axis=1)
        elif metric == "manhattan":
            dists[:, j] = np.sum(np.abs(X_target - center), axis=1)
        else:
            raise ValueError(f"Unsupported assignment metric: {metric!r}")
    # np.argmin returns the first minimum; centers are sorted by cluster_id.
    nearest = np.argmin(dists, axis=1)
    return cluster_ids[nearest]
