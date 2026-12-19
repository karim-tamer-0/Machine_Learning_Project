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

# These constants mirror reports/agglomerative_spec.md. Changing a threshold or tie-break
# changes the deployed model, so keep them fixed across all evaluation stages.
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

    # --- Phase 1: Compute Delta(k) from the locked merge-height positions ---
    rows: list[dict[str, Any]] = []
    for k in ks:
        first = n - k
        second = n - k - 1
        if second < 0 or first >= Z.shape[0]:
            raise IndexError(f"k={k} is outside the valid range for n={n}")
        delta = float(Z[first, 2] - Z[second, 2])
        rows.append({"k": k, "delta_k": delta})

    # --- Phase 2: Flag gaps at or above the third-largest Delta(k) threshold ---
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
    # Deterministic preference order: highest silhouette (rounded to ignore last-bit float
    # noise), then lower Davies-Bouldin, higher Calinski-Harabasz, smaller k, and finally the
    # locked CONFIG_ORDER. mergesort keeps the result stable when all keys tie.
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

    # First discard invalid candidates (too-small clusters, etc.), then prefer candidates
    # supported by a top-3 merge-height gap. If no valid candidate has a meaningful gap, fall
    # back to all valid candidates and record that fallback in the selection metadata.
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
        # Informational summary only: apply the same metric preference (Euclidean before
        # Manhattan) and score tie-breaks within each linkage, without changing deployment.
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
    # Sort centers by cluster id up front. Then np.argmin's "first minimum" tie-break always
    # selects the lowest cluster label, independent of the order centers were passed in.
    order = np.argsort(cluster_ids)
    cluster_ids = np.asarray(cluster_ids)[order]
    centers = centers[order]
    n = X_target.shape[0]
    dists = np.empty((n, centers.shape[0]), dtype=float)
    for j, center in enumerate(centers):
        if metric == "euclidean":
            # Squared Euclidean has the same ordering as Euclidean distance and is cheaper.
            diff = X_target - center
            dists[:, j] = np.sum(diff * diff, axis=1)
        elif metric == "manhattan":
            dists[:, j] = np.sum(np.abs(X_target - center), axis=1)
        else:
            raise ValueError(f"Unsupported assignment metric: {metric!r}")
    # np.argmin returns the first minimum; centers are sorted by cluster_id.
    nearest = np.argmin(dists, axis=1)
    return cluster_ids[nearest]


# ---------------------------------------------------------------------------
# Block diagnostics, weighting decision and ADR rule (locked rules)
# ---------------------------------------------------------------------------


def compute_block_diagnostics(
    X: np.ndarray,
    labels: Iterable[int],
    feature_columns: Iterable[str],
    blocks: Iterable[dict[str, Any]],
) -> pd.DataFrame:
    """Compute SSB/SST/eta2/Contribution per original feature block.

    All quantities are computed in the weighted final feature space supplied
    as ``X`` (seed-42 fitted labels and represented matrix).
    """
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    feature_columns = list(feature_columns)
    if X.ndim != 2 or X.shape[0] != labels.shape[0]:
        raise ValueError("X and labels must have matching row counts")
    if X.shape[1] != len(feature_columns):
        raise ValueError("feature_columns length must match X columns")

    col_index = {name: idx for idx, name in enumerate(feature_columns)}
    # SSB is the between-cluster sum of squares, SST the total sum of squares. Each block's
    # eta2 is its SSB/SST, while contribution allocates the total SSB across blocks; the
    # block list must partition feature_columns so contributions sum to about 1.
    # --- Phase 1: Compute per-column total and between-cluster sums of squares ---
    overall_mean = X.mean(axis=0)
    sst_cols = np.sum((X - overall_mean) ** 2, axis=0)
    ssb_cols = np.zeros(X.shape[1], dtype=float)
    for cid in np.unique(labels):
        mask = labels == cid
        n_c = int(mask.sum())
        cluster_mean = X[mask].mean(axis=0)
        ssb_cols += n_c * (cluster_mean - overall_mean) ** 2

    # --- Phase 2: Aggregate SSB/SST by feature block and validate full coverage ---
    total_ssb = float(ssb_cols.sum())
    rows: list[dict[str, Any]] = []
    assigned: set[str] = set()
    for block in blocks:
        cols = list(block["columns"])
        missing = [c for c in cols if c not in col_index]
        if missing:
            raise ValueError(f"Block {block.get('name')!r} has unknown columns: {missing}")
        idx = [col_index[c] for c in cols]
        assigned.update(cols)
        ssb = float(ssb_cols[idx].sum())
        sst = float(sst_cols[idx].sum())
        rows.append(
            {
                "block": str(block["name"]),
                "block_type": block.get("type"),
                "n_columns": len(cols),
                "ssb": ssb,
                "sst": sst,
                "eta2": float(ssb / sst) if sst > 0 else float("nan"),
                "contribution": (
                    float(ssb / total_ssb) if total_ssb > 0 else float("nan")
                ),
            }
        )
    if assigned != set(feature_columns):
        raise ValueError(
            "Blocks do not cover all feature columns exactly once: "
            f"missing={sorted(set(feature_columns) - assigned)}"
        )
    return pd.DataFrame(rows)


def adr_dominance_rule(
    contribution_adr: float,
    ari_main_no_adr: float,
    contribution_threshold: float = ADR_CONTRIBUTION_THRESHOLD,
    ari_threshold: float = ADR_ARI_THRESHOLD,
) -> dict[str, Any]:
    """Apply the locked two-condition ADR-dominance rule."""
    # Small tolerance avoids flipping a boundary value such as 0.30000000000000004 due to
    # floating-point summation; the ARI condition is strict (<) and both must hold.
    condition_1 = bool(float(contribution_adr) >= contribution_threshold - 1e-12)
    condition_2 = bool(float(ari_main_no_adr) < ari_threshold)
    return {
        "contribution_adr": float(contribution_adr),
        "contribution_threshold": float(contribution_threshold),
        "condition_1_contribution_ge_threshold": condition_1,
        "ari_main_no_adr": float(ari_main_no_adr),
        "ari_threshold": float(ari_threshold),
        "condition_2_ari_lt_threshold": condition_2,
        "both_conditions_hold": bool(condition_1 and condition_2),
    }


def _stability_comparison_lead(
    full_norm: float,
    corrected_norm: float,
    full_var: float,
    corrected_var: float,
    threshold: float = STABILITY_LEAD_THRESHOLD,
) -> str:
    eps = 1e-12
    # A weighting wins on stability only if it leads by at least `threshold` on BOTH the full
    # pairwise ARI and the overlap-corrected macro ARI; otherwise the comparison is a tie.
    if full_norm - full_var >= threshold - eps and corrected_norm - corrected_var >= threshold - eps:
        return "norm_based"
    if full_var - full_norm >= threshold - eps and corrected_var - corrected_norm >= threshold - eps:
        return "variance_matched"
    return "tie"


def decide_weighting(
    stability_summary: pd.DataFrame,
    interpretability_summary: dict[str, dict[str, Any]],
    threshold: float = STABILITY_LEAD_THRESHOLD,
) -> dict[str, Any]:
    """Apply the locked stability + interpretability weighting decision rule."""
    # --- Phase 1: Compare stability leads for the tuned and anchor roles ---
    comparisons: dict[str, dict[str, Any]] = {}
    for role in ["tuned", "anchor"]:
        sub = stability_summary.loc[stability_summary["model_role"] == role]
        by_w = {row["weighting"]: row for _, row in sub.iterrows()}
        if set(by_w) != set(WEIGHTINGS):
            raise ValueError(f"Stability summary must contain both weightings for {role}")
        n = by_w["norm_based"]
        v = by_w["variance_matched"]
        outcome = _stability_comparison_lead(
            float(n["full_mean"]),
            float(n["corrected_macro_mean"]),
            float(v["full_mean"]),
            float(v["corrected_macro_mean"]),
            threshold=threshold,
        )
        comparisons[role] = {
            "full_mean_norm_based": float(n["full_mean"]),
            "full_mean_variance_matched": float(v["full_mean"]),
            "corrected_macro_mean_norm_based": float(n["corrected_macro_mean"]),
            "corrected_macro_mean_variance_matched": float(
                v["corrected_macro_mean"]
            ),
            "full_diff_norm_minus_vm": float(n["full_mean"] - v["full_mean"]),
            "corrected_diff_norm_minus_vm": float(
                n["corrected_macro_mean"] - v["corrected_macro_mean"]
            ),
            "lead_outcome": outcome,
        }

    passes = {w: bool(interpretability_summary[w]["passes"]) for w in WEIGHTINGS}
    failing_clusters = {
        w: int(interpretability_summary[w]["failing_clusters"]) for w in WEIGHTINGS
    }
    failing_checks = {
        w: int(interpretability_summary[w]["failing_checks"]) for w in WEIGHTINGS
    }

    tuned_outcome = comparisons["tuned"]["lead_outcome"]
    anchor_outcome = comparisons["anchor"]["lead_outcome"]

    # --- Phase 2: Apply interpretability checks when stability does not settle the winner ---
    # Decision order (locked by the spec):
    # 1. Compare tuned vs anchor stability for each role; agreement on the same weighting
    #    makes that weighting the stability_winner.
    # 2. If stability names a winner and it passes interpretability, deploy it.
    # 3. Otherwise invoke interpretability: if exactly one passes, pick it; if both pass,
    #    default to variance_matched; if both fail, prefer fewer failing clusters, then the
    #    variance_matched default. `reasons`/paths are saved for a transparent audit trail.
    stability_winner: str | None = None
    reasons: list[str] = []
    if tuned_outcome == anchor_outcome and tuned_outcome != "tie":
        stability_winner = tuned_outcome
    elif tuned_outcome != anchor_outcome and "tie" not in (tuned_outcome, anchor_outcome):
        reasons.append("stability_comparisons_conflict")
    else:
        reasons.append("stability_comparisons_tied")

    interpretability_invoked = False
    interpretability_path: str | None = None
    final_tie_default_used = False

    if stability_winner is not None and passes[stability_winner]:
        winner = stability_winner
        decision_path = "stability_winner_passes_interpretability"
    else:
        interpretability_invoked = True
        if stability_winner is not None and not passes[stability_winner]:
            reasons.append("stability_winner_failed_interpretability")
        if passes["norm_based"] and not passes["variance_matched"]:
            winner = "norm_based"
            interpretability_path = "exactly_one_weighting_passes"
        elif passes["variance_matched"] and not passes["norm_based"]:
            winner = "variance_matched"
            interpretability_path = "exactly_one_weighting_passes"
        elif passes["norm_based"] and passes["variance_matched"]:
            winner = "variance_matched"
            interpretability_path = "both_pass_final_tie_variance_matched_default"
            final_tie_default_used = True
        else:
            if failing_clusters["norm_based"] < failing_clusters["variance_matched"]:
                winner = "norm_based"
                interpretability_path = "both_fail_fewer_failing_clusters"
            elif failing_clusters["variance_matched"] < failing_clusters["norm_based"]:
                winner = "variance_matched"
                interpretability_path = "both_fail_fewer_failing_clusters"
            else:
                winner = "variance_matched"
                interpretability_path = (
                    "both_fail_equal_failing_clusters_variance_matched_default"
                )
                final_tie_default_used = True
        decision_path = "interpretability_invoked"

    return {
        "thresholds": {
            "stability_lead": float(threshold),
            "final_tie_default": "variance_matched",
        },
        "comparisons": comparisons,
        "stability_winner": stability_winner,
        "interpretability": {
            "passes_by_weighting": passes,
            "failing_clusters_by_weighting": failing_clusters,
            "failing_checks_by_weighting": failing_checks,
            "invoked": interpretability_invoked,
            "path": interpretability_path,
        },
        "decision_path": decision_path,
        "invocation_reasons": reasons,
        "final_tie_default_used": final_tie_default_used,
        "selected_weighting": winner,
    }
