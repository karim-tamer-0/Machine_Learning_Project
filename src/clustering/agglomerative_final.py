"""Final artifacts for the selected agglomerative model.

The final artifact set is chosen by the locked ADR-dominance rule:

- ``with_adr`` when the rule does not trigger (current run), or
- ``final_no_adr`` when it triggers, reusing the retained No-ADR ablation fit
  and its linkage matrix ``Z``.

All downstream quantities are computed in the final feature space. The seed-42
tree-cut labels are authoritative; every other row is assigned by nearest
centers (mean for Euclidean, coordinate-wise median for Manhattan; ties go to
the lowest cluster label). No model is refit on the full 49,859 rows.

Run from the project root:

    python -m src.clustering.agglomerative_final
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Iterable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from src.clustering import agglomerative_common as common
from src.clustering import agglomerative_core as core

MONTHS_ORDER = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]

# Text reused in CSV/JSON outputs to make clear that outcome columns are summaries only and
# never were inputs to fitting, selection or scoring.
POSTHOC_LABEL = (
    "POST-HOC DESCRIPTIVE ONLY; NOT USED FOR FITTING, TUNING, SCORING, "
    "SELECTION, INTERPRETABILITY OR WEIGHTING"
)

EXCLUDED_NUMERIC = [
    "BookingChanges",
    "TotalOfSpecialRequests",
    "DaysInWaitingList",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "RequiredCarParkingSpaces",
    "IsRepeatedGuest",
    "ArrivalDateYear",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
]
EXCLUDED_CATEGORICAL = ["DepositType", "DistributionChannel", "AssignedRoomType"]


def _display_path(path: Path) -> str:
    try:
        return Path(path).relative_to(common.PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _metric_matched_silhouette(
    X: np.ndarray, labels: np.ndarray, metric: str
) -> float:
    """Metric-matched silhouette with an explicit precomputed distance matrix."""
    # Build the full square distance matrix because silhouette_score(metric="precomputed")
    # expects one; free it promptly since 10k x 10k float64 is ~800 MB.
    condensed = pdist(X, metric=core.PDIST_METRIC[metric])
    D = squareform(condensed)
    del condensed
    gc.collect()
    value = float(silhouette_score(D, labels, metric="precomputed"))
    del D
    gc.collect()
    return value


def _cluster_size_dict(labels: Iterable[int]) -> dict[str, int]:
    values, counts = np.unique(np.asarray(labels), return_counts=True)
    return {str(int(v)): int(c) for v, c in zip(values, counts)}


def _top_level(series: pd.Series) -> tuple[str, float]:
    """Return the modal level and its share, breaking ties by level name."""
    values = series.astype(str)
    counts = values.value_counts(dropna=False)
    if counts.empty:
        return "", 0.0
    # Ties at the maximum count are resolved deterministically by sorted level name.
    max_count = int(counts.max())
    levels = sorted(str(level) for level in counts[counts == max_count].index)
    return levels[0], float(max_count / len(values))


def _continuous_stats(values: pd.Series, prefix: str) -> dict[str, float]:
    arr = values.to_numpy(dtype=float)
    return {
        f"mean_{prefix}": float(np.mean(arr)),
        f"median_{prefix}": float(np.median(arr)),
    }


def _prepare_profiling(
    profiling: pd.DataFrame, grouping: dict[str, Any]
) -> pd.DataFrame:
    """Recreate engineered fields and apply the committed category grouping."""
    # Descriptive fields for reporting only; clustering uses the saved weighted feature
    # matrices, not this profiling table.
    prof = profiling.copy()
    if "TotalNights" not in prof.columns:
        prof["TotalNights"] = prof["StaysInWeekendNights"].astype(float) + prof[
            "StaysInWeekNights"
        ].astype(float)
    if "HasChildren" not in prof.columns:
        prof["HasChildren"] = (
            prof["Children"].astype(float) + prof["Babies"].astype(float) > 0
        ).astype(int)
    if "HasWeekendNight" not in prof.columns:
        prof["HasWeekendNight"] = (
            prof["StaysInWeekendNights"].astype(float) > 0
        ).astype(int)

    meal_mapping = grouping.get("meal_mapping", {})
    prof["Meal_grouped"] = prof["Meal"].astype(str).replace(meal_mapping)

    rare_rooms = set(grouping.get("rare_room_levels", ["C", "G"]))
    prof["ReservedRoomType_grouped"] = prof["ReservedRoomType"].astype(str).where(
        ~prof["ReservedRoomType"].astype(str).isin(rare_rooms), "Other"
    )

    top_countries = set(grouping.get("top_countries_frequency_order", []))
    raw_country = prof["Country"].astype("string").fillna("Other")
    prof["Country_grouped"] = raw_country.where(
        raw_country.isin(top_countries), "Other"
    )
    prof["IsPRT"] = (raw_country == "PRT").astype(int)
    return prof


def _profile_row(
    subset: pd.DataFrame,
    *,
    row_type: str,
    cluster: int | None,
    n_total: int,
    artifact_set: str,
    weighting: str,
) -> dict[str, Any]:
    n_rows = int(len(subset))
    row: dict[str, Any] = {
        "row_type": row_type,
        "cluster": cluster,
        "n_rows": n_rows,
        "share": float(n_rows / n_total),
        "artifact_set": artifact_set,
        "weighting": weighting,
    }
    for name in ["LeadTime", "ADR", "Adults", "TotalNights"]:
        row.update(_continuous_stats(subset[name], name))
    for name in ["HasChildren", "HasWeekendNight", "IsPRT"]:
        row[f"share_{name}"] = float(subset[name].astype(float).mean())

    for label, column in [
        ("ArrivalDateMonth", "ArrivalDateMonth"),
        ("Meal", "Meal_grouped"),
        ("MarketSegment", "MarketSegment"),
        ("ReservedRoomType", "ReservedRoomType_grouped"),
        ("CustomerType", "CustomerType"),
        ("Country", "Country_grouped"),
    ]:
        level, share = _top_level(subset[column])
        row[f"top_{label}"] = level
        row[f"share_top_{label}"] = share
    return row


def _build_cluster_profiles(
    prof: pd.DataFrame,
    assignments: pd.DataFrame,
    *,
    artifact_set: str,
    weighting: str,
) -> pd.DataFrame:
    merged = prof.merge(
        assignments[["row_id", "cluster"]], on="row_id", how="left", validate="one_to_one"
    )
    if merged["cluster"].isna().any():
        raise ValueError("Some profiling rows have no final cluster assignment")
    # One population baseline row followed by one row per cluster; all values are
    # descriptive summaries in original booking units, not model inputs.
    n_total = len(merged)
    rows = [
        _profile_row(
            merged,
            row_type="population",
            cluster=None,
            n_total=n_total,
            artifact_set=artifact_set,
            weighting=weighting,
        )
    ]
    for cluster in sorted(int(c) for c in merged["cluster"].unique()):
        subset = merged.loc[merged["cluster"] == cluster]
        rows.append(
            _profile_row(
                subset,
                row_type="cluster",
                cluster=cluster,
                n_total=n_total,
                artifact_set=artifact_set,
                weighting=weighting,
            )
        )
    out = pd.DataFrame(rows)
    out["cluster"] = out["cluster"].astype("Int64")
    return out


def _posthoc_row(
    subset: pd.DataFrame,
    *,
    row_type: str,
    cluster: int | None,
    n_total: int,
    artifact_set: str,
    weighting: str,
) -> dict[str, Any]:
    n_rows = int(len(subset))
    row: dict[str, Any] = {
        "table_label": POSTHOC_LABEL,
        "row_type": row_type,
        "cluster": cluster,
        "n_rows": n_rows,
        "share": float(n_rows / n_total),
        "artifact_set": artifact_set,
        "weighting": weighting,
        "canceled_count": int(subset["IsCanceled"].astype(int).sum()),
        "cancellation_rate": float(subset["IsCanceled"].astype(float).mean()),
    }

    # Outcome and reservation-status columns are summarized after clustering only; they
    # are never used to fit, select or score the model.
    status = subset["ReservationStatus"].astype(str)
    status_level, status_share = _top_level(status)
    row["reservation_status_top"] = status_level
    row["reservation_status_top_share"] = status_share
    for level in ["Check-Out", "Canceled", "No-Show"]:
        safe = level.replace("-", "")
        row[f"share_ReservationStatus_{safe}"] = float((status == level).mean())

    for name in EXCLUDED_NUMERIC:
        row.update(_continuous_stats(subset[name], name))

    for name in EXCLUDED_CATEGORICAL:
        level, share = _top_level(subset[name])
        row[f"top_{name}"] = level
        row[f"share_top_{name}"] = share

    row["share_Agent_present"] = float(subset["Agent"].notna().mean())
    row["share_Company_present"] = float(subset["Company"].notna().mean())

    dates = pd.to_datetime(subset["ReservationStatusDate"], errors="coerce")
    row["reservation_status_date_min"] = (
        dates.min().date().isoformat() if dates.notna().any() else ""
    )
    row["reservation_status_date_max"] = (
        dates.max().date().isoformat() if dates.notna().any() else ""
    )
    return row


def _build_posthoc_outcome_summary(
    prof: pd.DataFrame,
    assignments: pd.DataFrame,
    *,
    artifact_set: str,
    weighting: str,
) -> pd.DataFrame:
    merged = prof.merge(
        assignments[["row_id", "cluster"]], on="row_id", how="left", validate="one_to_one"
    )
    if merged["cluster"].isna().any():
        raise ValueError("Some post-hoc rows have no final cluster assignment")
    n_total = len(merged)
    rows = [
        _posthoc_row(
            merged,
            row_type="population",
            cluster=None,
            n_total=n_total,
            artifact_set=artifact_set,
            weighting=weighting,
        )
    ]
    for cluster in sorted(int(c) for c in merged["cluster"].unique()):
        subset = merged.loc[merged["cluster"] == cluster]
        rows.append(
            _posthoc_row(
                subset,
                row_type="cluster",
                cluster=cluster,
                n_total=n_total,
                artifact_set=artifact_set,
                weighting=weighting,
            )
        )
    out = pd.DataFrame(rows)
    out["cluster"] = out["cluster"].astype("Int64")
    return out


def _build_block_diagnostics(
    X_sample: np.ndarray,
    labels: np.ndarray,
    feature_columns: list[str],
    blocks: list[dict[str, Any]],
    *,
    artifact_set: str,
    weighting: str,
    config_id: str,
    k: int,
) -> pd.DataFrame:
    diag = core.compute_block_diagnostics(
        X_sample, labels, feature_columns, blocks
    )
    diag.insert(0, "artifact_set", artifact_set)
    diag.insert(1, "weighting", weighting)
    diag.insert(2, "config_id", config_id)
    diag.insert(3, "k", int(k))
    diag.insert(4, "labels_source", "seed42_tree_cut")
    diag.insert(5, "n_samples", int(len(labels)))
    return diag


def _build_block_variance_table(
    X_sample: np.ndarray,
    X_full: np.ndarray,
    feature_columns: list[str],
    blocks: list[dict[str, Any]],
    *,
    artifact_set: str,
    weighting: str,
    representation: str,
    preprocessing_dir: Path,
) -> pd.DataFrame:
    notes_path = preprocessing_dir / "block_variance_table.csv"
    notes_by_block: dict[str, str] = {}
    if notes_path.exists():
        notes_df = pd.read_csv(notes_path)
        notes_by_block = {
            str(row["block"]): str(row["notes"]) for _, row in notes_df.iterrows()
        }

    col_index = {name: idx for idx, name in enumerate(feature_columns)}
    rows: list[dict[str, Any]] = []
    for block in blocks:
        columns = list(block["columns"])
        idx = [col_index[c] for c in columns]
        rows.append(
            {
                "artifact_set": artifact_set,
                "weighting": weighting,
                "representation": representation,
                "block": str(block["name"]),
                "block_type": block.get("type"),
                "d": block.get("d"),
                "sum_p_sq": block.get("sum_p_sq"),
                "n_columns": len(columns),
                "weight_per_column": float(block["weight_per_column"]),
                "declared_block_variance": float(block["block_variance"]),
                "realized_variance_full_population": float(
                    np.var(X_full[:, idx], axis=0).sum()
                ),
                "realized_variance_seed42_sample": float(
                    np.var(X_sample[:, idx], axis=0).sum()
                ),
                "columns": json.dumps(columns),
                "notes": notes_by_block.get(str(block["name"]), ""),
            }
        )
    return pd.DataFrame(rows)


def _build_final_metrics(
    *,
    artifact_set: str,
    selected_weighting: str,
    config: dict[str, Any],
    representation: str,
    n_sample: int,
    n_full: int,
    silhouette: float,
    davies_bouldin: float,
    calinski_harabasz: float,
    sample_labels: np.ndarray,
    full_labels: np.ndarray,
    tree_vs_nearest_ari: float,
    tree_vs_nearest_matching_rows: int,
    tree_vs_nearest_matching_share: float,
    center_method: str,
    baseline_row: pd.Series,
    tuned_row: pd.Series,
    tree_build_time_seconds: float,
    spec_sha: str | None,
    preprocessing_sha: str,
) -> pd.DataFrame:
    # Record which distance the silhouette was measured with. DB and CH do not take a metric
    # argument here, so they remain Euclidean-based diagnostics even for a Manhattan model.
    metric = str(config["metric"])
    baseline_metric = str(baseline_row["metric"])
    metric_matches_baseline = bool(metric == baseline_metric)
    metric_note = (
        f"Final tuned model uses {metric} silhouette; baseline uses "
        f"{baseline_metric}. Silhouettes are measured in different metrics and are "
        "not distance-identical, so they are not a like-for-like improvement. "
        "Davies-Bouldin and Calinski-Harabasz are Euclidean-based diagnostics even "
        "for the Manhattan model."
        if not metric_matches_baseline
        else (
            f"Final tuned model and baseline both use {metric} silhouette; "
            "silhouette is like-for-like. Davies-Bouldin and Calinski-Harabasz are "
            "Euclidean-based diagnostics."
        )
    )
    row = {
        "artifact_set": artifact_set,
        "weighting": selected_weighting,
        "representation": representation,
        "config_id": config["config_id"],
        "linkage": config["linkage"],
        "metric": metric,
        "k": int(config["k"]),
        "n_fit_sample": int(n_sample),
        "n_assigned_full": int(n_full),
        "silhouette": float(silhouette),
        "silhouette_metric": metric,
        "silhouette_is_metric_matched": True,
        "baseline_silhouette": float(baseline_row["silhouette"]),
        "baseline_silhouette_metric": baseline_metric,
        "metric_matches_baseline": metric_matches_baseline,
        "metric_comparison_note": metric_note,
        "davies_bouldin": float(davies_bouldin),
        "davies_bouldin_metric_note": (
            "Euclidean-based diagnostic; interpret with the Manhattan caveat when "
            "the model metric is Manhattan."
        ),
        "calinski_harabasz": float(calinski_harabasz),
        "delta_silhouette_vs_baseline": float(silhouette - baseline_row["silhouette"]),
        "delta_davies_bouldin_vs_baseline": float(
            davies_bouldin - baseline_row["davies_bouldin"]
        ),
        "delta_calinski_harabasz_vs_baseline": float(
            calinski_harabasz - baseline_row["calinski_harabasz"]
        ),
        "baseline_config_id": str(baseline_row["config_id"]),
        "baseline_k": int(baseline_row["k"]),
        "baseline_davies_bouldin": float(baseline_row["davies_bouldin"]),
        "baseline_calinski_harabasz": float(baseline_row["calinski_harabasz"]),
        "baseline_min_cluster_share": float(baseline_row["min_cluster_share"]),
        "sample_min_cluster_share": float(core.min_cluster_share(sample_labels)),
        "full_min_cluster_share": float(core.min_cluster_share(full_labels)),
        "sample_valid": bool(core.is_valid_cluster_size(sample_labels)),
        "full_valid": bool(core.is_valid_cluster_size(full_labels)),
        "sample_cluster_sizes": json.dumps(
            _cluster_size_dict(sample_labels), sort_keys=True
        ),
        "full_cluster_sizes": json.dumps(
            _cluster_size_dict(full_labels), sort_keys=True
        ),
        "tree_vs_nearest_ari": float(tree_vs_nearest_ari),
        "tree_vs_nearest_matching_rows": int(tree_vs_nearest_matching_rows),
        "tree_vs_nearest_matching_share": float(tree_vs_nearest_matching_share),
        "assignment_center_method": center_method,
        "fit_time_seconds": float(tuned_row["fit_time_seconds"]),
        "tree_build_time_seconds": float(tree_build_time_seconds),
        "refit_ari_tree_vs_sklearn": float(tuned_row["refit_ari_tree_vs_sklearn"]),
        "spec_commit_sha": spec_sha,
        "preprocessing_metadata_sha256": preprocessing_sha,
        "created_utc": common.utc_now(),
    }
    return pd.DataFrame([row])


def _build_baseline_vs_tuned(
    comparison: pd.DataFrame,
    baseline_df: pd.DataFrame,
    tuned_df: pd.DataFrame,
    *,
    artifact_set: str,
    selected_weighting: str,
) -> pd.DataFrame:
    out = comparison.copy()
    baseline_metric = {
        str(row["weighting"]): str(row["metric"])
        for _, row in baseline_df.iterrows()
    }
    baseline_values = {
        str(row["weighting"]): row for _, row in baseline_df.iterrows()
    }
    tuned_metrics = {
        str(row["weighting"]): str(row["metric"]) for _, row in tuned_df.iterrows()
    }
    rows: list[dict[str, Any]] = []
    # Add deltas relative to that weighting's baseline and mark the one row whose weighting is
    # the final deployed choice; the comparison table itself remains the shared baseline.
    for _, row in out.iterrows():
        weighting = str(row["weighting"])
        base = baseline_values[weighting]
        metric = str(row["metric"])
        is_baseline = str(row["model_role"]) == "baseline"
        matches = bool(metric == baseline_metric[weighting])
        if is_baseline:
            note = (
                f"Fixed baseline; silhouette metric {baseline_metric[weighting]}. "
                "Davies-Bouldin and Calinski-Harabasz are Euclidean-based diagnostics."
            )
        elif matches:
            note = (
                f"Tuned model uses the same silhouette metric ({metric}) as the "
                "baseline; silhouette is like-for-like."
            )
        else:
            note = (
                f"Tuned model uses {metric} silhouette while the baseline uses "
                f"{baseline_metric[weighting]}; silhouettes are not distance-identical "
                "and are not a like-for-like improvement. Davies-Bouldin and "
                "Calinski-Harabasz remain Euclidean-based diagnostics with the "
                "Manhattan caveat."
            )
        rows.append(
            {
                **row.to_dict(),
                "silhouette_metric": metric,
                "baseline_silhouette_metric": baseline_metric[weighting],
                "metric_matches_baseline": matches,
                "metric_comparison_note": note,
                "delta_silhouette_vs_baseline": float(
                    row["silhouette"] - base["silhouette"]
                ),
                "delta_davies_bouldin_vs_baseline": float(
                    row["davies_bouldin"] - base["davies_bouldin"]
                ),
                "delta_calinski_harabasz_vs_baseline": float(
                    row["calinski_harabasz"] - base["calinski_harabasz"]
                ),
                "delta_min_cluster_share_vs_baseline": float(
                    row["min_cluster_share"] - base["min_cluster_share"]
                ),
                "delta_k_vs_baseline": int(row["k"]) - int(base["k"]),
                "is_final_selected_weighting": bool(weighting == selected_weighting),
                "final_artifact_set": artifact_set if weighting == selected_weighting else "",
            }
        )
    return pd.DataFrame(rows)


def _build_per_linkage_table(
    per_linkage: pd.DataFrame,
    baseline_df: pd.DataFrame,
    *,
    selected_weighting: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in per_linkage.iterrows():
        weighting = str(row["weighting"])
        linkage = str(row["linkage"])
        if linkage == "ward":
            note = (
                "Same linkage and metric as the baseline (Ward/Euclidean); "
                "direct like-for-like comparison."
            )
        else:
            note = (
                f"{linkage.capitalize()} linkage; informational only and not "
                "like-for-like with the Ward/Euclidean baseline."
            )
        rows.append(
            {
                **row.to_dict(),
                "row_role": "per_linkage_best_valid",
                "is_baseline": False,
                "is_final_selected_weighting": bool(
                    weighting == selected_weighting
                ),
                "like_for_like_note": note,
            }
        )

    for _, row in baseline_df.iterrows():
        weighting = str(row["weighting"])
        rows.append(
            {
                "weighting": weighting,
                "linkage": "ward",
                "available": True,
                "config_id": row["config_id"],
                "metric": row["metric"],
                "k": int(row["k"]),
                "silhouette": float(row["silhouette"]),
                "davies_bouldin": float(row["davies_bouldin"]),
                "calinski_harabasz": float(row["calinski_harabasz"]),
                "min_cluster_share": float(row["min_cluster_share"]),
                "gap_meaningful": bool(row["gap_meaningful"]),
                "is_deployed": False,
                "row_role": "baseline",
                "is_baseline": True,
                "is_final_selected_weighting": bool(
                    weighting == selected_weighting
                ),
                "like_for_like_note": (
                    "Fixed baseline (Ward/Euclidean/k=8); reference row for the "
                    "Ward/Euclidean best-valid candidate."
                ),
            }
        )

    # Deterministic report order: baseline first, then best-valid candidates by fixed
    # linkage order (Ward, average, complete) using a stable sort.
    out = pd.DataFrame(rows)
    role_order = {
        "baseline": 0,
        "per_linkage_best_valid": 1,
    }
    linkage_order = {"ward": 0, "average": 1, "complete": 2}
    out["_role_order"] = out["row_role"].map(role_order).fillna(9)
    out["_linkage_order"] = out["linkage"].map(linkage_order).fillna(9)
    out = out.sort_values(
        ["weighting", "_role_order", "_linkage_order"], kind="mergesort"
    ).drop(columns=["_role_order", "_linkage_order"])
    out["k"] = out["k"].astype("Int64")
    return out


def _plot_dendrogram(Z: np.ndarray, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(14, 7))
    dendrogram(
        Z,
        truncate_mode="lastp",
        p=30,
        show_leaf_counts=True,
        leaf_rotation=90,
        leaf_font_size=8,
        above_threshold_color="grey",
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Truncated cluster/leaf (lastp=30)")
    ax.set_ylabel("Merge distance")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_pca(
    X: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
    cluster_ids: np.ndarray,
    path: Path,
    title: str,
) -> dict[str, float]:
    pca = PCA(n_components=2, random_state=core.PRIMARY_SEED)
    coords = pca.fit_transform(X)
    center_coords = pca.transform(centers)
    fig, ax = plt.subplots(figsize=(10, 8))
    for cid in sorted(int(c) for c in np.unique(labels)):
        mask = labels == cid
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=8,
            alpha=0.45,
            label=f"cluster {cid} (n={int(mask.sum())})",
        )
    ax.scatter(
        center_coords[:, 0],
        center_coords[:, 1],
        marker="X",
        s=180,
        c="black",
        edgecolors="white",
        linewidths=1.2,
        label="cluster centers",
        zorder=5,
    )
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)")
    ax.set_title(title)
    ax.legend(markerscale=2, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {
        "pc1_explained_variance_ratio": float(pca.explained_variance_ratio_[0]),
        "pc2_explained_variance_ratio": float(pca.explained_variance_ratio_[1]),
    }


def _format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return ""
        return f"{float(value):.6f}"
    if isinstance(value, (np.integer,)):
        return str(int(value))
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def _md_table(df: pd.DataFrame, columns: list[str]) -> str:
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for _, row in df.iterrows():
        lines.append(
            "| " + " | ".join(_format_cell(row[column]) for column in columns) + " |"
        )
    return "\n".join(lines)


def _output_file_list(paths: Iterable[Path]) -> list[str]:
    return sorted({_display_path(Path(p)) for p in paths})


def _write_run_notes(
    *,
    path: Path,
    artifact_set: str,
    selected_weighting: str,
    config: dict[str, Any],
    representation: str,
    tree_source: str,
    tree_path: Path,
    n_sample: int,
    n_full: int,
    center_method: str,
    final_metrics: pd.DataFrame,
    baseline_vs_tuned: pd.DataFrame,
    per_linkage: pd.DataFrame,
    ablation_df: pd.DataFrame,
    block_diag: pd.DataFrame,
    stability_df: pd.DataFrame,
    weighting_decision: dict[str, Any],
    adr_check: dict[str, Any],
    interpretability: dict[str, Any],
    cluster_profiles: pd.DataFrame,
    posthoc_df: pd.DataFrame,
    candidates: pd.DataFrame,
    output_files: list[str],
    spec_sha: str | None,
    preprocessing_sha: str,
    environment: dict[str, str],
    started_utc: str,
    finished_utc: str,
    elapsed: float,
) -> None:
    metrics = final_metrics.iloc[0]
    agreement_ari = float(metrics["tree_vs_nearest_ari"])
    agreement_rows = int(metrics["tree_vs_nearest_matching_rows"])
    agreement_share = float(metrics["tree_vs_nearest_matching_share"])

    lines: list[str] = [
        "# Agglomerative final run notes",
        "",
        f"Generated: {finished_utc}",
        f"Final artifact set: `{artifact_set}`",
        f"Selected weighting: `{selected_weighting}`",
        "",
        "## Final model",
        "",
        _md_table(
            pd.DataFrame(
                [
                    {
                        "artifact_set": artifact_set,
                        "weighting": selected_weighting,
                        "representation": representation,
                        "config_id": config["config_id"],
                        "linkage": config["linkage"],
                        "metric": config["metric"],
                        "k": int(config["k"]),
                        "fit_sample_rows": n_sample,
                        "assigned_full_rows": n_full,
                        "tree_source": tree_source,
                        "tree_path": _display_path(tree_path),
                        "center_method": center_method,
                    }
                ]
            ),
            [
                "artifact_set",
                "weighting",
                "representation",
                "config_id",
                "linkage",
                "metric",
                "k",
                "fit_sample_rows",
                "assigned_full_rows",
                "tree_source",
                "tree_path",
                "center_method",
            ],
        ),
        "",
        "The seed-42 tree-cut labels are authoritative. All other rows are assigned "
        "to the nearest center without refitting the model.",
        "",
        "## Nearest-center vs tree-label agreement (seed-42 sample)",
        "",
        f"- Adjusted Rand Index: **{agreement_ari:.6f}**",
        f"- Matching rows: **{agreement_rows:,} of {n_sample:,}**",
        f"- Matching share: **{agreement_share:.6f}**",
        "",
        "## Final metrics",
        "",
        _md_table(
            final_metrics,
            [
                "artifact_set",
                "weighting",
                "config_id",
                "linkage",
                "metric",
                "k",
                "silhouette",
                "silhouette_metric",
                "silhouette_is_metric_matched",
                "davies_bouldin",
                "calinski_harabasz",
                "sample_min_cluster_share",
                "full_min_cluster_share",
                "sample_valid",
                "full_valid",
                "tree_vs_nearest_ari",
                "tree_vs_nearest_matching_share",
            ],
        ),
        "",
        f"Metric note: {metrics['metric_comparison_note']}",
        "",
        "## Baseline vs tuned",
        "",
        _md_table(
            baseline_vs_tuned,
            [
                "weighting",
                "model_role",
                "config_id",
                "linkage",
                "metric",
                "k",
                "silhouette",
                "silhouette_metric",
                "davies_bouldin",
                "calinski_harabasz",
                "min_cluster_share",
                "delta_silhouette_vs_baseline",
                "delta_davies_bouldin_vs_baseline",
                "delta_calinski_harabasz_vs_baseline",
                "metric_matches_baseline",
            ],
        ),
        "",
    ]

    # Davies-Bouldin changes for both weightings.
    for weighting in core.WEIGHTINGS:
        base = baseline_vs_tuned.loc[
            (baseline_vs_tuned["weighting"] == weighting)
            & (baseline_vs_tuned["model_role"] == "baseline")
        ].iloc[0]
        tuned = baseline_vs_tuned.loc[
            (baseline_vs_tuned["weighting"] == weighting)
            & (baseline_vs_tuned["model_role"] == "tuned")
        ].iloc[0]
        lines.append(
            f"- `{weighting}` Davies-Bouldin: {base['davies_bouldin']:.6f} -> "
            f"{tuned['davies_bouldin']:.6f} "
            f"({tuned['davies_bouldin'] - base['davies_bouldin']:+.6f})."
        )

    # norm_based Ward k=3 vs k=7 near-tie.
    nb_ward = candidates.loc[
        (candidates["weighting"] == "norm_based")
        & (candidates["config_id"] == "ward_euclidean")
    ].set_index("k")
    k3 = nb_ward.loc[3]
    k7 = nb_ward.loc[7]
    lines.extend(
        [
            "",
            f"- `norm_based` Ward/Euclidean near-tie: k=3 silhouette "
            f"{k3['silhouette']:.6f} vs k=7 {k7['silhouette']:.6f} "
            f"(difference {k3['silhouette'] - k7['silhouette']:+.6f}). k=7 fails "
            f"the meaningful-gap rule: Delta(7)={k7['delta_k']:.6f} < "
            f"top-3 threshold {k7['gap_top3_threshold']:.6f}.",
            "",
            "## Per-linkage informational table",
            "",
            "This table is informational only. The Ward/Euclidean best valid "
            "candidate is shown next to the fixed baseline for a like-for-like "
            "(same linkage and metric) comparison.",
            "",
            _md_table(
                per_linkage,
                [
                    "weighting",
                    "row_role",
                    "linkage",
                    "config_id",
                    "metric",
                    "k",
                    "silhouette",
                    "davies_bouldin",
                    "calinski_harabasz",
                    "min_cluster_share",
                    "gap_meaningful",
                    "is_deployed",
                    "like_for_like_note",
                ],
            ),
            "",
        ]
    )

    # Like-for-like bullets for the selected weighting.
    sel_per_linkage = per_linkage.loc[
        (per_linkage["weighting"] == selected_weighting)
    ]
    sel_base = sel_per_linkage.loc[sel_per_linkage["row_role"] == "baseline"].iloc[0]
    sel_ward = sel_per_linkage.loc[
        (sel_per_linkage["row_role"] == "per_linkage_best_valid")
        & (sel_per_linkage["linkage"] == "ward")
    ].iloc[0]
    lines.extend(
        [
            f"- Selected weighting `{selected_weighting}` like-for-like "
            f"Ward/Euclidean: baseline k={int(sel_base['k'])} silhouette "
            f"{sel_base['silhouette']:.6f}, DB {sel_base['davies_bouldin']:.6f}, "
            f"CH {sel_base['calinski_harabasz']:.6f}; Ward best valid k="
            f"{int(sel_ward['k'])} silhouette {sel_ward['silhouette']:.6f}, DB "
            f"{sel_ward['davies_bouldin']:.6f}, CH "
            f"{sel_ward['calinski_harabasz']:.6f}. Differences: silhouette "
            f"{sel_ward['silhouette'] - sel_base['silhouette']:+.6f}, DB "
            f"{sel_ward['davies_bouldin'] - sel_base['davies_bouldin']:+.6f}, CH "
            f"{sel_ward['calinski_harabasz'] - sel_base['calinski_harabasz']:+.6f}.",
            "",
            f"- The deployed tuned model for `{selected_weighting}` is "
            f"`{config['config_id']}` (k={int(config['k'])}, metric "
            f"`{config['metric']}`). Its silhouette "
            f"{float(metrics['silhouette']):.6f} is not like-for-like with the "
            f"baseline's {float(metrics['baseline_silhouette']):.6f} "
            f"(`{metrics['baseline_silhouette_metric']}`) because the metrics differ.",
            "",
            "## Ablations (frozen deployed configuration per weighting)",
            "",
            _md_table(
                ablation_df,
                [
                    "weighting",
                    "representation",
                    "config_id",
                    "linkage",
                    "metric",
                    "k",
                    "silhouette",
                    "davies_bouldin",
                    "calinski_harabasz",
                    "min_cluster_share",
                    "ari_vs_main",
                    "valid",
                ],
            ),
            "",
            "## Block diagnostics (selected weighting, seed-42 tree labels)",
            "",
            _md_table(
                block_diag.loc[block_diag["weighting"] == selected_weighting],
                [
                    "block",
                    "block_type",
                    "n_columns",
                    "ssb",
                    "sst",
                    "eta2",
                    "contribution",
                ],
            ),
            "",
        ]
    )

    adr_contrib = float(
        block_diag.loc[
            (block_diag["weighting"] == selected_weighting)
            & (block_diag["block"] == "ADR"),
            "contribution",
        ].iloc[0]
    )
    lines.extend(
        [
            f"`Contribution_ADR` for `{selected_weighting}` is "
            f"**{adr_contrib:.6f}**.",
            "",
            "## Interpretability",
            "",
            f"- `norm_based`: passes={interpretability['per_weighting']['norm_based']['passes']}, "
            f"failing_clusters={interpretability['per_weighting']['norm_based']['failing_clusters']}, "
            f"failing_checks={interpretability['per_weighting']['norm_based']['failing_checks']}.",
            f"- `variance_matched`: passes={interpretability['per_weighting']['variance_matched']['passes']}, "
            f"failing_clusters={interpretability['per_weighting']['variance_matched']['failing_clusters']}, "
            f"failing_checks={interpretability['per_weighting']['variance_matched']['failing_checks']}.",
            "",
            "## Five-seed stability and weighting decision",
            "",
            _md_table(
                stability_df,
                [
                    "weighting",
                    "model_role",
                    "config_id",
                    "linkage",
                    "metric",
                    "k",
                    "full_mean",
                    "corrected_macro_mean",
                    "full_minus_corrected",
                ],
            ),
            "",
        ]
    )

    tuned_norm = stability_df.loc[
        (stability_df["weighting"] == "norm_based")
        & (stability_df["model_role"] == "tuned")
    ].iloc[0]
    tuned_var = stability_df.loc[
        (stability_df["weighting"] == "variance_matched")
        & (stability_df["model_role"] == "tuned")
    ].iloc[0]
    anchor_norm = stability_df.loc[
        (stability_df["weighting"] == "norm_based")
        & (stability_df["model_role"] == "anchor")
    ].iloc[0]
    anchor_var = stability_df.loc[
        (stability_df["weighting"] == "variance_matched")
        & (stability_df["model_role"] == "anchor")
    ].iloc[0]
    max_overlap_effect = float(stability_df["full_minus_corrected"].abs().max())
    lines.extend(
        [
            f"- Deployed tuned mean pairwise ARI: `variance_matched` "
            f"{tuned_var['full_mean']:.6f} (corrected "
            f"{tuned_var['corrected_macro_mean']:.6f}) vs `norm_based` "
            f"{tuned_norm['full_mean']:.6f} (corrected "
            f"{tuned_norm['corrected_macro_mean']:.6f}).",
            f"- Anchor comparison: `norm_based` full {anchor_norm['full_mean']:.6f} / "
            f"corrected {anchor_norm['corrected_macro_mean']:.6f}; "
            f"`variance_matched` full {anchor_var['full_mean']:.6f} / corrected "
            f"{anchor_var['corrected_macro_mean']:.6f}.",
            f"- Stability comparisons conflict: tuned comparison favors "
            f"`norm_based`, anchor comparison favors `variance_matched`. "
            f"Interpretability was invoked; both weightings pass, so the locked "
            f"final-tie default selected `variance_matched` "
            f"(`final_tie_default_used={weighting_decision['final_tie_default_used']}`).",
            f"- Overlap-correction effect: maximum absolute full-minus-corrected "
            f"difference across all stability rows is {max_overlap_effect:.6f} "
            f"(at most 0.001). Full-panel ARI is slightly optimistic because "
            f"non-42 draws overlap the seed-42 reference panel; the `U_s` "
            f"correction is partial.",
            "",
            "## ADR-dominance check",
            "",
            f"- Selected weighting: `{adr_check['selected_weighting']}`.",
            f"- `Contribution_ADR` = {adr_check['per_weighting'][selected_weighting]['contribution_adr']:.6f} "
            f"(condition 1 requires >= 0.30: "
            f"{adr_check['per_weighting'][selected_weighting]['condition_1_contribution_ge_threshold']}).",
            f"- `ARI(Main, No-ADR)` = {adr_check['per_weighting'][selected_weighting]['ari_main_no_adr']:.6f} "
            f"(condition 2 requires < 0.60: "
            f"{adr_check['per_weighting'][selected_weighting]['condition_2_ari_lt_threshold']}).",
            f"- Both conditions hold: "
            f"{adr_check['per_weighting'][selected_weighting]['both_conditions_hold']}. "
            f"Final artifact set: `{adr_check['final_artifact_set']}`. ADR remains in "
            f"the Main model; partial dominance is reported, not acted on.",
            "",
            "## Post-hoc outcome summary",
            "",
            f"**{POSTHOC_LABEL}.** The table is a descriptive summary of an "
            "already frozen model. It includes cancellation rate and other "
            "excluded outcome/post-booking columns. It is not used for fitting, "
            "tuning, scoring, selection, interpretability or weighting.",
            "",
            _md_table(
                posthoc_df,
                [
                    "row_type",
                    "cluster",
                    "n_rows",
                    "share",
                    "cancellation_rate",
                    "canceled_count",
                    "reservation_status_top",
                    "mean_BookingChanges",
                    "mean_TotalOfSpecialRequests",
                    "mean_DaysInWaitingList",
                    "mean_PreviousCancellations",
                    "top_DepositType",
                    "top_DistributionChannel",
                    "share_Agent_present",
                    "share_Company_present",
                ],
            ),
            "",
            "## Limitations",
            "",
            f"- The deployed `variance_matched` tuned model has mean pairwise "
            f"stability ARI {tuned_var['full_mean']:.3f}, well below the "
            f"`norm_based` tuned model's {tuned_norm['full_mean']:.3f}. Stability "
            f"was not the deciding factor because the tuned and anchor comparisons "
            f"conflicted.",
            f"- Within `variance_matched`, representation ablations give "
            f"ARI vs Main of "
            f"{ablation_df.loc[(ablation_df['weighting'] == 'variance_matched') & (ablation_df['representation'] == 'no_adr'), 'ari_vs_main'].iloc[0]:.3f} "
            f"(No-ADR), "
            f"{ablation_df.loc[(ablation_df['weighting'] == 'variance_matched') & (ablation_df['representation'] == 'no_customer_type'), 'ari_vs_main'].iloc[0]:.3f} "
            f"(No-CustomerType) and "
            f"{ablation_df.loc[(ablation_df['weighting'] == 'variance_matched') & (ablation_df['representation'] == 'is_prt'), 'ari_vs_main'].iloc[0]:.3f} "
            f"(IsPRT). ADR shows partial dominance only: Contribution_ADR "
            f"{adr_contrib:.3f} is below 0.30 while ARI(Main, No-ADR) "
            f"{adr_check['per_weighting'][selected_weighting]['ari_main_no_adr']:.3f} "
            f"is below 0.60, so only one ADR condition is met.",
            f"- Overlap correction changes the stability means by at most 0.001 "
            f"(maximum observed {max_overlap_effect:.6f}). The correction is partial.",
            f"- The interpretability checklist has low discriminating power with "
            f"the locked margins (0.05 share difference and 0.5 pooled SD): both "
            f"weightings pass with zero failing clusters and zero failing checks. "
            f"Passing the checklist does not by itself establish strong "
            f"substantive separation.",
            f"- The `variance_matched` tuned model uses a {config['metric']} "
            f"silhouette while its baseline uses "
            f"{metrics['baseline_silhouette_metric']}; these silhouettes are not "
            f"distance-identical. Davies-Bouldin and Calinski-Harabasz are "
            f"Euclidean-based diagnostics even for the Manhattan model.",
            f"- Full-panel stability ARI is slightly optimistic because non-42 "
            f"training draws overlap the seed-42 reference panel.",
            "",
            "## Output files",
            "",
        ]
    )
    lines.extend(f"- `{path}`" for path in output_files)
    lines.extend(
        [
            "",
            "## Provenance",
            "",
            f"- Spec commit SHA: `{spec_sha}`",
            f"- Preprocessing metadata SHA-256: `{preprocessing_sha}`",
            f"- Started (UTC): {started_utc}",
            f"- Finished (UTC): {finished_utc}",
            f"- Stage elapsed: {elapsed:.2f} s",
            f"- Environment: {json.dumps(environment, sort_keys=True)}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run_final(
    output_dir: Path = common.MODEL_OUTPUT_DIR,
    artifact_dir: Path = common.MODEL_ARTIFACT_DIR,
    preprocessing_dir: Path = common.PREPROCESSING_OUTPUT_DIR,
) -> dict[str, Any]:
    """Build the final artifact set selected by the ADR-dominance pointer."""
    output_dir = Path(output_dir)
    artifact_dir = Path(artifact_dir)
    preprocessing_dir = Path(preprocessing_dir)

    started_utc = common.utc_now()
    stage_start = time.perf_counter()

    # --- Phase 1: Load upstream decisions and resolve selected weighting/artifact set ---
    # Read the upstream decisions rather than recomputing them. The ADR check explicitly
    # names the chosen weighting and artifact set, and its trigger flag must agree with it.
    metadata = common.load_preprocessing_metadata(preprocessing_dir)
    selection = _read_json(output_dir / "grid_search" / "grid_search_selection.json")
    adr_check = _read_json(output_dir / "adr_dominance" / "adr_check.json")
    weighting_decision = _read_json(output_dir / "weighting" / "weighting_decision.json")
    interpretability = _read_json(
        output_dir / "interpretability" / "interpretability_summary.json"
    )

    selected_weighting = str(adr_check["selected_weighting"])
    artifact_set = str(adr_check["final_artifact_set"])
    triggered = bool(adr_check["adr_rule_triggered"])
    if artifact_set not in {"with_adr", "final_no_adr"}:
        raise ValueError(f"Unexpected final artifact set: {artifact_set!r}")
    if triggered != (artifact_set == "final_no_adr"):
        raise ValueError("ADR trigger flag and final artifact set disagree")

    # If the ADR rule triggered, every downstream quantity uses the no_adr feature space;
    # otherwise the full Main representation is used. Directory names mirror the artifact set.
    representation = "no_adr" if triggered else "main"
    final_dir = output_dir / ("final_no_adr" if triggered else "final")
    final_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    final_artifact_dir = (
        artifact_dir / "final" / ("final_no_adr" if triggered else "with_adr") / selected_weighting
    )
    final_artifact_dir.mkdir(parents=True, exist_ok=True)

    logger = common.setup_logger(
        final_dir / "run.log", logger_name="agglomerative.final"
    )
    versions = common.environment_versions()
    spec_sha = common.spec_commit_sha()
    preproc_meta_sha = common.sha256_file(
        preprocessing_dir / "preprocessing_metadata.json"
    )
    logger.info("Agglomerative final stage started")
    logger.info("Spec commit SHA: %s", spec_sha)
    logger.info("Preprocessing metadata sha256=%s", preproc_meta_sha)
    logger.info(
        "ADR check: selected_weighting=%s triggered=%s final_artifact_set=%s",
        selected_weighting,
        triggered,
        artifact_set,
    )

    cfg = selection["per_weighting"][selected_weighting]
    config = {
        "config_id": str(cfg["config_id"]),
        "linkage": str(cfg["linkage"]),
        "metric": str(cfg["metric"]),
        "k": int(cfg["k"]),
    }
    # --- Phase 2: Load the saved linkage tree and cut authoritative seed-42 labels ---
    # Reuse the exact saved tree: the deployed grid tree for Main, or the retained ablation
    # tree for No-ADR. No clustering model is refit on the full dataset in this stage.
    if triggered:
        z_path = (
            artifact_dir
            / "ablations"
            / selected_weighting
            / "no_adr_Z.npy"
        )
        tree_source = "no_adr_ablation_fit_reused"
    else:
        z_path = (
            artifact_dir
            / "linkage"
            / selected_weighting
            / f"{config['config_id']}_Z.npy"
        )
        tree_source = "deployed_grid_tree"
    if not z_path.exists():
        raise FileNotFoundError(f"Final linkage matrix not found: {z_path}")

    sample_ids, X_sample = common.load_sample_matrix(
        preprocessing_dir, metadata, weighting=selected_weighting, representation=representation
    )
    entry = metadata["matrices"][selected_weighting][representation]
    feature_columns = list(entry["feature_columns"])
    blocks = list(entry["blocks"])
    n_sample = int(X_sample.shape[0])

    Z = np.load(z_path)
    Z = np.asarray(Z, dtype=np.float64)
    if Z.shape != (n_sample - 1, 4) or not np.isfinite(Z).all():
        raise ValueError(f"Invalid final linkage matrix: {z_path}")

    labels_by_k, cut_batch_time, cut_amortized = core.cut_tree_all_k(
        Z, [config["k"]], expected_n=n_sample
    )
    tree_labels = labels_by_k[config["k"]]
    if triggered:
        # Cross-check the tree cut against the labels saved by the ablation stage; this
        # guarantees the final No-ADR model is the exact fit that was evaluated.
        retained = np.load(
            artifact_dir / "ablations" / selected_weighting / "no_adr_labels.npy"
        )
        if not np.array_equal(tree_labels, retained):
            raise ValueError(
                "No-ADR final tree-cut labels do not match the retained ablation labels"
            )
    logger.info(
        "Loaded %s tree from %s; cut k=%d in %.4f s (amortized %.4f s)",
        tree_source,
        z_path,
        config["k"],
        cut_batch_time,
        cut_amortized,
    )

    # --- Phase 3: Measure nearest-center agreement and score authoritative sample labels ---
    # Quantify how closely the rule used for unseen bookings reproduces the tree cut on the
    # seed-42 training sample; those tree labels remain authoritative for sample metrics.
    cluster_ids, centers = core.fit_cluster_centers(
        X_sample, tree_labels, config["metric"]
    )
    nearest_sample = core.assign_nearest_centers(
        X_sample, cluster_ids, centers, config["metric"]
    )
    tree_vs_nearest_ari = float(adjusted_rand_score(tree_labels, nearest_sample))
    matching_rows = int(np.sum(tree_labels == nearest_sample))
    matching_share = float(matching_rows / n_sample)
    center_method = (
        "coordinate_median" if config["metric"] == "manhattan" else "arithmetic_mean"
    )
    logger.info(
        "Nearest-center agreement on seed-42 sample: ARI=%.6f, matching=%d/%d (%.6f)",
        tree_vs_nearest_ari,
        matching_rows,
        n_sample,
        matching_share,
    )

    # Authoritative tree labels drive final metrics.
    silhouette = _metric_matched_silhouette(
        X_sample, tree_labels, config["metric"]
    )
    davies_bouldin = float(davies_bouldin_score(X_sample, tree_labels))
    calinski_harabasz = float(calinski_harabasz_score(X_sample, tree_labels))
    logger.info(
        "Final sample metrics: silhouette=%.6f (%s), db=%.6f, ch=%.6f, min_share=%.4f, valid=%s",
        silhouette,
        config["metric"],
        davies_bouldin,
        calinski_harabasz,
        core.min_cluster_share(tree_labels),
        core.is_valid_cluster_size(tree_labels),
    )

    # --- Phase 4: Assign all full rows by nearest centers and write assignments ---
    # Assign all 49,859 rows by nearest centers; never refit.
    # The full matrix is loaded from the selected representation/weighting's saved artifact.
    full_ids, X_full = common.load_full_matrix(
        preprocessing_dir,
        metadata,
        weighting=selected_weighting,
        representation=representation,
        preprocessing_artifact_dir=artifact_dir / "preprocessing",
    )
    if len(full_ids) != 49_859:
        raise ValueError(f"Expected 49,859 full rows, got {len(full_ids)}")
    full_labels = core.assign_nearest_centers(
        X_full, cluster_ids, centers, config["metric"]
    )
    n_full = int(len(full_labels))
    if len(np.unique(full_labels)) != config["k"]:
        raise ValueError(
            f"Full assignment produced {len(np.unique(full_labels))} clusters, "
            f"expected {config['k']}"
        )
    logger.info(
        "Assigned %d full rows by nearest centers (%s); cluster sizes=%s; min_share=%.4f",
        n_full,
        center_method,
        _cluster_size_dict(full_labels),
        core.min_cluster_share(full_labels),
    )

    assignments = pd.DataFrame(
        {
            "row_id": full_ids.astype(np.int64),
            "cluster": full_labels.astype(np.int64),
            "artifact_set": artifact_set,
            "weighting": selected_weighting,
            "assignment_method": f"nearest_center_{center_method}_{config['metric']}",
        }
    )
    # Keep both label sources in assignments.csv: `cluster` is the deployed nearest-center
    # label, while `tree_label` is filled only for rows in the seed-42 tree sample.
    sample_map = pd.Series(tree_labels, index=sample_ids)
    assignments["tree_label"] = assignments["row_id"].map(sample_map).astype("Int64")
    assignments["is_seed42_sample"] = assignments["row_id"].isin(
        set(int(x) for x in sample_ids)
    )
    assignments = assignments[
        [
            "row_id",
            "cluster",
            "tree_label",
            "is_seed42_sample",
            "artifact_set",
            "weighting",
            "assignment_method",
        ]
    ]
    assignments_path = final_dir / "assignments.csv"
    assignments.to_csv(assignments_path, index=False)

    # --- Phase 5: Build profiles, post-hoc summaries, diagnostics and report tables ---
    # Profiles and clearly labelled post-hoc summaries.
    profiling = pd.read_csv(preprocessing_dir / "profiling_clean.csv")
    grouping = _read_json(preprocessing_dir / "category_grouping.json")
    prof = _prepare_profiling(profiling, grouping)
    if set(int(x) for x in prof["row_id"]) != set(int(x) for x in full_ids):
        raise ValueError("profiling_clean row_id set does not match full assignments")

    cluster_profiles = _build_cluster_profiles(
        prof,
        assignments,
        artifact_set=artifact_set,
        weighting=selected_weighting,
    )
    cluster_profiles_path = final_dir / "cluster_profiles.csv"
    cluster_profiles.to_csv(cluster_profiles_path, index=False)

    # The outcome/status table is strictly descriptive and never affects the labels or
    # scores computed from clustering features.
    posthoc_df = _build_posthoc_outcome_summary(
        prof,
        assignments,
        artifact_set=artifact_set,
        weighting=selected_weighting,
    )
    posthoc_path = final_dir / "posthoc_outcome_summary.csv"
    posthoc_df.to_csv(posthoc_path, index=False)

    # Block diagnostics and realized block variances in the final feature space.
    block_diag = _build_block_diagnostics(
        X_sample,
        tree_labels,
        feature_columns,
        blocks,
        artifact_set=artifact_set,
        weighting=selected_weighting,
        config_id=config["config_id"],
        k=config["k"],
    )
    block_diag_path = final_dir / "block_diagnostics.csv"
    block_diag.to_csv(block_diag_path, index=False)
    block_variance = _build_block_variance_table(
        X_sample,
        X_full,
        feature_columns,
        blocks,
        artifact_set=artifact_set,
        weighting=selected_weighting,
        representation=representation,
        preprocessing_dir=preprocessing_dir,
    )
    block_variance_path = final_dir / "block_variance_table.csv"
    block_variance.to_csv(block_variance_path, index=False)

    # Upstream tables for comparison and report additions.
    baseline_df = pd.read_csv(output_dir / "baseline" / "baseline_metrics.csv")
    tuned_df = pd.read_csv(output_dir / "grid_search" / "tuned_metrics.csv")
    comparison_df = pd.read_csv(output_dir / "comparison" / "baseline_vs_tuned.csv")
    per_linkage_raw = pd.read_csv(
        output_dir / "grid_search" / "per_linkage_best_valid.csv"
    )
    candidates = pd.read_csv(
        output_dir / "grid_search" / "grid_search_candidates.csv"
    )
    ablation_df = pd.read_csv(output_dir / "ablations" / "ablation_results.csv")
    stability_df = pd.read_csv(output_dir / "weighting" / "stability_summary.csv")

    baseline_row = baseline_df.loc[
        baseline_df["weighting"] == selected_weighting
    ].iloc[0]
    tuned_row = tuned_df.loc[tuned_df["weighting"] == selected_weighting].iloc[0]
    tree_summary = pd.read_csv(
        output_dir / "grid_search" / "linkage_tree_summary.csv"
    )
    tree_build_time_seconds = float(
        tree_summary.loc[
            (tree_summary["weighting"] == selected_weighting)
            & (tree_summary["config_id"] == config["config_id"]),
            "tree_build_time_seconds",
        ].iloc[0]
    )

    final_metrics = _build_final_metrics(
        artifact_set=artifact_set,
        selected_weighting=selected_weighting,
        config=config,
        representation=representation,
        n_sample=n_sample,
        n_full=n_full,
        silhouette=silhouette,
        davies_bouldin=davies_bouldin,
        calinski_harabasz=calinski_harabasz,
        sample_labels=tree_labels,
        full_labels=full_labels,
        tree_vs_nearest_ari=tree_vs_nearest_ari,
        tree_vs_nearest_matching_rows=matching_rows,
        tree_vs_nearest_matching_share=matching_share,
        center_method=center_method,
        baseline_row=baseline_row,
        tuned_row=tuned_row,
        tree_build_time_seconds=tree_build_time_seconds,
        spec_sha=spec_sha,
        preprocessing_sha=preproc_meta_sha,
    )
    final_metrics_path = final_dir / "final_metrics.csv"
    final_metrics.to_csv(final_metrics_path, index=False)

    baseline_vs_tuned = _build_baseline_vs_tuned(
        comparison_df,
        baseline_df,
        tuned_df,
        artifact_set=artifact_set,
        selected_weighting=selected_weighting,
    )
    baseline_vs_tuned_path = final_dir / "baseline_vs_tuned.csv"
    baseline_vs_tuned.to_csv(baseline_vs_tuned_path, index=False)

    per_linkage = _build_per_linkage_table(
        per_linkage_raw,
        baseline_df,
        selected_weighting=selected_weighting,
    )
    per_linkage_path = final_dir / "per_linkage_best_valid.csv"
    per_linkage.to_csv(per_linkage_path, index=False)

    # --- Phase 6: Render figures and save reproducibility artifacts and the live bundle ---
    # Figures from the final artifact set.
    dendrogram_path = figures_dir / "dendrogram.png"
    _plot_dendrogram(
        Z,
        dendrogram_path,
        title=(
            f"Final {artifact_set} dendrogram ({selected_weighting}, "
            f"{config['config_id']}, k={config['k']}; truncated lastp=30)"
        ),
    )
    pca_path = figures_dir / "clusters_pca_2d.png"
    pca_info = _plot_pca(
        X_sample,
        tree_labels,
        centers,
        cluster_ids,
        pca_path,
        title=(
            f"Final {artifact_set} clusters PCA (seed-42 sample, tree labels; "
            f"{config['config_id']}, k={config['k']})"
        ),
    )

    # Artifacts for reproducibility.
    # Save fitted centers and label arrays for reproducibility and the live nearest-center
    # bundle; these all describe the already-fitted seed-42 tree, not a new model.
    centers_df = pd.DataFrame(centers, columns=feature_columns)
    centers_df.insert(0, "cluster", cluster_ids)
    centers_path = final_artifact_dir / "centers.csv"
    centers_df.to_csv(centers_path, index=False)
    np.save(final_artifact_dir / "sample_tree_labels.npy", tree_labels)
    np.save(final_artifact_dir / "sample_nearest_labels.npy", nearest_sample)
    np.save(final_artifact_dir / "sample_row_ids.npy", sample_ids)
    np.save(final_artifact_dir / "full_row_ids.npy", full_ids)
    np.save(final_artifact_dir / "full_labels.npy", full_labels)
    bundle = {
        "artifact_set": artifact_set,
        "weighting": selected_weighting,
        "representation": representation,
        "config": config,
        "feature_columns": feature_columns,
        "cluster_ids": cluster_ids,
        "centers": centers,
        "center_method": center_method,
        "sample_row_ids": sample_ids,
        "sample_tree_labels": tree_labels,
        "sample_nearest_labels": nearest_sample,
        "full_row_ids": full_ids,
        "full_labels": full_labels,
        "tree_source": tree_source,
        "tree_path": _display_path(z_path),
    }
    bundle_path = final_artifact_dir / "final_bundle.joblib"
    joblib.dump(bundle, bundle_path)

    # Model summary.
    output_files = _output_file_list(
        [
            final_metrics_path,
            assignments_path,
            cluster_profiles_path,
            posthoc_path,
            block_diag_path,
            block_variance_path,
            baseline_vs_tuned_path,
            per_linkage_path,
            dendrogram_path,
            pca_path,
            final_dir / "run_notes.md",
            final_dir / "model_summary.json",
            final_dir / "run.log",
            final_dir / "run_metadata.json",
            centers_path,
            bundle_path,
        ]
    )
    elapsed = float(time.perf_counter() - stage_start)
    finished_utc = common.utc_now()

    _write_run_notes(
        path=final_dir / "run_notes.md",
        artifact_set=artifact_set,
        selected_weighting=selected_weighting,
        config=config,
        representation=representation,
        tree_source=tree_source,
        tree_path=z_path,
        n_sample=n_sample,
        n_full=n_full,
        center_method=center_method,
        final_metrics=final_metrics,
        baseline_vs_tuned=baseline_vs_tuned,
        per_linkage=per_linkage,
        ablation_df=ablation_df,
        block_diag=block_diag,
        stability_df=stability_df,
        weighting_decision=weighting_decision,
        adr_check=adr_check,
        interpretability=interpretability,
        cluster_profiles=cluster_profiles,
        posthoc_df=posthoc_df,
        candidates=candidates,
        output_files=output_files,
        spec_sha=spec_sha,
        preprocessing_sha=preproc_meta_sha,
        environment=versions,
        started_utc=started_utc,
        finished_utc=finished_utc,
        elapsed=elapsed,
    )

    # The JSON summary records decision provenance, sample vs full-assignment views and
    # output/artifact pointers; run_metadata below is the compact operational record.
    # --- Phase 7: Assemble the summary, write model/run metadata and return results ---
    summary = {
        "stage": "final",
        "artifact_set": artifact_set,
        "selected_weighting": selected_weighting,
        "config": config,
        "representation": representation,
        "tree_source": tree_source,
        "tree_path": _display_path(z_path),
        "sample": {
            "n_rows": n_sample,
            "primary_seed": core.PRIMARY_SEED,
            "labels_source": "seed42_tree_cut",
            "cluster_sizes": _cluster_size_dict(tree_labels),
        },
        "full_assignment": {
            "n_rows": n_full,
            "method": f"nearest_center_{center_method}_{config['metric']}",
            "cluster_sizes": _cluster_size_dict(full_labels),
            "min_cluster_share": float(core.min_cluster_share(full_labels)),
            "valid": bool(core.is_valid_cluster_size(full_labels)),
        },
        "metrics": {
            "silhouette": float(silhouette),
            "silhouette_metric": config["metric"],
            "silhouette_is_metric_matched": True,
            "metric_matches_baseline": bool(
                final_metrics.iloc[0]["metric_matches_baseline"]
            ),
            "metric_comparison_note": str(
                final_metrics.iloc[0]["metric_comparison_note"]
            ),
            "davies_bouldin": float(davies_bouldin),
            "calinski_harabasz": float(calinski_harabasz),
            "sample_min_cluster_share": float(core.min_cluster_share(tree_labels)),
            "sample_valid": bool(core.is_valid_cluster_size(tree_labels)),
            "baseline": {
                "config_id": str(baseline_row["config_id"]),
                "k": int(baseline_row["k"]),
                "metric": str(baseline_row["metric"]),
                "silhouette": float(baseline_row["silhouette"]),
                "davies_bouldin": float(baseline_row["davies_bouldin"]),
                "calinski_harabasz": float(baseline_row["calinski_harabasz"]),
            },
            "delta_vs_baseline": {
                "silhouette": float(
                    silhouette - baseline_row["silhouette"]
                ),
                "davies_bouldin": float(
                    davies_bouldin - baseline_row["davies_bouldin"]
                ),
                "calinski_harabasz": float(
                    calinski_harabasz - baseline_row["calinski_harabasz"]
                ),
            },
        },
        "assignment_agreement": {
            "tree_vs_nearest_ari": float(tree_vs_nearest_ari),
            "matching_rows": int(matching_rows),
            "matching_share": float(matching_share),
            "n_rows": n_sample,
            "center_method": center_method,
        },
        "block_diagnostics": {
            "contribution_adr": float(
                block_diag.loc[block_diag["block"] == "ADR", "contribution"].iloc[0]
            )
            if (block_diag["block"] == "ADR").any()
            else None,
            "n_blocks": int(len(block_diag)),
            "contribution_sum": float(block_diag["contribution"].sum()),
        },
        "weighting_decision": {
            "selected_weighting": weighting_decision["selected_weighting"],
            "decision_path": weighting_decision["decision_path"],
            "invocation_reasons": weighting_decision["invocation_reasons"],
            "interpretability_invoked": weighting_decision["interpretability"][
                "invoked"
            ],
            "final_tie_default_used": weighting_decision[
                "final_tie_default_used"
            ],
        },
        "adr_check": {
            "adr_rule_triggered": triggered,
            "final_artifact_set": artifact_set,
            "contribution_adr": adr_check["per_weighting"][selected_weighting][
                "contribution_adr"
            ],
            "ari_main_no_adr": adr_check["per_weighting"][selected_weighting][
                "ari_main_no_adr"
            ],
            "condition_1": adr_check["per_weighting"][selected_weighting][
                "condition_1_contribution_ge_threshold"
            ],
            "condition_2": adr_check["per_weighting"][selected_weighting][
                "condition_2_ari_lt_threshold"
            ],
        },
        "interpretability": {
            weighting: {
                "passes": interpretability["per_weighting"][weighting]["passes"],
                "failing_clusters": interpretability["per_weighting"][weighting][
                    "failing_clusters"
                ],
                "failing_checks": interpretability["per_weighting"][weighting][
                    "failing_checks"
                ],
            }
            for weighting in core.WEIGHTINGS
        },
        "posthoc": {
            "table_label": POSTHOC_LABEL,
            "path": _display_path(posthoc_path),
            "note": (
                "Descriptive summary of an already frozen model; not used for "
                "fitting, tuning, scoring, selection, interpretability or weighting."
            ),
        },
        "figures": {
            "dendrogram": _display_path(dendrogram_path),
            "pca_2d": _display_path(pca_path),
            **pca_info,
        },
        "outputs": {
            "final_dir": _display_path(final_dir),
            "final_metrics": _display_path(final_metrics_path),
            "assignments": _display_path(assignments_path),
            "cluster_profiles": _display_path(cluster_profiles_path),
            "posthoc_outcome_summary": _display_path(posthoc_path),
            "block_diagnostics": _display_path(block_diag_path),
            "block_variance_table": _display_path(block_variance_path),
            "baseline_vs_tuned": _display_path(baseline_vs_tuned_path),
            "per_linkage_best_valid": _display_path(per_linkage_path),
            "dendrogram": _display_path(dendrogram_path),
            "clusters_pca_2d": _display_path(pca_path),
            "run_notes": _display_path(final_dir / "run_notes.md"),
            "model_summary": _display_path(final_dir / "model_summary.json"),
            "run_log": _display_path(final_dir / "run.log"),
            "run_metadata": _display_path(final_dir / "run_metadata.json"),
        },
        "artifacts": {
            "final_artifact_dir": _display_path(final_artifact_dir),
            "centers": _display_path(centers_path),
            "final_bundle": _display_path(bundle_path),
            "tree_path": _display_path(z_path),
        },
        "output_files": output_files,
        "provenance": {
            "spec_commit_sha": spec_sha,
            "preprocessing_metadata_sha256": preproc_meta_sha,
            "preprocessing_final_rows": metadata.get("input", {}).get("final_rows"),
            "input_sha256": metadata.get("input", {}).get("sha256"),
        },
        "environment": versions,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "stage_elapsed_seconds": elapsed,
    }
    (final_dir / "model_summary.json").write_text(
        json.dumps(common.json_safe(summary), indent=2), encoding="utf-8"
    )

    run_metadata = {
        "stage": "final",
        "artifact_set": artifact_set,
        "selected_weighting": selected_weighting,
        "config": config,
        "representation": representation,
        "tree_source": tree_source,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "stage_elapsed_seconds": elapsed,
        "spec_commit_sha": spec_sha,
        "preprocessing_metadata_sha256": preproc_meta_sha,
        "environment": versions,
        "outputs": summary["outputs"],
        "artifacts": summary["artifacts"],
        "output_files": output_files,
    }
    (final_dir / "run_metadata.json").write_text(
        json.dumps(common.json_safe(run_metadata), indent=2), encoding="utf-8"
    )

    logger.info(
        "Final stage completed in %.2f s; outputs under %s", elapsed, final_dir
    )
    return {
        "summary": summary,
        "final_metrics": final_metrics,
        "assignments": assignments,
        "cluster_profiles": cluster_profiles,
        "posthoc_outcome_summary": posthoc_df,
        "block_diagnostics": block_diag,
        "block_variance_table": block_variance,
        "baseline_vs_tuned": baseline_vs_tuned,
        "per_linkage_best_valid": per_linkage,
        "metadata": run_metadata,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build final agglomerative artifacts for the selected model."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=common.MODEL_OUTPUT_DIR
    )
    parser.add_argument(
        "--artifact-dir", type=Path, default=common.MODEL_ARTIFACT_DIR
    )
    parser.add_argument(
        "--preprocessing-dir", type=Path, default=common.PREPROCESSING_OUTPUT_DIR
    )
    # Roots can be redirected for verification runs so tracked outputs/artifacts are not
    # overwritten; defaults target the standard project directories.
    args = parser.parse_args(argv)
    result = run_final(args.output_dir, args.artifact_dir, args.preprocessing_dir)
    metrics = result["final_metrics"].iloc[0]
    print("\nFinal metrics:")
    print(
        result["final_metrics"][
            [
                "artifact_set",
                "weighting",
                "config_id",
                "linkage",
                "metric",
                "k",
                "silhouette",
                "davies_bouldin",
                "calinski_harabasz",
                "tree_vs_nearest_ari",
                "tree_vs_nearest_matching_share",
            ]
        ].to_string(index=False)
    )
    print(
        f"\nNearest-center vs tree-label agreement: ARI={metrics['tree_vs_nearest_ari']:.6f}, "
        f"matching={int(metrics['tree_vs_nearest_matching_rows'])}/"
        f"{int(metrics['n_fit_sample'])} ({metrics['tree_vs_nearest_matching_share']:.6f})"
    )
    print(f"\nOutputs under {result['metadata']['outputs']['final_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
