"""Tests for agglomerative clustering core logic and grid-search outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist

from src.clustering import agglomerative_core as core
from src.clustering import agglomerative_pipeline as pipeline

MODEL_OUTPUT_DIR = Path("outputs/Clustering/agglomerative")
MODEL_ARTIFACT_DIR = Path("artifacts/clustering/agglomerative")


def _small_points(n_groups: int = 4, gap: float = 10.0) -> np.ndarray:
    pts = []
    for i in range(n_groups):
        base = i * gap
        pts.extend([[base], [base + 0.1]])
    return np.asarray(pts, dtype=float)


def test_gap_definition_on_known_synthetic_tree() -> None:
    X = _small_points(4, 10.0)
    Z = linkage(pdist(X), method="average")
    n = len(X)
    ks = [3, 4, 5]
    table = core.compute_gap_table(Z, k_values=ks)
    for row in table.itertuples(index=False):
        expected = Z[n - row.k, 2] - Z[n - row.k - 1, 2]
        assert row.delta_k == pytest.approx(expected)

    # Four tight pairs separated by large gaps: the largest gap is at k=4.
    best_k = int(table.loc[table["delta_k"].idxmax(), "k"])
    assert best_k == 4
    assert bool(table.loc[table["k"] == 4, "gap_meaningful"].iloc[0])


def test_top3_meaningful_jump_includes_ties_at_cutoff() -> None:
    flags, threshold = core.top3_meaningful_flags([5.0, 4.0, 3.0, 3.0, 1.0, 0.0])
    assert threshold == 3.0
    assert flags == [True, True, True, True, False, False]


def test_cut_tree_returns_exact_k_with_tied_heights() -> None:
    # Symmetric squares plus a distant point produce tied merge heights.
    X = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [5, 5]], dtype=float)
    Z = linkage(pdist(X), method="average")
    heights = Z[:, 2]
    assert len(np.unique(heights)) < len(heights)  # ties exist
    labels_by_k, batch_time, amortized = core.cut_tree_all_k(
        Z, [2, 3, 4], expected_n=5
    )
    assert batch_time >= 0
    assert amortized == pytest.approx(batch_time / 3)
    for k in [2, 3, 4]:
        labels = labels_by_k[k]
        assert len(labels) == 5
        assert len(np.unique(labels)) == k


def test_size_guard_boundary() -> None:
    labels_100 = np.array([0] * 100 + [1] * 9900)
    assert core.min_cluster_share(labels_100) == pytest.approx(0.01)
    assert core.is_valid_cluster_size(labels_100)

    labels_99 = np.array([0] * 99 + [1] * 9901)
    assert not core.is_valid_cluster_size(labels_99)


def _candidate_rows(rows: list[dict]) -> pd.DataFrame:
    base = {
        "weighting": "norm_based",
        "config_id": "ward_euclidean",
        "config_order": 0,
        "linkage": "ward",
        "metric": "euclidean",
        "davies_bouldin": 1.0,
        "calinski_harabasz": 100.0,
        "min_cluster_share": 0.05,
        "valid": True,
        "gap_meaningful": True,
    }
    return pd.DataFrame([{**base, **row} for row in rows])


def test_deployed_selection_requires_meaningful_gap_and_uses_tiebreaks() -> None:
    df = _candidate_rows(
        [
            {"config_id": "ward_euclidean", "k": 4, "silhouette": 0.50, "gap_meaningful": True},
            {"config_id": "average_euclidean", "config_order": 1, "linkage": "average", "k": 5, "silhouette": 0.60, "gap_meaningful": False},
            {"config_id": "complete_euclidean", "config_order": 3, "linkage": "complete", "k": 5, "silhouette": 0.55, "gap_meaningful": True, "davies_bouldin": 0.9},
        ]
    )
    selected = core.select_deployed_candidate(df, "norm_based")
    assert selected["config_id"] == "complete_euclidean"
    assert selected["k"] == 5
    assert selected["supported_by_merge_heights"] is True
    assert selected["selection_fallback_used"] is False

    # Equal silhouette -> lower DB wins.
    tie = _candidate_rows(
        [
            {"config_id": "ward_euclidean", "k": 4, "silhouette": 0.55, "davies_bouldin": 1.2},
            {"config_id": "complete_euclidean", "config_order": 3, "linkage": "complete", "k": 5, "silhouette": 0.55, "davies_bouldin": 0.8},
        ]
    )
    assert core.select_deployed_candidate(tie, "norm_based")["config_id"] == "complete_euclidean"


def test_deployed_selection_fallback_and_no_valid_error() -> None:
    fallback_df = _candidate_rows(
        [
            {"config_id": "ward_euclidean", "k": 4, "silhouette": 0.40, "gap_meaningful": False},
            {"config_id": "average_euclidean", "config_order": 1, "linkage": "average", "k": 6, "silhouette": 0.30, "gap_meaningful": False},
        ]
    )
    selected = core.select_deployed_candidate(fallback_df, "norm_based")
    assert selected["config_id"] == "ward_euclidean"
    assert selected["selection_fallback_used"] is True
    assert selected["supported_by_merge_heights"] is False

    invalid_df = fallback_df.copy()
    invalid_df["valid"] = False
    with pytest.raises(ValueError):
        core.select_deployed_candidate(invalid_df, "norm_based")


def test_nearest_centers_euclidean_mean_manhattan_median_and_ties() -> None:
    X_train = np.array(
        [[0.0, 0.0], [0.0, 10.0], [10.0, 0.0], [10.0, 10.0], [10.2, 10.0]],
        dtype=float,
    )
    labels = np.array([0, 0, 0, 1, 1])
    ids_e, centers_e = core.fit_cluster_centers(X_train, labels, "euclidean")
    ids_m, centers_m = core.fit_cluster_centers(X_train, labels, "manhattan")
    assert ids_e.tolist() == ids_m.tolist() == [0, 1]
    assert np.allclose(centers_e[0], X_train[:3].mean(axis=0))
    assert np.allclose(centers_e[1], X_train[3:].mean(axis=0))
    assert np.allclose(centers_m[0], np.median(X_train[:3], axis=0))
    assert np.allclose(centers_m[1], np.median(X_train[3:], axis=0))

    # Exact Euclidean tie goes to the lowest cluster label.
    target = np.array([[0.5, 0.5]])
    centers = np.array([[0.0, 0.0], [1.0, 1.0]])
    assigned = core.assign_nearest_centers(
        target, np.array([0, 1]), centers, "euclidean"
    )
    assert assigned.tolist() == [0]


@pytest.mark.skipif(
    not (MODEL_OUTPUT_DIR / "grid_search" / "grid_search_candidates.csv").exists(),
    reason="baseline + grid-search outputs have not been generated",
)
def test_grid_search_outputs_are_complete_and_consistent() -> None:
    grid_dir = MODEL_OUTPUT_DIR / "grid_search"
    candidates = pd.read_csv(grid_dir / "grid_search_candidates.csv")
    assert len(candidates) == 100
    assert set(candidates["weighting"]) == set(core.WEIGHTINGS)
    for weighting in core.WEIGHTINGS:
        sub = candidates.loc[candidates["weighting"] == weighting]
        assert len(sub) == 50
        assert sub["config_id"].nunique() == 5
        assert sorted(sub["k"].unique()) == core.K_VALUES
        assert int(sub["selected"].sum()) == 1
        selected = sub.loc[sub["selected"]].iloc[0]
        assert bool(selected["gap_meaningful"]) == bool(
            selected["supported_by_merge_heights"]
        )
        # Reapplying the selection rule must pick the same candidate.
        reselected = core.select_deployed_candidate(candidates, weighting)
        assert reselected["config_id"] == selected["config_id"]
        assert int(reselected["k"]) == int(selected["k"])
        # Each candidate's meaningful flag matches the top-3 threshold.
        config_count = sub["config_id"].nunique()
        thresholds = sub.groupby("config_id")["gap_top3_threshold"].nunique()
        assert (thresholds == 1).all()
        assert len(thresholds) == config_count
        assert (
            (sub["delta_k"] >= sub["gap_top3_threshold"] - 1e-12)
            == sub["gap_meaningful"]
        ).all()

    assert np.isfinite(candidates["silhouette"]).all()
    assert (candidates["silhouette"] <= 1.0 + 1e-9).all()
    assert (candidates["silhouette"] >= -1.0 - 1e-9).all()
    assert (candidates["min_cluster_share"] > 0).all()
    assert candidates["valid"].dtype == bool

    comparison = pd.read_csv(MODEL_OUTPUT_DIR / "comparison" / "baseline_vs_tuned.csv")
    assert len(comparison) == 4
    for weighting in core.WEIGHTINGS:
        sub = comparison.loc[comparison["weighting"] == weighting]
        assert set(sub["model_role"]) == {"baseline", "tuned"}
        baseline = sub.loc[sub["model_role"] == "baseline"].iloc[0]
        assert baseline["k"] == 8
        assert baseline["config_id"] == "ward_euclidean"
        assert baseline["linkage"] == "ward"
        assert baseline["metric"] == "euclidean"
        assert baseline["fit_time_seconds"] > 0
        assert baseline["refit_ari_tree_vs_sklearn"] == pytest.approx(1.0, abs=1e-6)
        tuned = sub.loc[sub["model_role"] == "tuned"].iloc[0]
        selected = candidates.loc[
            (candidates["weighting"] == weighting) & (candidates["selected"])
        ].iloc[0]
        assert tuned["config_id"] == selected["config_id"]
        assert int(tuned["k"]) == int(selected["k"])
        assert bool(tuned["supported_by_merge_heights"]) == bool(
            selected["gap_meaningful"]
        )

    baseline_dir = MODEL_OUTPUT_DIR / "baseline"
    baseline_metrics = pd.read_csv(baseline_dir / "baseline_metrics.csv")
    assert len(baseline_metrics) == 2
    assert set(baseline_metrics["weighting"]) == set(core.WEIGHTINGS)
    assert (baseline_metrics["config_id"] == core.BASELINE_CONFIG).all()
    assert (baseline_metrics["k"] == core.BASELINE_K).all()
    assert (baseline_metrics["fit_time_seconds"] > 0).all()
    assert baseline_metrics["refit_ari_tree_vs_sklearn"].tolist() == pytest.approx(
        [1.0, 1.0], abs=1e-6
    )
    assert (baseline_dir / "run.log").exists()
    baseline_meta = json.loads((baseline_dir / "run_metadata.json").read_text())
    assert baseline_meta["stage"] == "baseline"
    assert baseline_meta["spec_commit_sha"]
    for weighting in core.WEIGHTINGS:
        z_path = (
            MODEL_ARTIFACT_DIR
            / "linkage"
            / "baseline"
            / weighting
            / f"{core.BASELINE_CONFIG}_Z.npy"
        )
        assert z_path.exists()
        assert np.load(z_path).shape == (9_999, 4)

    tuned_metrics = pd.read_csv(grid_dir / "tuned_metrics.csv")
    assert len(tuned_metrics) == 2
    for weighting in core.WEIGHTINGS:
        selected = candidates.loc[
            (candidates["weighting"] == weighting) & (candidates["selected"])
        ].iloc[0]
        tuned_row = tuned_metrics.loc[tuned_metrics["weighting"] == weighting].iloc[0]
        assert tuned_row["config_id"] == selected["config_id"]
        assert int(tuned_row["k"]) == int(selected["k"])
        assert bool(tuned_row["supported_by_merge_heights"]) == bool(
            selected["gap_meaningful"]
        )
        assert tuned_row["fit_time_seconds"] > 0
        assert tuned_row["refit_ari_tree_vs_sklearn"] == pytest.approx(1.0, abs=1e-6)

    per_linkage = pd.read_csv(grid_dir / "per_linkage_best_valid.csv")
    assert len(per_linkage) == 6
    assert set(per_linkage["linkage"]) == {"ward", "average", "complete"}
    # Informational per-linkage best-valid may differ from the deployed model because
    # deployment also requires a meaningful merge-height gap. Every deployed model
    # must still appear as its linkage's best valid candidate when that candidate
    # matches the deployed config/k.
    for weighting in core.WEIGHTINGS:
        sub_link = per_linkage.loc[per_linkage["weighting"] == weighting]
        selected = candidates.loc[
            (candidates["weighting"] == weighting) & (candidates["selected"])
        ].iloc[0]
        for linkage in ["ward", "average", "complete"]:
            row = sub_link.loc[sub_link["linkage"] == linkage].iloc[0]
            if not bool(row["available"]):
                assert pd.isna(row["config_id"])
                assert not bool(row["is_deployed"])
                continue
            expected_deployed = (
                row["config_id"] == selected["config_id"]
                and int(row["k"]) == int(selected["k"])
            )
            assert bool(row["is_deployed"]) == expected_deployed

    tree_summary = pd.read_csv(grid_dir / "linkage_tree_summary.csv")
    assert len(tree_summary) == 10
    assert (tree_summary["tree_build_time_seconds"] > 0).all()
    for weighting in core.WEIGHTINGS:
        for cid in core.CONFIG_ORDER:
            z_path = MODEL_ARTIFACT_DIR / "linkage" / weighting / f"{cid}_Z.npy"
            assert z_path.exists()
            Z = np.load(z_path)
            assert Z.shape == (9_999, 4)

    selection = json.loads((grid_dir / "grid_search_selection.json").read_text())
    assert selection["method"] == "grid_search"
    assert selection["uses_labels_or_outcome_columns"] is False
    assert selection["search_space"]["candidates_per_weighting"] == 50
    for weighting in core.WEIGHTINGS:
        assert "supported_by_merge_heights" in selection["per_weighting"][weighting]
        assert "selection_fallback_used" in selection["per_weighting"][weighting]

    metadata = json.loads((MODEL_OUTPUT_DIR / "run_metadata.json").read_text())
    env = metadata["environment"]
    for lib in ["scipy", "scikit_learn", "numpy"]:
        assert lib in env
    assert metadata["candidate_count"] == 100
    assert metadata["spec_commit_sha"]
    assert "baseline" in metadata["stages"]
    assert "grid_search" in metadata["stages"]
    assert (MODEL_OUTPUT_DIR / "run.log").exists()

    baseline_log = (baseline_dir / "run.log").read_text()
    tuned_log = (grid_dir / "run.log").read_text()
    for log_text in (baseline_log, tuned_log):
        assert "freed" in log_text.lower()
        assert "garbage collection" in log_text.lower()
    grid_meta = json.loads((grid_dir / "run_metadata.json").read_text())
    assert grid_meta["stage"] == "grid_search"
    assert grid_meta["method"] == "grid_search"
    assert grid_meta["candidate_count"] == 100


@pytest.mark.skipif(
    not (MODEL_OUTPUT_DIR / "grid_search" / "tuned_metrics.csv").exists(),
    reason="baseline + grid-search outputs have not been generated",
)
def test_pipeline_combine_only_uses_separate_stage_outputs(tmp_path: Path) -> None:
    import shutil

    (tmp_path / "baseline").mkdir()
    (tmp_path / "grid_search").mkdir()
    shutil.copy2(
        MODEL_OUTPUT_DIR / "baseline" / "baseline_metrics.csv",
        tmp_path / "baseline" / "baseline_metrics.csv",
    )
    for name in [
        "tuned_metrics.csv",
        "grid_search_candidates.csv",
        "grid_search_selection.json",
    ]:
        shutil.copy2(
            MODEL_OUTPUT_DIR / "grid_search" / name, tmp_path / "grid_search" / name
        )

    result = pipeline.run_pipeline(
        output_dir=tmp_path,
        artifact_dir=MODEL_ARTIFACT_DIR,
        combine_only=True,
    )
    comparison = pd.read_csv(tmp_path / "comparison" / "baseline_vs_tuned.csv")
    assert len(comparison) == 4
    assert result["metadata"]["mode"] == "combine_only"
    assert (tmp_path / "run_metadata.json").exists()
    assert (tmp_path / "run.log").exists()
