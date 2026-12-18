"""Tests for downstream agglomerative rules and final output schemas."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.clustering import agglomerative_core as core
from src.clustering import agglomerative_pipeline as pipeline

MODEL_OUTPUT_DIR = Path("outputs/Clustering/agglomerative")
MODEL_ARTIFACT_DIR = Path("artifacts/clustering/agglomerative")
FINAL_DIR = MODEL_OUTPUT_DIR / "final"


def test_block_diagnostics_cover_blocks_and_contributions_sum_to_one() -> None:
    X = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.1, 0.0, 1.0],
            [0.0, 0.1, 1.0],
            [10.0, 10.0, 0.0],
            [10.1, 10.0, 0.0],
            [10.0, 10.1, 0.0],
        ],
        dtype=float,
    )
    labels = np.array([0, 0, 0, 1, 1, 1])
    columns = ["a", "b", "c"]
    blocks = [
        {"name": "block_a", "type": "numeric", "columns": ["a"]},
        {"name": "block_bc", "type": "numeric", "columns": ["b", "c"]},
    ]
    diag = core.compute_block_diagnostics(X, labels, columns, blocks)
    assert list(diag["block"]) == ["block_a", "block_bc"]
    assert diag["contribution"].sum() == pytest.approx(1.0)
    assert (diag["eta2"] >= 0).all() and (diag["eta2"] <= 1).all()

    with pytest.raises(ValueError):
        core.compute_block_diagnostics(
            X, labels, columns, [{"name": "missing", "columns": ["a"]}]
        )


def test_adr_dominance_rule_boundaries() -> None:
    at_boundary = core.adr_dominance_rule(0.30, 0.599999)
    assert at_boundary["condition_1_contribution_ge_threshold"] is True
    assert at_boundary["condition_2_ari_lt_threshold"] is True
    assert at_boundary["both_conditions_hold"] is True

    low_contribution = core.adr_dominance_rule(0.299999, 0.0)
    assert low_contribution["condition_1_contribution_ge_threshold"] is False
    assert low_contribution["both_conditions_hold"] is False

    high_ari = core.adr_dominance_rule(0.30, 0.60)
    assert high_ari["condition_2_ari_lt_threshold"] is False
    assert high_ari["both_conditions_hold"] is False

    neither = core.adr_dominance_rule(0.0, 0.9)
    assert neither["both_conditions_hold"] is False


def _stability_rows(
    *,
    norm_tuned: tuple[float, float],
    var_tuned: tuple[float, float],
    norm_anchor: tuple[float, float],
    var_anchor: tuple[float, float],
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "weighting": "norm_based",
                "model_role": "tuned",
                "full_mean": norm_tuned[0],
                "corrected_macro_mean": norm_tuned[1],
            },
            {
                "weighting": "variance_matched",
                "model_role": "tuned",
                "full_mean": var_tuned[0],
                "corrected_macro_mean": var_tuned[1],
            },
            {
                "weighting": "norm_based",
                "model_role": "anchor",
                "full_mean": norm_anchor[0],
                "corrected_macro_mean": norm_anchor[1],
            },
            {
                "weighting": "variance_matched",
                "model_role": "anchor",
                "full_mean": var_anchor[0],
                "corrected_macro_mean": var_anchor[1],
            },
        ]
    )


def _interp(passes_norm: bool, passes_var: bool) -> dict:
    return {
        "norm_based": {
            "passes": passes_norm,
            "failing_clusters": 0 if passes_norm else 2,
            "failing_checks": 0 if passes_norm else 3,
        },
        "variance_matched": {
            "passes": passes_var,
            "failing_clusters": 0 if passes_var else 2,
            "failing_checks": 0 if passes_var else 3,
        },
    }


def test_weighting_decision_conflict_invokes_interpretability_tie_default() -> None:
    stability = _stability_rows(
        norm_tuned=(0.72, 0.72),
        var_tuned=(0.44, 0.44),
        norm_anchor=(0.63, 0.63),
        var_anchor=(0.71, 0.71),
    )
    decision = core.decide_weighting(stability, _interp(True, True))
    assert decision["stability_winner"] is None
    assert decision["interpretability"]["invoked"] is True
    assert decision["decision_path"] == "interpretability_invoked"
    assert decision["invocation_reasons"] == ["stability_comparisons_conflict"]
    assert decision["selected_weighting"] == "variance_matched"
    assert decision["final_tie_default_used"] is True


def test_weighting_decision_stability_winner_passes_without_invocation() -> None:
    stability = _stability_rows(
        norm_tuned=(0.72, 0.72),
        var_tuned=(0.50, 0.50),
        norm_anchor=(0.70, 0.70),
        var_anchor=(0.50, 0.50),
    )
    decision = core.decide_weighting(stability, _interp(True, True))
    assert decision["stability_winner"] == "norm_based"
    assert decision["interpretability"]["invoked"] is False
    assert decision["decision_path"] == "stability_winner_passes_interpretability"
    assert decision["selected_weighting"] == "norm_based"


def test_weighting_decision_stability_winner_fails_uses_other_pass() -> None:
    stability = _stability_rows(
        norm_tuned=(0.72, 0.72),
        var_tuned=(0.50, 0.50),
        norm_anchor=(0.70, 0.70),
        var_anchor=(0.50, 0.50),
    )
    decision = core.decide_weighting(stability, _interp(False, True))
    assert decision["interpretability"]["invoked"] is True
    assert decision["interpretability"]["path"] == "exactly_one_weighting_passes"
    assert decision["selected_weighting"] == "variance_matched"


def test_stage_order_is_locked() -> None:
    assert pipeline.STAGE_ORDER == [
        "baseline",
        "grid_search",
        "ablations",
        "diagnostics",
        "stability",
        "final",
    ]


@pytest.mark.skipif(
    not (FINAL_DIR / "final_metrics.csv").exists(),
    reason="final outputs have not been generated",
)
def test_final_outputs_schema_and_report_additions() -> None:
    metrics = pd.read_csv(FINAL_DIR / "final_metrics.csv")
    assert len(metrics) == 1
    row = metrics.iloc[0]
    assert row["artifact_set"] == "with_adr"
    assert row["weighting"] == "variance_matched"
    assert row["config_id"] == "complete_manhattan"
    assert row["linkage"] == "complete"
    assert row["metric"] == "manhattan"
    assert int(row["k"]) == 4
    assert row["silhouette"] == pytest.approx(0.17741972528501648)
    assert bool(row["silhouette_is_metric_matched"]) is True
    assert bool(row["metric_matches_baseline"]) is False
    assert "not distance-identical" in str(row["metric_comparison_note"])
    assert int(row["n_fit_sample"]) == 10_000
    assert int(row["n_assigned_full"]) == 49_859
    assert bool(row["sample_valid"]) is True
    assert bool(row["full_valid"]) is True
    assert 0.0 <= float(row["tree_vs_nearest_ari"]) <= 1.0
    assert 0.0 <= float(row["tree_vs_nearest_matching_share"]) <= 1.0
    assert int(row["tree_vs_nearest_matching_rows"]) <= 10_000

    assignments = pd.read_csv(FINAL_DIR / "assignments.csv")
    assert len(assignments) == 49_859
    assert assignments["row_id"].nunique() == 49_859
    assert assignments["cluster"].nunique() == 4
    assert int(assignments["is_seed42_sample"].sum()) == 10_000
    assert assignments["tree_label"].notna().sum() == 10_000
    assert assignments["assignment_method"].str.contains("nearest_center").all()

    profiles = pd.read_csv(FINAL_DIR / "cluster_profiles.csv")
    assert set(profiles["row_type"]) == {"population", "cluster"}
    cluster_profiles = profiles.loc[profiles["row_type"] == "cluster"]
    assert len(cluster_profiles) == 4
    assert int(cluster_profiles["n_rows"].sum()) == 49_859
    assert cluster_profiles["share"].sum() == pytest.approx(1.0)
    assert "mean_ADR" in profiles.columns
    assert "top_Country" in profiles.columns

    posthoc = pd.read_csv(FINAL_DIR / "posthoc_outcome_summary.csv")
    assert posthoc["table_label"].str.startswith("POST-HOC DESCRIPTIVE ONLY").all()
    assert set(posthoc["row_type"]) == {"population", "cluster"}
    assert len(posthoc.loc[posthoc["row_type"] == "cluster"]) == 4
    assert posthoc["cancellation_rate"].between(0, 1).all()
    for _, posthoc_row in posthoc.iterrows():
        expected = int(round(posthoc_row["cancellation_rate"] * posthoc_row["n_rows"]))
        assert int(posthoc_row["canceled_count"]) == expected

    block_diag = pd.read_csv(FINAL_DIR / "block_diagnostics.csv")
    assert len(block_diag) == 12
    assert block_diag["contribution"].sum() == pytest.approx(1.0)
    assert (
        block_diag.loc[block_diag["block"] == "ADR", "contribution"].iloc[0]
        == pytest.approx(0.11796809470826863)
    )

    block_variance = pd.read_csv(FINAL_DIR / "block_variance_table.csv")
    assert len(block_variance) == 12
    assert np.allclose(
        block_variance["declared_block_variance"],
        block_variance["realized_variance_full_population"],
        atol=1e-6,
    )

    comparison = pd.read_csv(FINAL_DIR / "baseline_vs_tuned.csv")
    assert len(comparison) == 4
    selected_tuned = comparison.loc[
        (comparison["weighting"] == "variance_matched")
        & (comparison["model_role"] == "tuned")
    ].iloc[0]
    assert bool(selected_tuned["metric_matches_baseline"]) is False
    assert "not distance-identical" in str(selected_tuned["metric_comparison_note"])
    assert selected_tuned["delta_davies_bouldin_vs_baseline"] == pytest.approx(
        0.20187875991795856
    )

    per_linkage = pd.read_csv(FINAL_DIR / "per_linkage_best_valid.csv")
    baseline_rows = per_linkage.loc[per_linkage["row_role"] == "baseline"]
    assert len(baseline_rows) == 2
    assert (baseline_rows["k"] == 8).all()
    selected_baseline = baseline_rows.loc[
        baseline_rows["weighting"] == "variance_matched"
    ].iloc[0]
    selected_ward = per_linkage.loc[
        (per_linkage["weighting"] == "variance_matched")
        & (per_linkage["row_role"] == "per_linkage_best_valid")
        & (per_linkage["linkage"] == "ward")
    ].iloc[0]
    assert int(selected_ward["k"]) == 3
    assert selected_ward["silhouette"] > selected_baseline["silhouette"]
    assert "like-for-like" in str(selected_ward["like_for_like_note"])

    summary = json.loads((FINAL_DIR / "model_summary.json").read_text())
    assert summary["artifact_set"] == "with_adr"
    assert summary["selected_weighting"] == "variance_matched"
    assert summary["assignment_agreement"]["tree_vs_nearest_ari"] == pytest.approx(
        float(row["tree_vs_nearest_ari"])
    )
    for key in [
        "final_metrics",
        "assignments",
        "cluster_profiles",
        "posthoc_outcome_summary",
        "block_diagnostics",
        "block_variance_table",
        "baseline_vs_tuned",
        "per_linkage_best_valid",
        "dendrogram",
        "clusters_pca_2d",
        "run_notes",
    ]:
        assert Path(summary["outputs"][key]).exists()
    assert Path(summary["artifacts"]["tree_path"]).exists()

    notes = (FINAL_DIR / "run_notes.md").read_text(encoding="utf-8")
    for phrase in [
        "Adjusted Rand Index",
        "Davies-Bouldin",
        "norm_based",
        "k=7",
        "0.465",
        "0.283",
        "0.242",
        "at most 0.001",
        "low discriminating power",
        "POST-HOC DESCRIPTIVE ONLY",
        "not distance-identical",
    ]:
        assert phrase in notes
