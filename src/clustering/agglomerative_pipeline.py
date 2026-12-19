"""Agglomerative pipeline orchestrator: baseline through final artifacts.

The heavy lifting lives in separate entrypoints that mirror the team's
per-algorithm baseline files:

- ``src/clustering/agglomerative_baseline.py`` runs the fixed Ward/Euclidean/k=8
  baseline per weighting.
- ``src/clustering/agglomerative_tuned.py`` runs the explicit grid search and
  selects the tuned configuration per weighting.
- ``src/clustering/agglomerative_ablations.py`` runs the representation ablations.
- ``src/clustering/agglomerative_diagnostics.py`` runs block diagnostics and the
  interpretability checklist.
- ``src/clustering/agglomerative_stability.py`` runs five-seed stability, the
  weighting decision and the ADR-dominance check.
- ``src/clustering/agglomerative_final.py`` writes the final artifact set.

This module can run selected stages or combine existing baseline/grid-search
outputs without refitting (``--combine-only``). It writes the shared
``comparison/baseline_vs_tuned.csv`` table plus top-level run metadata/log.

Run from the project root:

    python -m src.clustering.agglomerative_pipeline
    python -m src.clustering.agglomerative_pipeline --combine-only
    python -m src.clustering.agglomerative_pipeline --from-stage ablations
    python -m src.clustering.agglomerative_pipeline --only-stage final
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.clustering import agglomerative_ablations as ablations_stage
from src.clustering import agglomerative_baseline as baseline_stage
from src.clustering import agglomerative_common as common
from src.clustering import agglomerative_core as core
from src.clustering import agglomerative_diagnostics as diagnostics_stage
from src.clustering import agglomerative_final as final_stage
from src.clustering import agglomerative_stability as stability_stage
from src.clustering import agglomerative_tuned as tuned_stage

# Canonical stage order used by --from-stage and --only-stage. Downstream stages read the
# saved baseline/grid-search outputs instead of refitting them, so order matters.
STAGE_ORDER = [
    "baseline",
    "grid_search",
    "ablations",
    "diagnostics",
    "stability",
    "final",
]


def _display_path(path: Path) -> str:
    try:
        return Path(path).relative_to(common.PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def build_comparison_table(
    baseline_df: pd.DataFrame, tuned_df: pd.DataFrame
) -> pd.DataFrame:
    """Combine baseline and tuned rows into the locked 2-rows-per-weighting table."""
    rows: list[dict[str, Any]] = []
    for weighting in core.WEIGHTINGS:
        base = baseline_df.loc[baseline_df["weighting"] == weighting]
        tuned = tuned_df.loc[tuned_df["weighting"] == weighting]
        if len(base) != 1:
            raise ValueError(
                f"Expected exactly one baseline row for {weighting}, got {len(base)}"
            )
        if len(tuned) != 1:
            raise ValueError(
                f"Expected exactly one tuned row for {weighting}, got {len(tuned)}"
            )
        b = base.iloc[0]
        t = tuned.iloc[0]
        # Rows preserve the locked weighting order, baseline then tuned. The fixed baseline has
        # no selection-merge support flag, hence None for supported_by_merge_heights.
        rows.append(
            {
                "weighting": weighting,
                "model_role": "baseline",
                "config_id": b["config_id"],
                "linkage": b["linkage"],
                "metric": b["metric"],
                "k": int(b["k"]),
                "silhouette": float(b["silhouette"]),
                "davies_bouldin": float(b["davies_bouldin"]),
                "calinski_harabasz": float(b["calinski_harabasz"]),
                "min_cluster_share": float(b["min_cluster_share"]),
                "fit_time_seconds": float(b["fit_time_seconds"]),
                "valid": bool(b["valid"]),
                "refit_ari_tree_vs_sklearn": float(b["refit_ari_tree_vs_sklearn"]),
                "gap_meaningful": bool(b["gap_meaningful"]),
                "supported_by_merge_heights": None,
            }
        )
        rows.append(
            {
                "weighting": weighting,
                "model_role": "tuned",
                "config_id": t["config_id"],
                "linkage": t["linkage"],
                "metric": t["metric"],
                "k": int(t["k"]),
                "silhouette": float(t["silhouette"]),
                "davies_bouldin": float(t["davies_bouldin"]),
                "calinski_harabasz": float(t["calinski_harabasz"]),
                "min_cluster_share": float(t["min_cluster_share"]),
                "fit_time_seconds": float(t["fit_time_seconds"]),
                "valid": bool(t["valid"]),
                "refit_ari_tree_vs_sklearn": float(t["refit_ari_tree_vs_sklearn"]),
                "gap_meaningful": bool(t["gap_meaningful"]),
                "supported_by_merge_heights": bool(t["supported_by_merge_heights"]),
            }
        )
    return pd.DataFrame(rows)


def combine_existing(
    output_dir: Path = common.MODEL_OUTPUT_DIR,
    artifact_dir: Path = common.MODEL_ARTIFACT_DIR,
    preprocessing_dir: Path = common.PREPROCESSING_OUTPUT_DIR,
    *,
    run_stages: bool,
    stage_timings: dict[str, float] | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    artifact_dir = Path(artifact_dir)
    preprocessing_dir = Path(preprocessing_dir)

    # --- Phase 1: Set up output directories, logging and provenance metadata ---
    started_utc = common.utc_now()
    stage_start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = common.setup_logger(
        output_dir / "run.log", logger_name="agglomerative.pipeline"
    )
    versions = common.environment_versions()
    spec_sha = common.spec_commit_sha()
    head_sha = common.git_value(["rev-parse", "HEAD"])

    preproc_meta_path = preprocessing_dir / "preprocessing_metadata.json"
    metadata = common.load_preprocessing_metadata(preprocessing_dir)
    preproc_meta_sha = common.sha256_file(preproc_meta_path)

    logger.info(
        "Agglomerative checkpoint orchestrator (%s)",
        "full run" if run_stages else "combine-only",
    )
    logger.info("Environment: %s", json.dumps(versions, sort_keys=True))
    logger.info("Spec commit SHA: %s", spec_sha)
    logger.info("Loaded preprocessing metadata sha256=%s", preproc_meta_sha)

    baseline_dir = output_dir / "baseline"
    grid_dir = output_dir / "grid_search"
    comparison_dir = output_dir / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    # --- Phase 2: Read saved stage outputs and build the combined comparison table ---
    # Combine-only path: read the already-saved baseline and grid-search tables and write the
    # shared comparison table/run metadata. No expensive model fit occurs here.
    baseline_df = pd.read_csv(baseline_dir / "baseline_metrics.csv")
    tuned_df = pd.read_csv(grid_dir / "tuned_metrics.csv")
    candidates_df = pd.read_csv(grid_dir / "grid_search_candidates.csv")
    selection_payload = json.loads(
        (grid_dir / "grid_search_selection.json").read_text(encoding="utf-8")
    )

    comparison_df = build_comparison_table(baseline_df, tuned_df)
    comparison_df.to_csv(comparison_dir / "baseline_vs_tuned.csv", index=False)
    logger.info(
        "Wrote baseline-vs-tuned comparison table (%d rows) to %s",
        len(comparison_df),
        comparison_dir / "baseline_vs_tuned.csv",
    )

    # --- Phase 3: Summarize deployed selections and write top-level run metadata ---
    selected_configs = {
        w: {
            "config_id": selection_payload["per_weighting"][w]["config_id"],
            "k": int(selection_payload["per_weighting"][w]["k"]),
            "supported_by_merge_heights": bool(
                selection_payload["per_weighting"][w]["supported_by_merge_heights"]
            ),
            "selection_fallback_used": bool(
                selection_payload["per_weighting"][w]["selection_fallback_used"]
            ),
        }
        for w in core.WEIGHTINGS
    }

    elapsed = float(time.perf_counter() - stage_start)
    finished_utc = common.utc_now()
    run_metadata: dict[str, Any] = {
        "stage": "baseline_and_grid_search",
        "method": "grid_search",
        "mode": "full_run" if run_stages else "combine_only",
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "stage_elapsed_seconds": elapsed,
        "stage_timings_seconds": stage_timings or {},
        "spec_commit_sha": spec_sha,
        "git_head_sha": head_sha,
        "environment": versions,
        "preprocessing": {
            "metadata_path": preproc_meta_path.relative_to(common.PROJECT_ROOT).as_posix(),
            "metadata_sha256": preproc_meta_sha,
            "input_sha256": metadata.get("input", {}).get("sha256"),
            "final_rows": metadata.get("input", {}).get("final_rows"),
        },
        "sample": {
            "size": core.SAMPLE_SIZE,
            "primary_seed": core.PRIMARY_SEED,
            "stability_seeds": core.STABILITY_SEEDS,
        },
        "candidate_count": int(len(candidates_df)),
        "selected_configs": selected_configs,
        "memory_management": (
            "Square 10,000x10,000 float64 precomputed distance matrix (~800 MB) needed "
            "for silhouette_score; condensed vector (~400 MB) present during conversion; "
            "expected peak ~0.8-1.2 GB. Each weighting/metric matrix is freed with "
            "garbage collection before the next one is built; see baseline/run.log and "
            "grid_search/run.log."
        ),
        "stages": {
            "baseline": {
                "module": "src.clustering.agglomerative_baseline",
                "outputs_dir": _display_path(baseline_dir),
                "run_log": _display_path(baseline_dir / "run.log"),
                "run_metadata": _display_path(baseline_dir / "run_metadata.json"),
            },
            "grid_search": {
                "module": "src.clustering.agglomerative_tuned",
                "outputs_dir": _display_path(grid_dir),
                "run_log": _display_path(grid_dir / "run.log"),
                "run_metadata": _display_path(grid_dir / "run_metadata.json"),
            },
        },
        "outputs": {
            "baseline_dir": _display_path(baseline_dir),
            "grid_search_dir": _display_path(grid_dir),
            "comparison_dir": _display_path(comparison_dir),
            "baseline_vs_tuned": _display_path(comparison_dir / "baseline_vs_tuned.csv"),
            "run_log": _display_path(output_dir / "run.log"),
        },
        "artifacts": {
            "linkage_dir": _display_path(artifact_dir / "linkage"),
            "baseline_linkage_dir": _display_path(artifact_dir / "linkage" / "baseline"),
        },
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(common.json_safe(run_metadata), indent=2), encoding="utf-8"
    )
    logger.info(
        "Checkpoint artifacts combined in %.2f s; outputs under %s", elapsed, output_dir
    )

    return {
        "baseline": baseline_df,
        "tuned": tuned_df,
        "comparison": comparison_df,
        "candidates": candidates_df,
        "selection": selection_payload,
        "metadata": run_metadata,
    }


def _baseline_grid_outputs_exist(output_dir: Path) -> bool:
    return (output_dir / "baseline" / "baseline_metrics.csv").exists() and (
        output_dir / "grid_search" / "tuned_metrics.csv"
    ).exists()


def _write_full_run_metadata(
    output_dir: Path,
    combined: dict[str, Any],
    *,
    stages_run: list[str],
    stage_timings: dict[str, float],
    stage_results: dict[str, Any],
    total_elapsed: float,
) -> dict[str, Any]:
    """Update the top-level metadata/log with all stages that ran."""
    # Preserve fields from the combine step, then merge stage results so the top-level metadata
    # always describes the latest full run even when only a suffix of stages was executed.
    metadata_path = output_dir / "run_metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        metadata = dict(combined.get("metadata", {}))

    metadata["stage"] = "full_pipeline" if len(stages_run) > 1 else f"{stages_run[0]}_stage"
    metadata["mode"] = "full_run"
    metadata["stages_run"] = list(stages_run)
    metadata["finished_utc"] = common.utc_now()
    metadata["stage_elapsed_seconds"] = float(total_elapsed)
    timings = dict(metadata.get("stage_timings_seconds") or {})
    timings.update({k: float(v) for k, v in stage_timings.items()})
    metadata["stage_timings_seconds"] = timings

    # Record each executed stage's module, outputs directory, log and metadata paths.
    stages = dict(metadata.get("stages") or {})
    if "baseline" in stage_results:
        stages["baseline"] = {
            "module": "src.clustering.agglomerative_baseline",
            "outputs_dir": _display_path(output_dir / "baseline"),
            "run_log": _display_path(output_dir / "baseline" / "run.log"),
            "run_metadata": _display_path(output_dir / "baseline" / "run_metadata.json"),
        }
    if "grid_search" in stage_results:
        stages["grid_search"] = {
            "module": "src.clustering.agglomerative_tuned",
            "outputs_dir": _display_path(output_dir / "grid_search"),
            "run_log": _display_path(output_dir / "grid_search" / "run.log"),
            "run_metadata": _display_path(output_dir / "grid_search" / "run_metadata.json"),
        }
    if "ablations" in stage_results:
        stages["ablations"] = {
            "module": "src.clustering.agglomerative_ablations",
            "outputs_dir": _display_path(output_dir / "ablations"),
            "run_log": _display_path(output_dir / "ablations" / "run.log"),
            "run_metadata": _display_path(output_dir / "ablations" / "run_metadata.json"),
            "outputs": {
                "ablation_results": _display_path(
                    output_dir / "ablations" / "ablation_results.csv"
                )
            },
        }
    if "diagnostics" in stage_results:
        stages["diagnostics"] = {
            "module": "src.clustering.agglomerative_diagnostics",
            "outputs_dir": _display_path(output_dir / "block_diagnostics"),
            "run_log": _display_path(output_dir / "interpretability" / "run.log"),
            "run_metadata": _display_path(
                output_dir / "interpretability" / "run_metadata.json"
            ),
            "outputs": {
                "block_diagnostics": _display_path(
                    output_dir / "block_diagnostics" / "block_diagnostics.csv"
                ),
                "interpretability_checks": _display_path(
                    output_dir / "interpretability" / "interpretability_checks.csv"
                ),
                "interpretability_summary": _display_path(
                    output_dir / "interpretability" / "interpretability_summary.json"
                ),
            },
        }
    if "stability" in stage_results:
        stages["stability"] = {
            "module": "src.clustering.agglomerative_stability",
            "outputs_dir": _display_path(output_dir / "weighting"),
            "run_log": _display_path(output_dir / "weighting" / "run.log"),
            "run_metadata": _display_path(output_dir / "weighting" / "run_metadata.json"),
            "outputs": {
                "stability_summary": _display_path(
                    output_dir / "weighting" / "stability_summary.csv"
                ),
                "weighting_decision": _display_path(
                    output_dir / "weighting" / "weighting_decision.json"
                ),
                "adr_check": _display_path(
                    output_dir / "adr_dominance" / "adr_check.json"
                ),
            },
        }
    if "final" in stage_results:
        # The final stage updates the artifact-set choice (with_adr vs final_no_adr); surface
        # its summary both in the stage record and as top-level convenience fields.
        final_result = stage_results["final"]
        final_summary = final_result.get("summary", {})
        final_dir = final_summary.get("outputs", {}).get("final_dir", "")
        stages["final"] = {
            "module": "src.clustering.agglomerative_final",
            "outputs_dir": final_dir,
            "run_log": final_summary.get("outputs", {}).get("run_log"),
            "run_metadata": final_summary.get("outputs", {}).get("run_metadata"),
            "artifact_set": final_summary.get("artifact_set"),
            "selected_weighting": final_summary.get("selected_weighting"),
        }
    metadata["stages"] = stages

    # Merge stage output locations (and the final summary paths) into top-level metadata.
    outputs = dict(metadata.get("outputs") or {})
    outputs.update(
        {
            "ablations_dir": _display_path(output_dir / "ablations"),
            "block_diagnostics_dir": _display_path(output_dir / "block_diagnostics"),
            "interpretability_dir": _display_path(output_dir / "interpretability"),
            "weighting_dir": _display_path(output_dir / "weighting"),
            "adr_dominance_dir": _display_path(output_dir / "adr_dominance"),
            "figures_dir": _display_path(output_dir / "figures"),
        }
    )
    if "final" in stage_results:
        final_summary = stage_results["final"].get("summary", {})
        outputs["final_dir"] = final_summary.get("outputs", {}).get("final_dir")
        outputs["final_metrics"] = final_summary.get("outputs", {}).get(
            "final_metrics"
        )
        outputs["run_notes"] = final_summary.get("outputs", {}).get("run_notes")
    metadata["outputs"] = outputs

    if "stability" in stage_results:
        decision = stage_results["stability"]["decision"]
        adr = stage_results["stability"]["adr_check"]
        metadata["weighting_decision"] = {
            "selected_weighting": decision["selected_weighting"],
            "decision_path": decision["decision_path"],
            "invocation_reasons": decision["invocation_reasons"],
            "interpretability_invoked": decision["interpretability"]["invoked"],
            "final_tie_default_used": decision["final_tie_default_used"],
        }
        metadata["adr_check"] = {
            "adr_rule_triggered": adr["adr_rule_triggered"],
            "final_artifact_set": adr["final_artifact_set"],
            "selected_weighting": adr["selected_weighting"],
        }
    if "final" in stage_results:
        final_summary = stage_results["final"].get("summary", {})
        metadata["final_artifact_set"] = final_summary.get("artifact_set")
        metadata["selected_weighting"] = final_summary.get("selected_weighting")
        metadata["final_config"] = final_summary.get("config")
        if "weighting_decision" not in metadata:
            metadata["weighting_decision"] = final_summary.get("weighting_decision")
        if "adr_check" not in metadata:
            metadata["adr_check"] = final_summary.get("adr_check")
    elif "weighting_decision" not in metadata:
        decision_path = output_dir / "weighting" / "weighting_decision.json"
        adr_path = output_dir / "adr_dominance" / "adr_check.json"
        if decision_path.exists():
            metadata["weighting_decision"] = json.loads(
                decision_path.read_text(encoding="utf-8")
            )
        if adr_path.exists():
            metadata["adr_check"] = json.loads(adr_path.read_text(encoding="utf-8"))

    # Persist the merged metadata and return it to the caller.
    metadata_path.write_text(
        json.dumps(common.json_safe(metadata), indent=2), encoding="utf-8"
    )
    return metadata


def run_pipeline(
    output_dir: Path = common.MODEL_OUTPUT_DIR,
    artifact_dir: Path = common.MODEL_ARTIFACT_DIR,
    preprocessing_dir: Path = common.PREPROCESSING_OUTPUT_DIR,
    *,
    combine_only: bool = False,
    from_stage: str = "baseline",
    only_stage: str | None = None,
) -> dict[str, Any]:
    """Run selected stages (unless combine_only), then combine and record them."""
    output_dir = Path(output_dir)
    artifact_dir = Path(artifact_dir)
    preprocessing_dir = Path(preprocessing_dir)
    # --- Phase 1: Validate options, resolve the stage list and check prerequisites ---
    # Validate stage names before touching outputs. --only-stage runs one stage; otherwise
    # --from-stage runs that stage and every later stage in STAGE_ORDER.
    if only_stage is not None and only_stage not in STAGE_ORDER:
        raise ValueError(
            f"Unknown stage {only_stage!r}; choose from {STAGE_ORDER}"
        )
    if from_stage not in STAGE_ORDER:
        raise ValueError(
            f"Unknown stage {from_stage!r}; choose from {STAGE_ORDER}"
        )

    if combine_only:
        return combine_existing(
            output_dir=output_dir,
            artifact_dir=artifact_dir,
            preprocessing_dir=preprocessing_dir,
            run_stages=False,
        )

    if only_stage is not None:
        stages_run = [only_stage]
    else:
        stages_run = STAGE_ORDER[STAGE_ORDER.index(from_stage) :]

    # Downstream stages reuse the baseline/grid trees and selection; fail early with a clear
    # message instead of letting a later stage fail halfway through on a missing CSV.
    if any(stage in stages_run for stage in ["ablations", "diagnostics", "stability", "final"]):
        if not _baseline_grid_outputs_exist(output_dir):
            raise FileNotFoundError(
                "Downstream stages require existing baseline and grid-search outputs; "
                "run those stages first or use --from-stage baseline."
            )

    pipeline_start = time.perf_counter()
    stage_timings: dict[str, float] = {}
    stage_results: dict[str, Any] = {}

    # --- Phase 2: Run model-building stages in locked order (baseline, then grid search) ---
    if "baseline" in stages_run:
        t0 = time.perf_counter()
        stage_results["baseline"] = baseline_stage.run_baseline(
            output_dir=output_dir,
            artifact_dir=artifact_dir,
            preprocessing_dir=preprocessing_dir,
        )
        stage_timings["baseline_seconds"] = float(time.perf_counter() - t0)

    if "grid_search" in stages_run:
        t0 = time.perf_counter()
        stage_results["grid_search"] = tuned_stage.run_grid_search(
            output_dir=output_dir,
            artifact_dir=artifact_dir,
            preprocessing_dir=preprocessing_dir,
        )
        stage_timings["grid_search_seconds"] = float(time.perf_counter() - t0)

    # --- Phase 3: Combine baseline/grid outputs and run downstream analysis stages ---
    # Each stage records its own outputs/logs; the pipeline only times calls and then writes
    # the combined comparison/top-level metadata after selected stages finish.
    combined: dict[str, Any] = {}
    if _baseline_grid_outputs_exist(output_dir):
        combined = combine_existing(
            output_dir=output_dir,
            artifact_dir=artifact_dir,
            preprocessing_dir=preprocessing_dir,
            run_stages=True,
            stage_timings=stage_timings,
        )

    if "ablations" in stages_run:
        t0 = time.perf_counter()
        stage_results["ablations"] = ablations_stage.run_ablations(
            output_dir=output_dir,
            artifact_dir=artifact_dir,
            preprocessing_dir=preprocessing_dir,
        )
        stage_timings["ablations_seconds"] = float(time.perf_counter() - t0)

    if "diagnostics" in stages_run:
        t0 = time.perf_counter()
        stage_results["diagnostics"] = diagnostics_stage.run_diagnostics(
            output_dir=output_dir,
            artifact_dir=artifact_dir,
            preprocessing_dir=preprocessing_dir,
        )
        stage_timings["diagnostics_seconds"] = float(time.perf_counter() - t0)

    if "stability" in stages_run:
        t0 = time.perf_counter()
        stage_results["stability"] = stability_stage.run_stability(
            output_dir=output_dir,
            artifact_dir=artifact_dir,
            preprocessing_dir=preprocessing_dir,
        )
        stage_timings["stability_seconds"] = float(time.perf_counter() - t0)

    if "final" in stages_run:
        t0 = time.perf_counter()
        stage_results["final"] = final_stage.run_final(
            output_dir=output_dir,
            artifact_dir=artifact_dir,
            preprocessing_dir=preprocessing_dir,
        )
        stage_timings["final_seconds"] = float(time.perf_counter() - t0)

    # --- Phase 4: Write full-run metadata, log the run and return the combined results ---
    total_elapsed = float(time.perf_counter() - pipeline_start)
    metadata = _write_full_run_metadata(
        output_dir,
        combined,
        stages_run=stages_run,
        stage_timings=stage_timings,
        stage_results=stage_results,
        total_elapsed=total_elapsed,
    )

    logger = common.setup_logger(
        output_dir / "run.log", logger_name="agglomerative.pipeline", mode="a"
    )
    logger.info(
        "Pipeline stages run: %s; total %.2f s; timings=%s",
        stages_run,
        total_elapsed,
        json.dumps(stage_timings, sort_keys=True),
    )
    if "final" in stage_results:
        final_summary = stage_results["final"]["summary"]
        logger.info(
            "Final artifact set: %s; selected weighting: %s; final metrics: %s",
            final_summary["artifact_set"],
            final_summary["selected_weighting"],
            json.dumps(final_summary["metrics"], sort_keys=True),
        )

    # Start from the combined comparison result and attach whichever later stage results
    # exist; this keeps callers and CLI printing consistent for partial and full runs.
    result: dict[str, Any] = dict(combined)
    result["stage_results"] = stage_results
    for key in ["ablations", "diagnostics", "stability", "final"]:
        if key in stage_results:
            result[key] = stage_results[key]
    if "baseline" in stage_results and "baseline" not in result:
        result["baseline"] = stage_results["baseline"]["baseline"]
    if "grid_search" in stage_results and "grid_search" not in result:
        result["grid_search"] = stage_results["grid_search"]
    result["metadata"] = metadata
    result["stages_run"] = stages_run
    result["stage_timings_seconds"] = stage_timings
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run or combine the agglomerative pipeline stages."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=common.MODEL_OUTPUT_DIR, help="Model output root."
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=common.MODEL_ARTIFACT_DIR,
        help="Model artifact root.",
    )
    parser.add_argument(
        "--preprocessing-dir",
        type=Path,
        default=common.PREPROCESSING_OUTPUT_DIR,
        help="Preprocessing output directory.",
    )
    parser.add_argument(
        "--combine-only",
        action="store_true",
        help="Skip fitting; combine existing baseline and grid-search stage outputs.",
    )
    parser.add_argument(
        "--from-stage",
        choices=STAGE_ORDER,
        default="baseline",
        help="Run this stage and all later stages (default: baseline).",
    )
    parser.add_argument(
        "--only-stage",
        choices=STAGE_ORDER,
        default=None,
        help="Run only this stage; overrides --from-stage.",
    )
    args = parser.parse_args(argv)

    result = run_pipeline(
        output_dir=args.output_dir,
        artifact_dir=args.artifact_dir,
        preprocessing_dir=args.preprocessing_dir,
        combine_only=args.combine_only,
        from_stage=args.from_stage,
        only_stage=args.only_stage,
    )
    if "comparison" in result:
        print("\nBaseline vs tuned comparison (seed-42 Main):")
        cols = [
            "weighting",
            "model_role",
            "config_id",
            "k",
            "silhouette",
            "davies_bouldin",
            "calinski_harabasz",
            "min_cluster_share",
            "fit_time_seconds",
            "valid",
        ]
        print(result["comparison"][cols].to_string(index=False))
    if "selection" in result:
        print("\nSelected deployed configuration per weighting:")
        for weighting, selected in result["selection"]["per_weighting"].items():
            print(
                f"  {weighting}: {selected['config_id']} k={int(selected['k'])} "
                f"supported_by_merge_heights={selected['supported_by_merge_heights']}"
            )
    if "final" in result:
        summary = result["final"]["summary"]
        print(
            f"\nFinal artifact set: {summary['artifact_set']}; "
            f"selected weighting: {summary['selected_weighting']}; "
            f"config: {summary['config']['config_id']} k={summary['config']['k']}"
        )
        print(f"Final outputs: {summary['outputs']['final_dir']}")
    print(f"\nStages run: {result.get('stages_run', [])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

