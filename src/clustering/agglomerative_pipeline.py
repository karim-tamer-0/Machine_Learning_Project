"""Agglomerative checkpoint orchestrator: baseline + grid search + comparison.

The heavy lifting lives in two separate entrypoints that mirror the team's
per-algorithm baseline files:

- ``src/clustering/agglomerative_baseline.py`` runs the fixed Ward/Euclidean/k=8
  baseline per weighting.
- ``src/clustering/agglomerative_tuned.py`` runs the explicit grid search and
  selects the tuned configuration per weighting.

This module can run both stages and combine them, or combine existing stage
outputs without refitting (``--combine-only``). It writes the shared
``comparison/baseline_vs_tuned.csv`` table plus top-level run metadata/log.

Run from the project root:

    python -m src.clustering.agglomerative_pipeline
    python -m src.clustering.agglomerative_pipeline --combine-only
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.clustering import agglomerative_baseline as baseline_stage
from src.clustering import agglomerative_common as common
from src.clustering import agglomerative_core as core
from src.clustering import agglomerative_tuned as tuned_stage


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


def run_pipeline(
    output_dir: Path = common.MODEL_OUTPUT_DIR,
    artifact_dir: Path = common.MODEL_ARTIFACT_DIR,
    preprocessing_dir: Path = common.PREPROCESSING_OUTPUT_DIR,
    *,
    combine_only: bool = False,
) -> dict[str, Any]:
    """Run baseline + grid search stages (unless combine_only), then combine."""
    stage_timings: dict[str, float] = {}
    run_stages = not combine_only
    if run_stages:
        t0 = time.perf_counter()
        baseline_stage.run_baseline(
            output_dir=output_dir,
            artifact_dir=artifact_dir,
            preprocessing_dir=preprocessing_dir,
        )
        stage_timings["baseline_seconds"] = float(time.perf_counter() - t0)

        t0 = time.perf_counter()
        tuned_stage.run_grid_search(
            output_dir=output_dir,
            artifact_dir=artifact_dir,
            preprocessing_dir=preprocessing_dir,
        )
        stage_timings["grid_search_seconds"] = float(time.perf_counter() - t0)

    return combine_existing(
        output_dir=output_dir,
        artifact_dir=artifact_dir,
        preprocessing_dir=preprocessing_dir,
        run_stages=run_stages,
        stage_timings=stage_timings,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run or combine the agglomerative baseline and grid-search stages."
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
    args = parser.parse_args(argv)

    result = run_pipeline(
        output_dir=args.output_dir,
        artifact_dir=args.artifact_dir,
        preprocessing_dir=args.preprocessing_dir,
        combine_only=args.combine_only,
    )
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
    print("\nSelected deployed configuration per weighting:")
    for weighting, selected in result["metadata"]["selected_configs"].items():
        print(
            f"  {weighting}: {selected['config_id']} k={int(selected['k'])} "
            f"supported_by_merge_heights={selected['supported_by_merge_heights']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
