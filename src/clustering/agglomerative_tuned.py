"""Agglomerative grid-search / tuned-model entrypoint.

Runs the explicit grid search (5 linkage/metric configurations x k=3..12 per
weighting) on the seed-42 Main sample, applies the locked deployed-model
selection rule from ``agglomerative_core``, and writes the candidate audit,
linkage trees, and tuned configuration metrics. Baseline evaluation lives in
``agglomerative_baseline``; the combined comparison table is produced by
``agglomerative_pipeline``.

Run from the project root:

    python -m src.clustering.agglomerative_tuned
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from src.clustering import agglomerative_common as common
from src.clustering import agglomerative_core as core


def run_grid_search(
    output_dir: Path = common.MODEL_OUTPUT_DIR,
    artifact_dir: Path = common.MODEL_ARTIFACT_DIR,
    preprocessing_dir: Path = common.PREPROCESSING_OUTPUT_DIR,
) -> dict[str, Any]:
    """Run the locked grid search and select the deployed tuned config per weighting."""
    output_dir = Path(output_dir)
    artifact_dir = Path(artifact_dir)
    preprocessing_dir = Path(preprocessing_dir)

    # --- Phase 1: Set up output paths, logging and provenance metadata ---
    started_utc = common.utc_now()
    stage_start = time.perf_counter()
    grid_dir = output_dir / "grid_search"
    grid_dir.mkdir(parents=True, exist_ok=True)
    linkage_dir = artifact_dir / "linkage"
    linkage_dir.mkdir(parents=True, exist_ok=True)

    logger = common.setup_logger(
        grid_dir / "run.log", logger_name="agglomerative.tuned"
    )
    versions = common.environment_versions()
    spec_sha = common.spec_commit_sha()
    head_sha = common.git_value(["rev-parse", "HEAD"])

    logger.info("Agglomerative grid search started (method=grid_search)")
    logger.info("Environment: %s", json.dumps(versions, sort_keys=True))
    logger.info("Spec commit SHA: %s", spec_sha)
    logger.info("Library versions recorded in output metadata")

    preproc_meta_path = preprocessing_dir / "preprocessing_metadata.json"
    metadata = common.load_preprocessing_metadata(preprocessing_dir)
    preproc_meta_sha = common.sha256_file(preproc_meta_path)
    logger.info("Loaded preprocessing metadata sha256=%s", preproc_meta_sha)

    # --- Phase 2: Build trees, k cuts and merge-gap diagnostics for every configuration ---
    candidates: list[dict[str, Any]] = []
    tree_summary: list[dict[str, Any]] = []
    sample_X: dict[str, np.ndarray] = {}

    for weighting in core.WEIGHTINGS:
        row_ids, X = common.load_sample_matrix(
            preprocessing_dir, metadata, weighting=weighting, representation="main"
        )
        sample_X[weighting] = X
        n = X.shape[0]
        logger.info(
            "Weighting %s: loaded seed-42 Main sample matrix %s (%d rows)",
            weighting,
            tuple(X.shape),
            len(row_ids),
        )

        for distance_metric in ["euclidean", "manhattan"]:
            # Configurations sharing a distance are all built from the same condensed pdist
            # vector; only lineages that need that metric are grouped here.
            metric_configs = [
                cid
                for cid in core.CONFIG_ORDER
                if core.CONFIG_SPECS[cid]["metric"] == distance_metric
            ]
            logger.info(
                "Weighting %s / metric %s: building condensed distance vector (~%.1f MB float64)",
                weighting,
                distance_metric,
                0.5 * n * (n - 1) * 8 / 1e6,
            )
            t0 = time.perf_counter()
            condensed = pdist(X, metric=core.PDIST_METRIC[distance_metric])
            logger.info(
                "Weighting %s / metric %s: pdist completed in %.3f s",
                weighting,
                distance_metric,
                time.perf_counter() - t0,
            )

            # Keep each configuration's tree cuts and merge-gap diagnostics while the full
            # sample is in memory; the condensed distances are later expanded once per metric
            # into a square matrix so silhouette can be evaluated with precomputed distances.
            trees: dict[str, dict[str, Any]] = {}
            for config_id in metric_configs:
                spec = core.CONFIG_SPECS[config_id]
                t0 = time.perf_counter()
                Z = linkage(condensed, method=spec["linkage"])
                tree_build_time = float(time.perf_counter() - t0)
                Z = np.asarray(Z, dtype=np.float64)
                if Z.shape != (n - 1, 4) or not np.isfinite(Z).all():
                    raise ValueError(
                        f"Invalid linkage matrix for {weighting}/{config_id}"
                    )

                z_rel = Path("linkage") / weighting / f"{config_id}_Z.npy"
                z_path = artifact_dir / z_rel
                z_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(z_path, Z)
                logger.info(
                    "Weighting %s / config %s: linkage tree built in %.3f s; saved Z to %s",
                    weighting,
                    config_id,
                    tree_build_time,
                    z_path,
                )

                labels_by_k, cut_batch_time, cut_amortized = core.cut_tree_all_k(
                    Z, core.K_VALUES, expected_n=n
                )
                logger.info(
                    "Weighting %s / config %s: cut_tree for k=%s completed in %.4f s "
                    "(%.4f s amortized per k)",
                    weighting,
                    config_id,
                    core.K_VALUES,
                    cut_batch_time,
                    cut_amortized,
                )

                gap_df = core.compute_gap_table(Z, core.K_VALUES)
                gap_map = {
                    int(row.k): {
                        "delta_k": float(row.delta_k),
                        "gap_top3_threshold": float(row.gap_top3_threshold),
                        "gap_meaningful": bool(row.gap_meaningful),
                    }
                    for row in gap_df.itertuples(index=False)
                }
                trees[config_id] = {
                    "labels_by_k": labels_by_k,
                    "gap_map": gap_map,
                    "tree_build_time": tree_build_time,
                    "cut_batch_time": cut_batch_time,
                    "cut_amortized": cut_amortized,
                }
                tree_summary.append(
                    {
                        "weighting": weighting,
                        "config_id": config_id,
                        "config_order": core.CONFIG_ORDER.index(config_id),
                        "linkage": spec["linkage"],
                        "metric": distance_metric,
                        "n_samples": n,
                        "tree_build_time_seconds": tree_build_time,
                        "cut_tree_batch_time_seconds": cut_batch_time,
                        "cut_time_seconds_amortized_per_k": cut_amortized,
                        "z_artifact_path": z_rel.as_posix(),
                    }
                )

            # --- Phase 3: Expand distances and score every k cut with metric-matched metrics ---
            logger.info(
                "Weighting %s / metric %s: constructing square precomputed distance matrix "
                "(10,000 x 10,000 float64, ~%.1f MB); condensed vector (~%.1f MB) remains "
                "during conversion; expected peak ~0.8-1.2 GB",
                weighting,
                distance_metric,
                n * n * 8 / 1e6,
                0.5 * n * (n - 1) * 8 / 1e6,
            )
            D = squareform(condensed)
            del condensed
            gc.collect()
            # Free the condensed vector before scoring; the square matrix is temporary and
            # is deleted after this metric's configurations have all been scored.
            logger.info(
                "Weighting %s / metric %s: freed condensed distance vector; square matrix "
                "retained only for silhouette computation",
                weighting,
                distance_metric,
            )

            for config_id in metric_configs:
                spec = core.CONFIG_SPECS[config_id]
                tree_info = trees[config_id]
                for k in core.K_VALUES:
                    labels = tree_info["labels_by_k"][k]
                    share = core.min_cluster_share(labels)
                    valid = core.is_valid_cluster_size(labels)
                    sil = float(silhouette_score(D, labels, metric="precomputed"))
                    db = float(davies_bouldin_score(X, labels))
                    ch = float(calinski_harabasz_score(X, labels))
                    gap = tree_info["gap_map"][k]
                    candidates.append(
                        {
                            "weighting": weighting,
                            "config_id": config_id,
                            "config_order": core.CONFIG_ORDER.index(config_id),
                            "linkage": spec["linkage"],
                            "metric": distance_metric,
                            "k": int(k),
                            "n_samples": n,
                            "silhouette": sil,
                            "silhouette_metric": distance_metric,
                            "davies_bouldin": db,
                            "calinski_harabasz": ch,
                            "min_cluster_share": share,
                            "valid": valid,
                            "tree_build_time_seconds": tree_info["tree_build_time"],
                            "cut_tree_batch_time_seconds": tree_info["cut_batch_time"],
                            "cut_time_seconds": tree_info["cut_amortized"],
                            "delta_k": gap["delta_k"],
                            "gap_top3_threshold": gap["gap_top3_threshold"],
                            "gap_meaningful": gap["gap_meaningful"],
                        }
                    )

            del trees
            del D
            gc.collect()
            logger.info(
                "Weighting %s / metric %s: silhouette and diagnostics complete; freed square "
                "distance matrix and ran garbage collection before next matrix",
                weighting,
                distance_metric,
            )

    # --- Phase 4: Validate the grid, select one deployed candidate per weighting and mark it ---
    candidate_df = pd.DataFrame(candidates)
    expected_total = len(core.WEIGHTINGS) * len(core.CONFIG_ORDER) * len(core.K_VALUES)
    if len(candidate_df) != expected_total:
        raise ValueError(
            f"Expected {expected_total} grid candidates, got {len(candidate_df)}"
        )

    selected_by_weighting: dict[str, dict[str, Any]] = {}
    candidate_df["selected"] = False
    for weighting in core.WEIGHTINGS:
        selected = core.select_deployed_candidate(candidate_df, weighting)
        # Mark exactly one selected row per weighting according to the locked rule; raising on
        # a non-unique match prevents silently writing an ambiguous candidate audit table.
        selected_by_weighting[weighting] = selected
        mask = (
            (candidate_df["weighting"] == weighting)
            & (candidate_df["config_id"] == selected["config_id"])
            & (candidate_df["k"] == int(selected["k"]))
        )
        if int(mask.sum()) != 1:
            raise ValueError(f"Could not uniquely mark selected candidate for {weighting}")
        candidate_df.loc[mask, "selected"] = True
        logger.info(
            "Selected deployed candidate for %s: config=%s k=%d silhouette=%.6f "
            "supported_by_merge_heights=%s fallback_used=%s",
            weighting,
            selected["config_id"],
            int(selected["k"]),
            float(selected["silhouette"]),
            selected["supported_by_merge_heights"],
            selected["selection_fallback_used"],
        )
    candidate_df["supported_by_merge_heights"] = candidate_df["gap_meaningful"].astype(bool)

    tree_summary_df = pd.DataFrame(tree_summary).sort_values(
        ["weighting", "config_order"], kind="mergesort"
    )
    candidate_df = candidate_df.sort_values(
        ["weighting", "config_order", "k"], kind="mergesort"
    ).reset_index(drop=True)

    candidate_df.to_csv(grid_dir / "grid_search_candidates.csv", index=False)
    tree_summary_df.to_csv(grid_dir / "linkage_tree_summary.csv", index=False)

    # --- Phase 5: Run standalone refit timing checks and build tuned/per-linkage tables ---
    # Fresh standalone sklearn fit timing + tree-cut vs refit ARI for tuned rows.
    tuned_rows: list[dict[str, Any]] = []
    per_linkage_frames: list[pd.DataFrame] = []
    for weighting in core.WEIGHTINGS:
        X = sample_X[weighting]
        n = X.shape[0]
        selected = selected_by_weighting[weighting]
        config_id = str(selected["config_id"])
        spec = core.CONFIG_SPECS[config_id]
        k = int(selected["k"])
        z_path = artifact_dir / "linkage" / weighting / f"{config_id}_Z.npy"
        Z = np.load(z_path)
        labels_tree = core.cut_tree_all_k(Z, [k], expected_n=n)[0][k]
        _, fit_time, refit_ari = common.standalone_fit(
            X,
            linkage_method=spec["linkage"],
            metric=spec["metric"],
            k=k,
            tree_labels=labels_tree,
        )
        logger.info(
            "Tuned %s: %s k=%d standalone sklearn fit %.3f s; tree_cut_vs_sklearn_ari=%.6f",
            weighting,
            config_id,
            k,
            fit_time,
            refit_ari,
        )
        tuned_rows.append(
            {
                "weighting": weighting,
                "config_id": config_id,
                "linkage": selected["linkage"],
                "metric": selected["metric"],
                "k": k,
                "silhouette": float(selected["silhouette"]),
                "silhouette_metric": selected["silhouette_metric"],
                "davies_bouldin": float(selected["davies_bouldin"]),
                "calinski_harabasz": float(selected["calinski_harabasz"]),
                "min_cluster_share": float(selected["min_cluster_share"]),
                "fit_time_seconds": fit_time,
                "valid": bool(selected["valid"]),
                "refit_ari_tree_vs_sklearn": float(refit_ari),
                "gap_meaningful": bool(selected["gap_meaningful"]),
                "delta_k": float(selected["delta_k"]),
                "gap_top3_threshold": float(selected["gap_top3_threshold"]),
                "supported_by_merge_heights": bool(
                    selected["supported_by_merge_heights"]
                ),
                "selection_fallback_used": bool(selected["selection_fallback_used"]),
            }
        )

        per_linkage = core.best_valid_per_linkage(candidate_df, weighting)
        # Flag the per-linkage summary row that is also the actually deployed model for this
        # weighting; other rows are for comparison only.
        per_linkage["is_deployed"] = [
            bool(
                row.available
                and row.config_id == selected["config_id"]
                and int(row.k) == int(selected["k"])
            )
            if row.available
            else False
            for row in per_linkage.itertuples(index=False)
        ]
        per_linkage_frames.append(per_linkage)

    tuned_df = pd.DataFrame(tuned_rows)
    per_linkage_df = pd.concat(per_linkage_frames, ignore_index=True)

    tuned_df.to_csv(grid_dir / "tuned_metrics.csv", index=False)
    per_linkage_df.to_csv(grid_dir / "per_linkage_best_valid.csv", index=False)

    # --- Phase 6: Write the selection audit and complete grid-search run metadata ---
    # Persist the complete search definition beside the selected candidates so the tuning
    # decision can be audited without re-running the (memory-heavy) grid search.
    selection_payload = {
        "method": "grid_search",
        "search_space": {
            "configurations": [
                {
                    "config_id": cid,
                    "linkage": core.CONFIG_SPECS[cid]["linkage"],
                    "metric": core.CONFIG_SPECS[cid]["metric"],
                }
                for cid in core.CONFIG_ORDER
            ],
            "n_configurations": len(core.CONFIG_ORDER),
            "k_values": core.K_VALUES,
            "candidates_per_weighting": len(core.CONFIG_ORDER) * len(core.K_VALUES),
            "total_candidates": expected_total,
        },
        "optimization_metric": "metric-matched silhouette on the seed-42 10,000-row Main sample",
        "constraints": {
            "k_min": min(core.K_VALUES),
            "k_max": max(core.K_VALUES),
            "min_cluster_share": core.MIN_CLUSTER_SHARE,
            "size_guard_rule": "min_cluster_share >= 0.01",
        },
        "uses_labels_or_outcome_columns": False,
        "uses_labels_or_outcome_columns_statement": (
            "No cluster labels and no outcome columns are used in the grid search, "
            "internal metrics or deployed-model selection."
        ),
        "gap_definition": (
            "Delta(k) = Z[n-k, 2] - Z[n-k-1, 2] for k=3..12, n=10000, "
            "0-indexed SciPy linkage matrix Z."
        ),
        "meaningful_jump_definition": (
            "Delta(k) is at least the third-largest gap among Delta(3)..Delta(12) "
            "for that configuration; ties at the cutoff are included."
        ),
        "selection_rule": (
            "Per weighting, select the highest-silhouette valid candidate whose gap is "
            "meaningful; ties by silhouette (1e-12), lower DB, higher CH, smaller k, "
            "then fixed configuration order. If no valid candidate has a meaningful gap, "
            "select the highest-silhouette valid candidate and flag "
            "supported_by_merge_heights=false. If no valid candidate exists, stop."
        ),
        "supporting_metrics": ["davies_bouldin", "calinski_harabasz"],
        "per_weighting": {
            weighting: common.json_safe(selected_by_weighting[weighting])
            for weighting in core.WEIGHTINGS
        },
        "environment": versions,
        "spec_commit_sha": spec_sha,
        "preprocessing_metadata_sha256": preproc_meta_sha,
    }
    (grid_dir / "grid_search_selection.json").write_text(
        json.dumps(common.json_safe(selection_payload), indent=2), encoding="utf-8"
    )

    elapsed = float(time.perf_counter() - stage_start)
    finished_utc = common.utc_now()
    run_metadata = {
        "stage": "grid_search",
        "method": "grid_search",
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "stage_elapsed_seconds": elapsed,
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
        "candidate_count": int(len(candidate_df)),
        "selected_configs": {
            w: {
                "config_id": selected_by_weighting[w]["config_id"],
                "k": int(selected_by_weighting[w]["k"]),
                "supported_by_merge_heights": bool(
                    selected_by_weighting[w]["supported_by_merge_heights"]
                ),
                "selection_fallback_used": bool(
                    selected_by_weighting[w]["selection_fallback_used"]
                ),
            }
            for w in core.WEIGHTINGS
        },
        "memory_management": (
            "Square 10,000x10,000 float64 precomputed distance matrix (~800 MB) needed "
            "for silhouette_score; condensed vector (~400 MB) present during conversion; "
            "expected peak ~0.8-1.2 GB. Each weighting/metric matrix is freed with "
            "garbage collection before the next one is built; see run.log."
        ),
        "outputs": {
            "grid_search_dir": grid_dir.relative_to(common.PROJECT_ROOT).as_posix(),
            "run_log": (grid_dir / "run.log").relative_to(common.PROJECT_ROOT).as_posix(),
        },
        "artifacts": {
            "linkage_dir": linkage_dir.relative_to(common.PROJECT_ROOT).as_posix(),
        },
    }
    (grid_dir / "run_metadata.json").write_text(
        json.dumps(common.json_safe(run_metadata), indent=2), encoding="utf-8"
    )
    logger.info(
        "Grid search completed in %.2f s; outputs written under %s", elapsed, grid_dir
    )

    return {
        "candidates": candidate_df,
        "tree_summary": tree_summary_df,
        "tuned": tuned_df,
        "per_linkage": per_linkage_df,
        "selection": selection_payload,
        "metadata": run_metadata,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the agglomerative grid search and select tuned models."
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
    args = parser.parse_args(argv)

    result = run_grid_search(
        output_dir=args.output_dir,
        artifact_dir=args.artifact_dir,
        preprocessing_dir=args.preprocessing_dir,
    )
    print("\nTuned deployed configuration per weighting (seed-42 Main):")
    cols = [
        "weighting",
        "config_id",
        "k",
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
        "min_cluster_share",
        "fit_time_seconds",
        "valid",
        "supported_by_merge_heights",
    ]
    print(result["tuned"][cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
