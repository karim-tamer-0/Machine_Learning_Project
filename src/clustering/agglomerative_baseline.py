"""Agglomerative baseline entrypoint (Ward + Euclidean + k=8 per weighting).

Thin standalone script analogous to the team's per-algorithm baseline files. It
uses the shared locked rules in ``agglomerative_core`` and the shared I/O
helpers in ``agglomerative_common``; no logic is duplicated from the grid-search
module.

Run from the project root:

    python -m src.clustering.agglomerative_baseline
"""

from __future__ import annotations

import argparse
import gc
import hashlib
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


def run_baseline(
    output_dir: Path = common.MODEL_OUTPUT_DIR,
    artifact_dir: Path = common.MODEL_ARTIFACT_DIR,
    preprocessing_dir: Path = common.PREPROCESSING_OUTPUT_DIR,
) -> dict[str, Any]:
    """Fit and evaluate the fixed Ward/Euclidean/k=8 baseline per weighting."""
    output_dir = Path(output_dir)
    artifact_dir = Path(artifact_dir)
    preprocessing_dir = Path(preprocessing_dir)

    # --- Phase 1: Set up output paths, logging and provenance metadata ---
    started_utc = common.utc_now()
    stage_start = time.perf_counter()
    # Outputs (CSV/log/metadata) go under output_dir; bulky linkage matrices go under the
    # artifact tree. The directories are kept separate so both can be redirected by callers.
    baseline_dir = output_dir / "baseline"
    artifact_baseline_dir = artifact_dir / "linkage" / "baseline"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    artifact_baseline_dir.mkdir(parents=True, exist_ok=True)

    logger = common.setup_logger(
        baseline_dir / "run.log", logger_name="agglomerative.baseline"
    )
    versions = common.environment_versions()
    spec_sha = common.spec_commit_sha()
    head_sha = common.git_value(["rev-parse", "HEAD"])

    spec = core.CONFIG_SPECS[core.BASELINE_CONFIG]
    logger.info("Agglomerative baseline (Ward/Euclidean/k=8) started")
    logger.info("Environment: %s", json.dumps(versions, sort_keys=True))
    logger.info("Spec commit SHA: %s", spec_sha)

    # --- Phase 2: Load locked preprocessing metadata and fit each weighting's baseline ---
    preproc_meta_path = preprocessing_dir / "preprocessing_metadata.json"
    metadata = common.load_preprocessing_metadata(preprocessing_dir)
    preproc_meta_sha = common.sha256_file(preproc_meta_path)
    logger.info("Loaded preprocessing metadata sha256=%s", preproc_meta_sha)

    rows: list[dict[str, Any]] = []
    for weighting in core.WEIGHTINGS:
        row_ids, X = common.load_sample_matrix(
            preprocessing_dir, metadata, weighting=weighting, representation="main"
        )
        n = X.shape[0]
        logger.info(
            "Weighting %s: loaded seed-42 Main sample matrix %s (row_id hash %s)",
            weighting,
            tuple(X.shape),
            hashlib.sha256(row_ids.tobytes()).hexdigest()[:12],
        )

        logger.info(
            "Weighting %s / metric euclidean: building condensed distance vector (~%.1f MB float64)",
            weighting,
            0.5 * n * (n - 1) * 8 / 1e6,
        )
        # --- Phase 3: Build the fixed Ward tree, cut k=8 and record merge gaps ---
        # pdist returns the condensed upper-triangle distances expected by scipy linkage;
        # PDIST_METRIC maps the config's "manhattan" name to scipy's "cityblock".
        t0 = time.perf_counter()
        condensed = pdist(X, metric=core.PDIST_METRIC[spec["metric"]])
        logger.info(
            "Weighting %s / metric euclidean: pdist completed in %.3f s",
            weighting,
            time.perf_counter() - t0,
        )

        t0 = time.perf_counter()
        Z = linkage(condensed, method=spec["linkage"])
        tree_build_time = float(time.perf_counter() - t0)
        Z = np.asarray(Z, dtype=np.float64)
        if Z.shape != (n - 1, 4) or not np.isfinite(Z).all():
            raise ValueError(f"Invalid baseline linkage matrix for {weighting}")

        z_rel = Path("linkage") / "baseline" / weighting / f"{core.BASELINE_CONFIG}_Z.npy"
        z_path = artifact_dir / z_rel
        z_path.parent.mkdir(parents=True, exist_ok=True)
        # Save the exact linkage tree for later ablation reuse and nearest-center assignment.
        np.save(z_path, Z)
        logger.info(
            "Weighting %s / baseline %s: linkage tree built in %.3f s; saved Z to %s",
            weighting,
            core.BASELINE_CONFIG,
            tree_build_time,
            z_path,
        )

        labels_by_k, cut_batch_time, cut_amortized = core.cut_tree_all_k(
            Z, [core.BASELINE_K], expected_n=n
        )
        labels = labels_by_k[core.BASELINE_K]
        logger.info(
            "Weighting %s / baseline: cut_tree for k=%d completed in %.4f s",
            weighting,
            core.BASELINE_K,
            cut_batch_time,
        )

        # Baseline k is fixed, but the merge-gap diagnostic is still recorded for the locked
        # selection audit and for comparison with the tuned candidates.
        gap_df = core.compute_gap_table(Z, core.K_VALUES)
        gap_row = gap_df.loc[gap_df["k"] == core.BASELINE_K].iloc[0]

        # --- Phase 4: Score the cut and verify a standalone sklearn refit ---
        logger.info(
            "Weighting %s / metric euclidean: constructing square precomputed distance matrix "
            "(10,000 x 10,000 float64, ~%.1f MB); condensed vector (~%.1f MB) remains during "
            "conversion; expected peak ~0.8-1.2 GB",
            weighting,
            n * n * 8 / 1e6,
            0.5 * n * (n - 1) * 8 / 1e6,
        )
        D = squareform(condensed)
        del condensed
        gc.collect()
        logger.info(
            "Weighting %s: freed condensed distance vector; square matrix retained only for "
            "silhouette computation",
            weighting,
        )

        share = core.min_cluster_share(labels)
        valid = core.is_valid_cluster_size(labels)
        # Silhouette uses the same precomputed distances as the tree; Davies-Bouldin and
        # Calinski-Harabasz are feature-space scores. The standalone sklearn refit separately
        # checks the tree labels and records realistic timing.
        sil = float(silhouette_score(D, labels, metric="precomputed"))
        db = float(davies_bouldin_score(X, labels))
        ch = float(calinski_harabasz_score(X, labels))

        _, fit_time, refit_ari = common.standalone_fit(
            X,
            linkage_method=spec["linkage"],
            metric=spec["metric"],
            k=core.BASELINE_K,
            tree_labels=labels,
        )

        del D
        gc.collect()
        logger.info(
            "Weighting %s: baseline metrics silhouette=%.6f (euclidean), db=%.6f, ch=%.6f, "
            "min_share=%.4f, valid=%s; standalone sklearn fit %.3f s; refit ARI=%.6f; "
            "freed square distance matrix and ran garbage collection",
            weighting,
            sil,
            db,
            ch,
            share,
            valid,
            fit_time,
            refit_ari,
        )

        rows.append(
            {
                "weighting": weighting,
                "config_id": core.BASELINE_CONFIG,
                "linkage": spec["linkage"],
                "metric": spec["metric"],
                "k": int(core.BASELINE_K),
                "silhouette": sil,
                "silhouette_metric": spec["metric"],
                "davies_bouldin": db,
                "calinski_harabasz": ch,
                "min_cluster_share": share,
                "fit_time_seconds": fit_time,
                "valid": valid,
                "refit_ari_tree_vs_sklearn": float(refit_ari),
                "tree_build_time_seconds": tree_build_time,
                "cut_time_seconds": cut_amortized,
                "delta_k": float(gap_row["delta_k"]),
                "gap_top3_threshold": float(gap_row["gap_top3_threshold"]),
                "gap_meaningful": bool(gap_row["gap_meaningful"]),
            }
        )

    # --- Phase 5: Write baseline metrics, run metadata and return the result ---
    baseline_df = pd.DataFrame(rows)
    baseline_df.to_csv(baseline_dir / "baseline_metrics.csv", index=False)

    elapsed = float(time.perf_counter() - stage_start)
    finished_utc = common.utc_now()
    run_metadata = {
        "stage": "baseline",
        "method": "baseline",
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
        "baseline_definition": {
            "config_id": core.BASELINE_CONFIG,
            "linkage": spec["linkage"],
            "metric": spec["metric"],
            "k": core.BASELINE_K,
            "note": "Untuned baseline fixed before modeling; also the shared stability anchor.",
        },
        "sample": {
            "size": core.SAMPLE_SIZE,
            "primary_seed": core.PRIMARY_SEED,
            "stability_seeds": core.STABILITY_SEEDS,
        },
        "outputs": {
            "baseline_dir": baseline_dir.relative_to(common.PROJECT_ROOT).as_posix(),
            "baseline_metrics": (
                baseline_dir / "baseline_metrics.csv"
            ).relative_to(common.PROJECT_ROOT).as_posix(),
            "run_log": (baseline_dir / "run.log").relative_to(common.PROJECT_ROOT).as_posix(),
        },
        "artifacts": {
            "baseline_linkage_dir": artifact_baseline_dir.relative_to(
                common.PROJECT_ROOT
            ).as_posix(),
        },
    }
    (baseline_dir / "run_metadata.json").write_text(
        json.dumps(common.json_safe(run_metadata), indent=2), encoding="utf-8"
    )
    logger.info("Baseline completed in %.2f s; outputs under %s", elapsed, baseline_dir)

    return {
        "baseline": baseline_df,
        "metadata": run_metadata,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the fixed agglomerative baseline (Ward/Euclidean/k=8)."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=common.MODEL_OUTPUT_DIR, help="Model output root."
    )
    # Alternate output/artifact directories let a check run avoid overwriting tracked results.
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

    result = run_baseline(
        output_dir=args.output_dir,
        artifact_dir=args.artifact_dir,
        preprocessing_dir=args.preprocessing_dir,
    )
    print("\nAgglomerative baseline metrics (seed-42 Main):")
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
    ]
    print(result["baseline"][cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
