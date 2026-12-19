"""Representation ablations for the frozen agglomerative tuned models.

For each weighting's frozen deployed configuration (same linkage, metric and k)
on the seed-42 Main sample, fit ``main``, ``no_adr``, ``no_customer_type`` and
``is_prt``. Retain the ``no_adr`` labels and linkage matrix ``Z`` so the final
No-ADR model can reuse that exact fit if the ADR-dominance rule triggers.

Run from the project root:

    python -m src.clustering.agglomerative_ablations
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
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from src.clustering import agglomerative_common as common
from src.clustering import agglomerative_core as core

# main = full feature space; no_adr drops ADR; no_customer_type drops CustomerType;
# is_prt retains only the IsPRT country flag instead of the full country block.
ABLATION_REPRESENTATIONS = ["main", "no_adr", "no_customer_type", "is_prt"]


def run_ablations(
    output_dir: Path = common.MODEL_OUTPUT_DIR,
    artifact_dir: Path = common.MODEL_ARTIFACT_DIR,
    preprocessing_dir: Path = common.PREPROCESSING_OUTPUT_DIR,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    artifact_dir = Path(artifact_dir)
    preprocessing_dir = Path(preprocessing_dir)

    # --- Phase 1: Set up output paths, logging and frozen upstream selection ---
    started_utc = common.utc_now()
    stage_start = time.perf_counter()
    ab_dir = output_dir / "ablations"
    art_dir = artifact_dir / "ablations"
    ab_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    logger = common.setup_logger(ab_dir / "run.log", logger_name="agglomerative.ablations")
    versions = common.environment_versions()
    spec_sha = common.spec_commit_sha()

    metadata = common.load_preprocessing_metadata(preprocessing_dir)
    preproc_meta_sha = common.sha256_file(preprocessing_dir / "preprocessing_metadata.json")
    # Freeze each weighting's deployed grid-search choice (config and k). Ablations reuse it
    # exactly; no linkage, distance or k is re-tuned on any representation.
    selection = json.loads(
        (output_dir / "grid_search" / "grid_search_selection.json").read_text(encoding="utf-8")
    )
    tree_summary = pd.read_csv(output_dir / "grid_search" / "linkage_tree_summary.csv")

    logger.info("Agglomerative ablations started (frozen deployed configs; no retuning)")
    logger.info("Spec commit SHA: %s", spec_sha)
    logger.info("Preprocessing metadata sha256=%s", preproc_meta_sha)

    # --- Phase 2: Load each frozen deployed config and its saved Main tree ---
    rows: list[dict[str, Any]] = []
    for weighting in core.WEIGHTINGS:
        cfg = selection["per_weighting"][weighting]
        config_id = str(cfg["config_id"])
        linkage_method = str(cfg["linkage"])
        metric = str(cfg["metric"])
        k = int(cfg["k"])

        main_ids, main_X = common.load_sample_matrix(
            preprocessing_dir, metadata, weighting=weighting, representation="main"
        )
        n = main_X.shape[0]

        # Load the saved deployed tree and verify its cut labels; the main row below reuses
        # this tree, while altered representations are refitted with the same config and k.
        deployed_z_path = artifact_dir / "linkage" / weighting / f"{config_id}_Z.npy"
        deployed_Z = np.load(deployed_z_path)
        deployed_labels, _, _ = core.cut_tree_all_k(deployed_Z, [k], expected_n=n)
        main_labels = deployed_labels[k]
        logger.info(
            "Weighting %s: frozen config %s (linkage=%s metric=%s k=%d); "
            "deployed seed-42 labels loaded from %s",
            weighting,
            config_id,
            linkage_method,
            metric,
            k,
            deployed_z_path,
        )

        w_art_dir = art_dir / weighting
        w_art_dir.mkdir(parents=True, exist_ok=True)
        main_ari_reference = main_labels

        # --- Phase 3: Score each representation with the frozen tree configuration ---
        for representation in ABLATION_REPRESENTATIONS:
            rep_ids, X = common.load_sample_matrix(
                preprocessing_dir,
                metadata,
                weighting=weighting,
                representation=representation,
            )
            if not np.array_equal(rep_ids, main_ids):
                raise ValueError(
                    f"Sample row order mismatch for {weighting}/{representation}"
                )
            # ARI_vs_main is only comparable when both label arrays refer to the same bookings
            # in the same order with the same sample size.
            n_rep = X.shape[0]
            if n_rep != n:
                raise ValueError("Unexpected sample size mismatch across representations")

            logger.info(
                "Weighting %s / ablation %s: building condensed %s distance vector",
                weighting,
                representation,
                metric,
            )
            t0 = time.perf_counter()
            condensed = pdist(X, metric=core.PDIST_METRIC[metric])

            if representation == "main":
                Z = deployed_Z
                tree_build_time = float(
                    tree_summary.loc[
                        (tree_summary["weighting"] == weighting)
                        & (tree_summary["config_id"] == config_id),
                        "tree_build_time_seconds",
                    ].iloc[0]
                )
                tree_source = "reused_deployed_grid_tree"
            else:
                t0_tree = time.perf_counter()
                Z = linkage(condensed, method=linkage_method)
                tree_build_time = float(time.perf_counter() - t0_tree)
                Z = np.asarray(Z, dtype=np.float64)
                if Z.shape != (n - 1, 4) or not np.isfinite(Z).all():
                    raise ValueError(f"Invalid ablation linkage matrix {weighting}/{representation}")
                tree_source = "ablation_fit"
                np.save(w_art_dir / f"{representation}_Z.npy", Z)

            labels_by_k, cut_batch_time, cut_amortized = core.cut_tree_all_k(
                Z, [k], expected_n=n
            )
            labels = labels_by_k[k]
            if representation == "main" and not np.array_equal(labels, main_labels):
                raise ValueError("Main ablation labels differ from deployed tree-cut labels")

            # Only the no_adr artifacts are retained for optional reuse by the final stage if
            # the ADR-dominance rule fires; all representations' labels are saved for checks.
            np.save(w_art_dir / f"{representation}_labels.npy", labels)

            # The square precomputed matrix is needed for silhouette only; drop it immediately
            # so memory stays bounded across the four representations and two weightings.
            D = squareform(condensed)
            del condensed
            gc.collect()
            sil = float(silhouette_score(D, labels, metric="precomputed"))
            del D
            gc.collect()

            db = float(davies_bouldin_score(X, labels))
            ch = float(calinski_harabasz_score(X, labels))
            _, counts = np.unique(labels, return_counts=True)
            share = float(counts.min() / n)
            valid = bool(core.is_valid_cluster_size(labels))
            # ARI compares partition membership, not label numbering, so cluster ids may be
            # permuted between representations and the score remains valid.
            ari_vs_main = (
                1.0
                if representation == "main"
                else float(adjusted_rand_score(main_ari_reference, labels))
            )
            labels_sk, fit_time, refit_ari = common.standalone_fit(
                X,
                linkage_method=linkage_method,
                metric=metric,
                k=k,
                tree_labels=labels,
            )
            logger.info(
                "Weighting %s / ablation %s: silhouette=%.6f (metric=%s), db=%.6f, "
                "ch=%.6f, min_share=%.4f, ARI_vs_main=%.6f, sklearn_fit=%.3fs, "
                "refit_ARI=%.6f; freed distance matrix",
                weighting,
                representation,
                sil,
                metric,
                db,
                ch,
                share,
                ari_vs_main,
                fit_time,
                refit_ari,
            )

            rows.append(
                {
                    "weighting": weighting,
                    "representation": representation,
                    "config_id": config_id,
                    "linkage": linkage_method,
                    "metric": metric,
                    "k": k,
                    "n_samples": n,
                    "silhouette": sil,
                    "silhouette_metric": metric,
                    "davies_bouldin": db,
                    "calinski_harabasz": ch,
                    "cluster_sizes": json.dumps(
                        {str(int(c)): int(cnt) for c, cnt in zip(*np.unique(labels, return_counts=True))},
                        sort_keys=True,
                    ),
                    "min_cluster_share": share,
                    "ari_vs_main": ari_vs_main,
                    "fit_time_seconds": fit_time,
                    "tree_build_time_seconds": tree_build_time,
                    "cut_time_seconds": cut_amortized,
                    "tree_source": tree_source,
                    "valid": valid,
                    "refit_ari_tree_vs_sklearn": float(refit_ari),
                }
            )

        # --- Phase 4: Retain no_adr artifacts for possible exact reuse by the final stage ---
        # Save no_adr sample row ids and an explicit artifact metadata record.
        if not (w_art_dir / "no_adr_sample_row_ids.npy").exists():
            np.save(w_art_dir / "no_adr_sample_row_ids.npy", main_ids)
        no_adr_meta = {
            "weighting": weighting,
            "representation": "no_adr",
            "config_id": config_id,
            "linkage": linkage_method,
            "metric": metric,
            "k": k,
            "sample_size": int(n),
            "sample_row_ids_sha256": hashlib.sha256(main_ids.tobytes()).hexdigest(),
            "z_artifact_path": (w_art_dir / "no_adr_Z.npy").relative_to(common.PROJECT_ROOT).as_posix(),
            "labels_artifact_path": (w_art_dir / "no_adr_labels.npy").relative_to(common.PROJECT_ROOT).as_posix(),
            "note": (
                "Ablation fit retained for exact reuse by the final No-ADR model if "
                "the locked ADR-dominance rule triggers; no second fit is performed."
            ),
        }
        (w_art_dir / "ablation_metadata.json").write_text(
            json.dumps(common.json_safe(no_adr_meta), indent=2), encoding="utf-8"
        )

    # --- Phase 5: Write the ablation table and run metadata ---
    ablation_df = pd.DataFrame(rows)
    ablation_df.to_csv(ab_dir / "ablation_results.csv", index=False)

    elapsed = float(time.perf_counter() - stage_start)
    meta = {
        "stage": "ablations",
        "started_utc": started_utc,
        "finished_utc": common.utc_now(),
        "stage_elapsed_seconds": elapsed,
        "spec_commit_sha": spec_sha,
        "environment": versions,
        "preprocessing_metadata_sha256": preproc_meta_sha,
        "representations": ABLATION_REPRESENTATIONS,
        "frozen_configs": {
            w: {
                "config_id": selection["per_weighting"][w]["config_id"],
                "linkage": selection["per_weighting"][w]["linkage"],
                "metric": selection["per_weighting"][w]["metric"],
                "k": int(selection["per_weighting"][w]["k"]),
            }
            for w in core.WEIGHTINGS
        },
        "ari_comparison": "Within each weighting, ARI(representation, main) on seed-42 sample labels.",
        "no_adr_retention": (
            "no_adr labels and SciPy linkage matrix Z are saved under "
            "artifacts/clustering/agglomerative/ablations/<weighting>/ for reuse."
        ),
        "outputs": {
            "ablation_results": (ab_dir / "ablation_results.csv").relative_to(common.PROJECT_ROOT).as_posix(),
            "run_log": (ab_dir / "run.log").relative_to(common.PROJECT_ROOT).as_posix(),
        },
        "artifacts": {
            "ablations_dir": art_dir.relative_to(common.PROJECT_ROOT).as_posix(),
        },
    }
    (ab_dir / "run_metadata.json").write_text(
        json.dumps(common.json_safe(meta), indent=2), encoding="utf-8"
    )
    logger.info("Ablations completed in %.2f s", elapsed)
    return {"ablations": ablation_df, "metadata": meta}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run agglomerative representation ablations.")
    parser.add_argument("--output-dir", type=Path, default=common.MODEL_OUTPUT_DIR)
    parser.add_argument("--artifact-dir", type=Path, default=common.MODEL_ARTIFACT_DIR)
    parser.add_argument("--preprocessing-dir", type=Path, default=common.PREPROCESSING_OUTPUT_DIR)
    args = parser.parse_args(argv)
    result = run_ablations(args.output_dir, args.artifact_dir, args.preprocessing_dir)
    print(result["ablations"].drop(columns=["cluster_sizes"]).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
