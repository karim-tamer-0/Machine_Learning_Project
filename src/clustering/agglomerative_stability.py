"""Five-seed stability, weighting decision and ADR-dominance check.

Outputs under ``outputs/Clustering/agglomerative/``:
- ``weighting/stability_summary.csv``
- ``weighting/pairwise_ari_full.csv``
- ``weighting/pairwise_ari_overlap_corrected.csv``
- ``weighting/reference_panel_assignments.csv``
- ``weighting/weighting_decision.json``
- ``adr_dominance/adr_check.json``

Run from the project root:

    python -m src.clustering.agglomerative_stability
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist
from sklearn.metrics import adjusted_rand_score

from src.clustering import agglomerative_common as common
from src.clustering import agglomerative_core as core

# Stability anchor is the fixed baseline model, so every tuning comparison has a constant
# reference independent of which candidate the grid search happened to select.
ANCHOR_SPEC = {"config_id": core.ANCHOR_CONFIG, "linkage": "ward", "metric": "euclidean", "k": core.ANCHOR_K}
# Non-42 draws share some rows with the seed-42 reference panel, making uncorrected ARI slightly
# optimistic. The correction removes each correction seed's own rows from the reference panel.
FULL_CAVEAT = (
    "Full-panel ARI is slightly optimistic because non-42 training draws overlap "
    "the seed-42 reference panel R (about 2,000 rows each)."
)
CORRECTED_CAVEAT = (
    "Overlap correction uses U_s = R \\ S_s for each s=43..46; it is a partial "
    "correction because rows used by other non-42 draws may remain."
)


def _sample_matrix_from_full(
    row_ids_full: np.ndarray, X_full: np.ndarray, sample_ids: np.ndarray
) -> np.ndarray:
    # Full matrices are saved in ascending row_id order; fall back to sorting only if needed.
    if not np.all(np.diff(row_ids_full) >= 0):
        order = np.argsort(row_ids_full)
        row_ids_full = row_ids_full[order]
        X_full = X_full[order]
    # searchsorted locates each sample row in the full matrix; the equality check rejects
    # missing or mismatched row ids instead of silently assigning the wrong feature vector.
    pos = np.searchsorted(row_ids_full, sample_ids)
    if pos.max() >= len(row_ids_full) or not np.array_equal(row_ids_full[pos], sample_ids):
        raise ValueError("Sample row_ids not found in full matrix")
    return X_full[pos]


def compute_stability_for_weighting(
    weighting: str,
    representation: str,
    models: list[tuple[str, dict[str, Any]]],
    metadata: dict[str, Any],
    preprocessing_dir: Path,
    artifact_dir: Path,
    preprocessing_artifact_dir: Path,
    sample_ids_by_seed: dict[int, np.ndarray],
    logger: Any,
    save_artifacts: bool = True,
    extra_z_source: dict[str, np.ndarray] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Compute five-seed full and overlap-corrected ARI for one weighting/space.

    ``models`` is a list of ``(model_role, config_dict)``. ``extra_z_source``
    can provide seed-42 linkage matrices to reuse for exact fit reuse (e.g. the
    no_adr ablation tree when regenerating final_no_adr stability).
    """
    # --- Phase 1: Load the full matrix and slice the shared seed-42 reference panel ---
    full_ids, X_full = common.load_full_matrix(
        preprocessing_dir, metadata, weighting, representation, preprocessing_artifact_dir
    )
    entry = metadata["matrices"][weighting][representation]
    feature_columns = list(entry["feature_columns"])

    seeds = list(core.STABILITY_SEEDS)
    ref_ids = np.asarray(sample_ids_by_seed[core.PRIMARY_SEED], dtype=np.int64)
    ref_ids = np.sort(ref_ids)
    X_ref = _sample_matrix_from_full(full_ids, X_full, ref_ids)

    assignments_by: dict[tuple[str, int], np.ndarray] = {}
    artifact_records: dict[str, dict[str, Any]] = {}
    # Cache seed matrices and condensed distances per seed.
    X_by_seed: dict[int, np.ndarray] = {}
    Z_cache: dict[tuple[int, str], np.ndarray] = {}

    # --- Phase 2: Fit each seed's tree and assign the fixed reference panel ---
    for seed in seeds:
        s_ids = np.sort(np.asarray(sample_ids_by_seed[seed], dtype=np.int64))
        X_s = _sample_matrix_from_full(full_ids, X_full, s_ids)
        X_by_seed[seed] = X_s
        condensed_by_metric: dict[str, np.ndarray] = {}

        # Build pdist lazily and reuse it across every model for this seed that uses the
        # same distance; this avoids duplicate O(n^2) work for tuned and anchor fits.
        def get_condensed(metric: str) -> np.ndarray:
            if metric not in condensed_by_metric:
                logger.info(
                    "Stability %s/%s seed %d: pdist(%s) on %d rows",
                    weighting,
                    representation,
                    seed,
                    metric,
                    len(s_ids),
                )
                condensed_by_metric[metric] = pdist(
                    X_s, metric=core.PDIST_METRIC[metric]
                )
            return condensed_by_metric[metric]

        for role, cfg in models:
            config_id = str(cfg["config_id"])
            linkage_method = str(cfg["linkage"])
            metric = str(cfg["metric"])
            k = int(cfg["k"])
            key = (seed, config_id)
            if key not in Z_cache:
                reuse_z = None
                # For seed 42, reuse the already-fitted deployed tree (or a supplied extra tree,
                # such as the no_adr ablation) instead of rebuilding an identical linkage.
                if seed == core.PRIMARY_SEED and extra_z_source and role in extra_z_source:
                    reuse_z = extra_z_source[role]
                elif seed == core.PRIMARY_SEED and representation == "main":
                    saved = artifact_dir / "linkage" / weighting / f"{config_id}_Z.npy"
                    if saved.exists():
                        reuse_z = np.load(saved)
                if reuse_z is not None:
                    Z = np.asarray(reuse_z, dtype=np.float64)
                    z_source = (
                        "reused_final_no_adr_ablation_tree"
                        if extra_z_source and role in extra_z_source
                        else "reused_seed42_deployed_tree"
                    )
                else:
                    t0 = time.perf_counter()
                    Z = linkage(get_condensed(metric), method=linkage_method)
                    Z = np.asarray(Z, dtype=np.float64)
                    logger.info(
                        "Stability %s/%s seed %d config %s: linkage tree built in %.3f s",
                        weighting,
                        representation,
                        seed,
                        config_id,
                        time.perf_counter() - t0,
                    )
                    z_source = "fitted_for_stability"
                if Z.shape != (len(s_ids) - 1, 4) or not np.isfinite(Z).all():
                    raise ValueError(
                        f"Invalid stability linkage matrix for {weighting}/{role}/seed {seed}"
                    )
                Z_cache[key] = Z
            Z = Z_cache[key]

            labels = core.cut_tree_all_k(Z, [k], expected_n=len(s_ids))[0][k]
            cluster_ids, centers = core.fit_cluster_centers(X_s, labels, metric)
            # The seed model assigns the SAME fixed seed-42 reference panel every time. ARIs
            # across seeds are therefore evaluated on common rows, not on different samples.
            assigned = core.assign_nearest_centers(
                X_ref, cluster_ids, centers, metric
            )
            assignments_by[(role, seed)] = assigned

            if save_artifacts:
                adir = artifact_dir / "stability" / weighting / role
                adir.mkdir(parents=True, exist_ok=True)
                np.save(adir / f"seed{seed}_labels.npy", labels)
                np.save(adir / f"seed{seed}_centers.npy", centers)
                pd.DataFrame(centers, columns=feature_columns).assign(
                    cluster=cluster_ids
                ).to_csv(adir / f"seed{seed}_centers.csv", index=False)
                if z_source == "fitted_for_stability":
                    np.save(adir / f"seed{seed}_Z.npy", Z)
                artifact_records.setdefault(role, {})[str(seed)] = {
                    "config_id": config_id,
                    "linkage": linkage_method,
                    "metric": metric,
                    "k": k,
                    "z_source": z_source,
                    "training_labels_path": (adir / f"seed{seed}_labels.npy")
                    .relative_to(common.PROJECT_ROOT)
                    .as_posix(),
                    "centers_path": (adir / f"seed{seed}_centers.npy")
                    .relative_to(common.PROJECT_ROOT)
                    .as_posix(),
                }
        del condensed_by_metric
        gc.collect()

    # --- Phase 3: Compute full-panel and overlap-corrected pairwise ARI tables ---
    # Full-panel pairwise ARIs and overlap-corrected ARIs per correction seed.
    full_rows: list[dict[str, Any]] = []
    corrected_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    def pairwise_mean(labels_by_role_seed: dict[int, np.ndarray], mask: np.ndarray | None = None) -> tuple[float, dict[tuple[int, int], float]]:
        vals: dict[tuple[int, int], float] = {}
        off = []
        for a in seeds:
            la = labels_by_role_seed[a]
            if mask is not None:
                la = la[mask]
            for b in seeds:
                lb = labels_by_role_seed[b]
                if mask is not None:
                    lb = lb[mask]
                val = 1.0 if a == b else float(adjusted_rand_score(la, lb))
                vals[(a, b)] = val
                if a < b:
                    off.append(val)
        return float(np.mean(off)), vals

    for role, cfg in models:
        config_id = str(cfg["config_id"])
        linkage_method = str(cfg["linkage"])
        metric = str(cfg["metric"])
        k = int(cfg["k"])
        labels_by_seed = {s: assignments_by[(role, s)] for s in seeds}
        # Average only the off-diagonal seed pairs (a < b); identical-seed pairs are 1 by
        # definition and are kept in the long table only for completeness.
        full_mean, full_vals = pairwise_mean(labels_by_seed)
        for a in seeds:
            for b in seeds:
                full_rows.append(
                    {
                        "weighting": weighting,
                        "representation": representation,
                        "model_role": role,
                        "config_id": config_id,
                        "linkage": linkage_method,
                        "metric": metric,
                        "k": k,
                        "seed_a": a,
                        "seed_b": b,
                        "ari": full_vals[(a, b)],
                    }
                )

        corrected_means: dict[int, float] = {}
        for correction_seed in [43, 44, 45, 46]:
            s_ids = np.sort(np.asarray(sample_ids_by_seed[correction_seed], dtype=np.int64))
            # U_s = R \ S_s: drop reference rows that were in this seed's training sample so
            # their overlap cannot inflate the ARI between that seed and the others.
            mask = ~np.isin(ref_ids, s_ids)
            u_size = int(mask.sum())
            mean_s, vals_s = pairwise_mean(labels_by_seed, mask=mask)
            corrected_means[correction_seed] = mean_s
            for a in seeds:
                for b in seeds:
                    corrected_rows.append(
                        {
                            "weighting": weighting,
                            "representation": representation,
                            "model_role": role,
                            "config_id": config_id,
                            "metric": metric,
                            "k": k,
                            "correction_seed": correction_seed,
                            "u_size": u_size,
                            "seed_a": a,
                            "seed_b": b,
                            "ari": vals_s[(a, b)],
                        }
                    )

        corrected_macro = float(np.mean(list(corrected_means.values())))
        summary_rows.append(
            {
                "weighting": weighting,
                "representation": representation,
                "model_role": role,
                "config_id": config_id,
                "linkage": linkage_method,
                "metric": metric,
                "k": k,
                "full_mean": full_mean,
                "corrected_mean_seed43": corrected_means[43],
                "corrected_mean_seed44": corrected_means[44],
                "corrected_mean_seed45": corrected_means[45],
                "corrected_mean_seed46": corrected_means[46],
                "corrected_macro_mean": corrected_macro,
                "full_minus_corrected": full_mean - corrected_macro,
                "full_panel_optimism_caveat": FULL_CAVEAT,
                "overlap_correction_caveat": CORRECTED_CAVEAT,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    full_df = pd.DataFrame(full_rows)
    corrected_df = pd.DataFrame(corrected_rows)

    # --- Phase 4: Build the wide reference-panel assignment table and save per-role metadata ---
    # Wide reference-panel assignments table for this weighting/representation.
    assign_cols = {"row_id": ref_ids}
    for role, _cfg in models:
        for s in seeds:
            assign_cols[f"{weighting}__{role}__seed{s}"] = assignments_by[(role, s)]
    assignments_df = pd.DataFrame(assign_cols)

    if save_artifacts:
        for role, role_cfg in models:
            adir = artifact_dir / "stability" / weighting / role
            adir.mkdir(parents=True, exist_ok=True)
            (adir / "metadata.json").write_text(
                json.dumps(
                    common.json_safe(
                        {
                            "weighting": weighting,
                            "representation": representation,
                            "model_role": role,
                            "config": role_cfg,
                            "seeds": seeds,
                            "records": artifact_records.get(role, {}),
                        }
                    ),
                    indent=2,
                ),
                encoding="utf-8",
            )
    return summary_df, full_df, corrected_df, assignments_df, []


def run_stability(
    output_dir: Path = common.MODEL_OUTPUT_DIR,
    artifact_dir: Path = common.MODEL_ARTIFACT_DIR,
    preprocessing_dir: Path = common.PREPROCESSING_OUTPUT_DIR,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    artifact_dir = Path(artifact_dir)
    preprocessing_dir = Path(preprocessing_dir)
    preprocessing_artifact_dir = (
        artifact_dir / "preprocessing"
        if (artifact_dir / "preprocessing" / "preprocessing_bundle.joblib").exists()
        else common.MODEL_ARTIFACT_DIR / "preprocessing"
    )

    started = common.utc_now()
    stage_start = time.perf_counter()
    w_dir = output_dir / "weighting"
    adr_dir = output_dir / "adr_dominance"
    w_dir.mkdir(parents=True, exist_ok=True)
    adr_dir.mkdir(parents=True, exist_ok=True)

    logger = common.setup_logger(w_dir / "run.log", logger_name="agglomerative.stability")
    versions = common.environment_versions()
    spec_sha = common.spec_commit_sha()
    metadata = common.load_preprocessing_metadata(preprocessing_dir)
    selection = json.loads(
        (output_dir / "grid_search" / "grid_search_selection.json").read_text(encoding="utf-8")
    )
    bundle = joblib.load(preprocessing_artifact_dir / "preprocessing_bundle.joblib")
    sample_ids_by_seed = {
        int(seed): np.asarray(ids, dtype=np.int64)
        for seed, ids in bundle["sample_row_ids"].items()
    }

    logger.info("Agglomerative five-seed stability started")
    logger.info("Spec commit SHA: %s", spec_sha)
    logger.info("Caveats: %s %s", FULL_CAVEAT, CORRECTED_CAVEAT)

    summary_frames: list[pd.DataFrame] = []
    full_frames: list[pd.DataFrame] = []
    corrected_frames: list[pd.DataFrame] = []
    assignment_frames: list[pd.DataFrame] = []

    for weighting in core.WEIGHTINGS:
        cfg = selection["per_weighting"][weighting]
        tuned_cfg = {
            "config_id": str(cfg["config_id"]),
            "linkage": str(cfg["linkage"]),
            "metric": str(cfg["metric"]),
            "k": int(cfg["k"]),
        }
        models = [("tuned", tuned_cfg), ("anchor", dict(ANCHOR_SPEC))]
        summary_df, full_df, corrected_df, assignments_df, _ = compute_stability_for_weighting(
            weighting=weighting,
            representation="main",
            models=models,
            metadata=metadata,
            preprocessing_dir=preprocessing_dir,
            artifact_dir=artifact_dir,
            preprocessing_artifact_dir=preprocessing_artifact_dir,
            sample_ids_by_seed=sample_ids_by_seed,
            logger=logger,
        )
        summary_frames.append(summary_df)
        full_frames.append(full_df)
        corrected_frames.append(corrected_df)
        assignment_frames.append(assignments_df)

    stability_summary = pd.concat(summary_frames, ignore_index=True)
    pairwise_full = pd.concat(full_frames, ignore_index=True)
    pairwise_corrected = pd.concat(corrected_frames, ignore_index=True)
    assignments = assignment_frames[0]
    if len(assignment_frames) > 1:
        # One reference panel serves both weightings; inner-join on row_id produces one wide
        # assignment table with a column for every weighting/role/seed combination.
        for frame in assignment_frames[1:]:
            assignments = assignments.merge(frame, on="row_id", how="inner")

    stability_summary.to_csv(w_dir / "stability_summary.csv", index=False)
    pairwise_full.to_csv(w_dir / "pairwise_ari_full.csv", index=False)
    pairwise_corrected.to_csv(w_dir / "pairwise_ari_overlap_corrected.csv", index=False)
    assignments.to_csv(w_dir / "reference_panel_assignments.csv", index=False)

    logger.info(
        "Stability summary:\n%s",
        stability_summary[
            [
                "weighting",
                "model_role",
                "config_id",
                "k",
                "full_mean",
                "corrected_macro_mean",
                "full_minus_corrected",
            ]
        ].to_string(index=False),
    )

    # --- Phase 5: Apply the locked weighting decision rule ---
    # Weighting decision.
    interp_payload = json.loads(
        (output_dir / "interpretability" / "interpretability_summary.json").read_text(encoding="utf-8")
    )
    decision = core.decide_weighting(stability_summary, interp_payload["per_weighting"])
    decision_payload = {
        "stage": "weighting_decision",
        "rule_notes": {
            "stability_lead": "A weighting leads only if ahead by >= 0.05 in both full-panel and overlap-corrected means.",
            "conflict_or_tie": "If stability winner fails interpretability or comparisons conflict/tie, interpretability decides; final ties default to variance_matched.",
            "full_panel_caveat": FULL_CAVEAT,
            "overlap_correction_caveat": CORRECTED_CAVEAT,
            "adr_included": "Weighting decision uses Main models with ADR included; it is not reopened by the ADR rule.",
        },
        **decision,
        "stability_summary_path": (w_dir / "stability_summary.csv")
        .relative_to(common.PROJECT_ROOT)
        .as_posix(),
        "interpretability_summary_path": (output_dir / "interpretability" / "interpretability_summary.json")
        .relative_to(common.PROJECT_ROOT)
        .as_posix(),
        "environment": versions,
        "spec_commit_sha": spec_sha,
    }
    (w_dir / "weighting_decision.json").write_text(
        json.dumps(common.json_safe(decision_payload), indent=2), encoding="utf-8"
    )
    logger.info(
        "Weighting decision: selected=%s path=%s invoked=%s reasons=%s",
        decision["selected_weighting"],
        decision["decision_path"],
        decision["interpretability"]["invoked"],
        decision["invocation_reasons"],
    )

    # ADR-dominance check on the selected weighting only; non-selected is informational.
    block_df = pd.read_csv(output_dir / "block_diagnostics" / "block_diagnostics.csv")
    ablations_df = pd.read_csv(output_dir / "ablations" / "ablation_results.csv")
    selected_weighting = decision["selected_weighting"]
    adr_by_weighting: dict[str, Any] = {}
    for weighting in core.WEIGHTINGS:
        contrib = float(
            block_df.loc[
                (block_df["weighting"] == weighting) & (block_df["block"] == "ADR"),
                "contribution",
            ].iloc[0]
        )
        ari = float(
            ablations_df.loc[
                (ablations_df["weighting"] == weighting)
                & (ablations_df["representation"] == "no_adr"),
                "ari_vs_main",
            ].iloc[0]
        )
        rule = core.adr_dominance_rule(contrib, ari)
        is_selected = weighting == selected_weighting
        # Only the selected weighting can trigger No-ADR final artifacts; values for the other
        # weighting are still written so reviewers can compare the two ADR decisions.
        adr_by_weighting[weighting] = {
            **rule,
            "is_selected_weighting": bool(is_selected),
            "applies_to_selection": bool(is_selected),
            "informational_only": bool(not is_selected),
            "triggers_removal": bool(is_selected and rule["both_conditions_hold"]),
            "note": (
                "Rule applied to the selected weighting after the weighting decision."
                if is_selected
                else "Informational only; non-selected weighting never triggers removal."
            ),
        }

    # This is only a pointer to where final artifacts will be written; the actual final
    # directory is populated by agglomerative_final, which reuses the no_adr fit if triggered.
    triggered = bool(adr_by_weighting[selected_weighting]["triggers_removal"])
    final_set = "final_no_adr" if triggered else "with_adr"
    final_dir = output_dir / ("final_no_adr" if triggered else "final")
    adr_payload = {
        "stage": "adr_dominance_check",
        "rule": {
            "condition_1": "Contribution_ADR >= 0.30 in selected weighting's deployed Main model",
            "condition_2": "ARI(Main, No-ADR) < 0.60 on seed-42 fitted labels",
            "both_required": True,
            "applies_only_to_selected_weighting": True,
            "non_selected_informational_only": True,
        },
        "selected_weighting": selected_weighting,
        "per_weighting": adr_by_weighting,
        "adr_rule_triggered": triggered,
        "final_artifact_set": final_set,
        "final_artifact_pointer": {
            "artifact_set": final_set,
            "directory": final_dir.relative_to(common.PROJECT_ROOT).as_posix(),
            "model_summary": (final_dir / "model_summary.json")
            .relative_to(common.PROJECT_ROOT)
            .as_posix(),
            "assignments": (final_dir / "assignments.csv")
            .relative_to(common.PROJECT_ROOT)
            .as_posix(),
            "populated_by_stage": "final",
        },
        "notes": (
            "If triggered, final outputs reuse the existing no_adr ablation fit and its "
            "linkage matrix Z. With-ADR grid-search, decision and weighting artifacts stay untouched."
        ),
        "environment": versions,
        "spec_commit_sha": spec_sha,
    }
    (adr_dir / "adr_check.json").write_text(
        json.dumps(common.json_safe(adr_payload), indent=2), encoding="utf-8"
    )
    logger.info(
        "ADR check: selected=%s triggered=%s final_artifact_set=%s per_weighting=%s",
        selected_weighting,
        triggered,
        final_set,
        {
            w: {
                "contribution_adr": adr_by_weighting[w]["contribution_adr"],
                "ari_main_no_adr": adr_by_weighting[w]["ari_main_no_adr"],
                "both": adr_by_weighting[w]["both_conditions_hold"],
                "triggers": adr_by_weighting[w]["triggers_removal"],
            }
            for w in core.WEIGHTINGS
        },
    )

    # --- Phase 6: Write run metadata and return stability, decision and ADR results ---
    elapsed = float(time.perf_counter() - stage_start)
    meta = {
        "stage": "stability_decision_and_adr_check",
        "started_utc": started,
        "finished_utc": common.utc_now(),
        "stage_elapsed_seconds": elapsed,
        "spec_commit_sha": spec_sha,
        "environment": versions,
        "stability": {
            "seeds": core.STABILITY_SEEDS,
            "reference_panel": "seed-42 10,000-row sample",
            "assignment": "nearest centers (mean Euclidean / median Manhattan; ties lowest cluster label)",
            "comparisons": ["tuned", "anchor"],
            "anchor": ANCHOR_SPEC,
            "full_panel_caveat": FULL_CAVEAT,
            "overlap_correction_caveat": CORRECTED_CAVEAT,
        },
        "weighting_decision": decision_payload,
        "adr_check": adr_payload,
        "outputs": {
            "stability_summary": (w_dir / "stability_summary.csv").relative_to(common.PROJECT_ROOT).as_posix(),
            "pairwise_ari_full": (w_dir / "pairwise_ari_full.csv").relative_to(common.PROJECT_ROOT).as_posix(),
            "pairwise_ari_overlap_corrected": (w_dir / "pairwise_ari_overlap_corrected.csv").relative_to(common.PROJECT_ROOT).as_posix(),
            "reference_panel_assignments": (w_dir / "reference_panel_assignments.csv").relative_to(common.PROJECT_ROOT).as_posix(),
            "weighting_decision": (w_dir / "weighting_decision.json").relative_to(common.PROJECT_ROOT).as_posix(),
            "adr_check": (adr_dir / "adr_check.json").relative_to(common.PROJECT_ROOT).as_posix(),
            "run_log": (w_dir / "run.log").relative_to(common.PROJECT_ROOT).as_posix(),
        },
    }
    (w_dir / "run_metadata.json").write_text(
        json.dumps(common.json_safe(meta), indent=2), encoding="utf-8"
    )
    logger.info("Stability + weighting decision + ADR check completed in %.2f s", elapsed)
    return {
        "stability_summary": stability_summary,
        "pairwise_full": pairwise_full,
        "pairwise_corrected": pairwise_corrected,
        "reference_panel_assignments": assignments,
        "decision": decision_payload,
        "adr_check": adr_payload,
        "metadata": meta,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run five-seed stability, weighting decision and ADR check."
    )
    parser.add_argument("--output-dir", type=Path, default=common.MODEL_OUTPUT_DIR)
    parser.add_argument("--artifact-dir", type=Path, default=common.MODEL_ARTIFACT_DIR)
    parser.add_argument("--preprocessing-dir", type=Path, default=common.PREPROCESSING_OUTPUT_DIR)
    args = parser.parse_args(argv)
    result = run_stability(args.output_dir, args.artifact_dir, args.preprocessing_dir)
    print("\nStability summary:")
    print(result["stability_summary"].drop(
        columns=["full_panel_optimism_caveat", "overlap_correction_caveat"]
    ).to_string(index=False))
    print("\nWeighting decision:")
    print(
        f"  selected={result['decision']['selected_weighting']} "
        f"path={result['decision']['decision_path']} "
        f"invoked={result['decision']['interpretability']['invoked']} "
        f"reasons={result['decision']['invocation_reasons']}"
    )
    print("\nADR check:")
    print(
        f"  selected={result['adr_check']['selected_weighting']} "
        f"triggered={result['adr_check']['adr_rule_triggered']} "
        f"final_artifact_set={result['adr_check']['final_artifact_set']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
