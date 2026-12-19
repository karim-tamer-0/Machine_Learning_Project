"""Block diagnostics and deterministic interpretability checklist.

Stage outputs:
- ``block_diagnostics/block_diagnostics.csv`` for both weightings' deployed Main model.
- ``interpretability/interpretability_checks.csv`` with PASS/FAIL/N/A evidence.
- ``interpretability/interpretability_summary.json`` with failing counts and pass flags.

Run from the project root:

    python -m src.clustering.agglomerative_diagnostics
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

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
# Interpretability checks are computed on original booking attributes, not on weighted model
# columns: continuous variables are compared by means, categorical/flag groups by level shares.
CONTINUOUS_ATTRS = ["LeadTime", "ADR", "Adults", "TotalNights"]
SHARE_ATTRS = [
    "HasChildren",
    "HasWeekendNight",
    "ArrivalDateMonth",
    "Meal",
    "MarketSegment",
    "ReservedRoomType",
    "CustomerType",
    "Country",
]
# Tolerance for inclusive threshold comparisons.
EPS = 1e-12


def _pooled_sd(vals_a: np.ndarray, vals_b: np.ndarray) -> float:
    # Two-sample pooled standard deviation with sample (ddof=1) variances. A group with
    # fewer than two rows contributes zero variance instead of producing NaN.
    na = len(vals_a)
    nb = len(vals_b)
    va = float(np.var(vals_a, ddof=1)) if na > 1 else 0.0
    vb = float(np.var(vals_b, ddof=1)) if nb > 1 else 0.0
    denom = na + nb - 2
    if denom <= 0:
        return 0.0
    return float(np.sqrt(((na - 1) * va + (nb - 1) * vb) / denom))


def _continuous_pair_diff(vals_a: np.ndarray, vals_b: np.ndarray) -> dict[str, Any]:
    mean_a = float(np.mean(vals_a))
    mean_b = float(np.mean(vals_b))
    abs_diff = abs(mean_a - mean_b)
    sd = _pooled_sd(vals_a, vals_b)
    if sd == 0.0:
        # With no spread in either group, any non-trivial mean gap is treated as different.
        margin = 0.0
        differs = bool(abs_diff > 1e-12)
    else:
        # A continuous attribute "distinguishes" when the mean gap reaches half a pooled SD.
        margin = INTERPRETABILITY_CONTINUOUS_MARGIN * sd
        differs = bool(abs_diff >= margin - EPS)
    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "abs_diff": abs_diff,
        "pooled_sd": sd,
        "margin": margin,
        "differs": differs,
    }


INTERPRETABILITY_CONTINUOUS_MARGIN = core.INTERPRETABILITY_CONTINUOUS_MARGIN
INTERPRETABILITY_SHARE_MARGIN = core.INTERPRETABILITY_SHARE_MARGIN


def _share_pair_diff(
    shares_a: np.ndarray,
    shares_b: np.ndarray,
    levels: list[str],
    overall_shares: np.ndarray,
) -> dict[str, Any]:
    # `overall_shares` is the whole-sample share of each level; it is used to mark whether a
    # differing level is rare overall (which would make the difference depend on a tiny group).
    diffs = np.abs(shares_a - shares_b)
    max_diff = float(diffs.max())
    differs = bool(max_diff >= INTERPRETABILITY_SHARE_MARGIN - EPS)
    differing_levels = []
    for idx, level in enumerate(levels):
        if diffs[idx] >= INTERPRETABILITY_SHARE_MARGIN - EPS:
            overall = float(overall_shares[idx])
            differing_levels.append(
                {
                    "level": level,
                    "abs_share_diff": float(diffs[idx]),
                    "overall_share": overall,
                    "rare_level": bool(overall < core.RARE_LEVEL_THRESHOLD),
                }
            )
    return {
        "max_abs_share_diff": max_diff,
        "margin": INTERPRETABILITY_SHARE_MARGIN,
        "differs": differs,
        "differing_levels": differing_levels,
    }


def _build_attribute_values(
    sample_ids: np.ndarray,
    profiling: pd.DataFrame,
    grouping_info: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    # Align the profiling table to the sample matrix's row order, then rebuild the derived
    # flags/groupings using the same rules saved in category_grouping.json by preprocessing.
    prof = profiling.set_index("row_id").loc[sample_ids].copy()
    attrs: dict[str, dict[str, Any]] = {}

    # profiling_clean.csv stores the 31 source columns; recreate the three
    # engineered fields used by the feature contract from their raw sources.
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

    for name in CONTINUOUS_ATTRS:
        attrs[name] = {
            "kind": "continuous",
            "values": prof[name].to_numpy(dtype=float),
        }

    def add_share(name: str, values: np.ndarray, levels: list[str]) -> None:
        values = np.asarray(values, dtype=float)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        overall = values.mean(axis=0)
        attrs[name] = {
            "kind": "share",
            "matrix": values,
            "levels": levels,
            "overall_shares": overall,
        }

    add_share("HasChildren", prof["HasChildren"].to_numpy(dtype=float), ["1"])
    add_share("HasWeekendNight", prof["HasWeekendNight"].to_numpy(dtype=float), ["1"])

    month_series = prof["ArrivalDateMonth"].astype(str)
    month_matrix = np.column_stack(
        [(month_series == m).to_numpy(dtype=float) for m in MONTHS_ORDER]
    )
    add_share("ArrivalDateMonth", month_matrix, MONTHS_ORDER)

    meal_map = grouping_info.get("meal_mapping", {})
    meal_series = prof["Meal"].astype(str).replace(meal_map)
    meal_levels = sorted(grouping_info.get("meal_levels", {}).keys()) or sorted(
        meal_series.unique().tolist()
    )
    add_share(
        "Meal",
        np.column_stack([(meal_series == lv).to_numpy(dtype=float) for lv in meal_levels]),
        meal_levels,
    )

    for name in ["MarketSegment", "CustomerType"]:
        series = prof[name].astype(str)
        key = "market_segment_levels" if name == "MarketSegment" else "customer_type_levels"
        levels = sorted(grouping_info.get(key, {}).keys()) or sorted(series.unique().tolist())
        add_share(
            name,
            np.column_stack([(series == lv).to_numpy(dtype=float) for lv in levels]),
            levels,
        )

    raw_room = prof["ReservedRoomType"].astype(str)
    rare_rooms = set(grouping_info.get("rare_room_levels", ["C", "G"]))
    room_series = raw_room.where(~raw_room.isin(rare_rooms), "Other")
    room_levels = sorted(grouping_info.get("room_levels", {}).keys()) or sorted(
        room_series.unique().tolist()
    )
    for lv in room_series.unique():
        if str(lv) not in room_levels:
            room_levels.append(str(lv))
    room_levels = sorted(set(room_levels))
    add_share(
        "ReservedRoomType",
        np.column_stack([(room_series == lv).to_numpy(dtype=float) for lv in room_levels]),
        room_levels,
    )

    raw_country = prof["Country"].astype(str).fillna("Other")
    raw_country = raw_country.replace("nan", "Other")
    top_countries = set(grouping_info.get("top_countries_frequency_order", []))
    country_series = raw_country.where(raw_country.isin(top_countries), "Other")
    country_levels = sorted(grouping_info.get("country_levels", {}).keys()) or sorted(
        country_series.unique().tolist()
    )
    for lv in country_series.unique():
        if str(lv) not in country_levels:
            country_levels.append(str(lv))
    country_levels = sorted(set(country_levels))
    add_share(
        "Country",
        np.column_stack(
            [(country_series == lv).to_numpy(dtype=float) for lv in country_levels]
        ),
        country_levels,
    )

    return attrs


def _attribute_difference(
    attrs: dict[str, dict[str, Any]],
    mask_a: np.ndarray,
    mask_b: np.ndarray,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name, attr in attrs.items():
        if attr["kind"] == "continuous":
            out[name] = {
                "kind": "continuous",
                **_continuous_pair_diff(attr["values"][mask_a], attr["values"][mask_b]),
            }
        else:
            shares_a = attr["matrix"][mask_a].mean(axis=0)
            shares_b = attr["matrix"][mask_b].mean(axis=0)
            out[name] = {
                "kind": "share",
                **_share_pair_diff(
                    shares_a,
                    shares_b,
                    attr["levels"],
                    attr["overall_shares"],
                ),
            }
    return out


def _evidence_text(check: str, info: dict[str, Any]) -> str:
    return json.dumps(common.json_safe(info), sort_keys=True)


def evaluate_interpretability_for_weighting(
    weighting: str,
    labels: np.ndarray,
    attrs: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    labels = np.asarray(labels)
    n_total = len(labels)
    cluster_ids = [int(c) for c in np.unique(labels)]
    masks = {c: labels == c for c in cluster_ids}

    # --- Phase 1: Compare every cluster with the pooled rest and with other clusters ---
    # All pairwise difference tables in both directions (same result, symmetric).
    pairwise: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
    for i, c in enumerate(cluster_ids):
        for c2 in cluster_ids[i + 1 :]:
            diff = _attribute_difference(attrs, masks[c], masks[c2])
            pairwise[(c, c2)] = diff
            pairwise[(c2, c)] = diff

    vs_rest: dict[int, dict[str, dict[str, Any]]] = {}
    for c in cluster_ids:
        vs_rest[c] = _attribute_difference(attrs, masks[c], ~masks[c])

    # --- Phase 2: Identify near-duplicate pairs and evaluate every cluster's check battery ---
    # A pair is a near-duplicate when no attribute differs under the margins above.
    near_duplicate_pairs: list[dict[str, Any]] = []
    for i, c in enumerate(cluster_ids):
        for c2 in cluster_ids[i + 1 :]:
            diff = pairwise[(c, c2)]
            n_diff = sum(1 for v in diff.values() if v["differs"])
            if n_diff == 0:
                near_duplicate_pairs.append({"cluster_a": c, "cluster_b": c2})

    has_adr = "ADR" in attrs
    rows: list[dict[str, Any]] = []
    per_cluster: dict[str, Any] = {}

    for c in cluster_ids:
        mask_c = masks[c]
        n_c = int(mask_c.sum())
        share_c = float(n_c / n_total)
        rest_diff = vs_rest[c]
        # Attributes where this cluster differs from all other bookings pooled together.
        distinguishing = [name for name, info in rest_diff.items() if info["differs"]]

        checks: list[dict[str, Any]] = []

        # 1. Size guard
        size_pass = bool(share_c >= core.MIN_CLUSTER_SHARE - EPS)
        checks.append(
            {
                "check": "size_guard",
                "status": "PASS" if size_pass else "FAIL",
                "evidence": {"cluster_size": n_c, "share": share_c, "threshold": core.MIN_CLUSTER_SHARE},
            }
        )

        # 2. Not a near-duplicate
        near_dup_others = []
        min_pair_diff_attrs = None
        for other in cluster_ids:
            if other == c:
                continue
            diff = pairwise[(c, other)]
            n_diff = sum(1 for v in diff.values() if v["differs"])
            if n_diff == 0:
                near_dup_others.append(other)
            if min_pair_diff_attrs is None or n_diff < min_pair_diff_attrs:
                min_pair_diff_attrs = n_diff
        near_pass = len(near_dup_others) == 0
        checks.append(
            {
                "check": "not_near_duplicate",
                "status": "PASS" if near_pass else "FAIL",
                "evidence": {
                    "near_duplicate_with": near_dup_others,
                    "min_pairwise_distinguishing_attributes": min_pair_diff_attrs,
                },
            }
        )

        # 3. Distinguished on at least two attributes
        two_attr_pass = len(distinguishing) >= 2
        checks.append(
            {
                "check": "at_least_two_distinguishing_attributes",
                "status": "PASS" if two_attr_pass else "FAIL",
                "evidence": {
                    "n_distinguishing_attributes": len(distinguishing),
                    "distinguishing_attributes": distinguishing,
                    "required": 2,
                },
            }
        )

        # 4. Not defined solely by a rare dummy level
        # PASS requires either a distinguishing continuous attribute or at least one
        # distinguishing share attribute whose difference involves a non-rare level.
        has_continuous_distinguishing = any(
            rest_diff[a]["kind"] == "continuous" for a in distinguishing
        )
        share_supporting_nonrare = []
        share_rare_only = []
        for a in distinguishing:
            info = rest_diff[a]
            if info["kind"] != "share":
                continue
            differing_levels = info["differing_levels"]
            nonrare = [lv for lv in differing_levels if not lv["rare_level"]]
            if nonrare:
                share_supporting_nonrare.append(
                    {"attribute": a, "nonrare_levels": [lv["level"] for lv in nonrare]}
                )
            else:
                share_rare_only.append(
                    {"attribute": a, "rare_levels": [lv["level"] for lv in differing_levels]}
                )
        rare_pass = bool(has_continuous_distinguishing or len(share_supporting_nonrare) > 0)
        checks.append(
            {
                "check": "not_defined_solely_by_rare_dummy",
                "status": "PASS" if rare_pass else "FAIL",
                "evidence": {
                    "has_continuous_distinguishing_attribute": has_continuous_distinguishing,
                    "share_attributes_with_nonrare_differing_level": share_supporting_nonrare,
                    "rare_only_distinguishing_share_attributes": share_rare_only,
                    "rare_level_overall_share_threshold": core.RARE_LEVEL_THRESHOLD,
                },
            }
        )

        # 5. Not merely a price band (applicable only when ADR is included)
        if not has_adr:
            checks.append(
                {
                    "check": "not_merely_price_band",
                    "status": "N/A",
                    "evidence": {"reason": "ADR not included in this model"},
                }
            )
        else:
            # condition_a: ADR is the only difference from the pooled rest.
            # condition_b: ADR is the only attribute separating this cluster from some other
            # cluster. Either condition means the cluster is essentially a price band.
            adr_vs_rest = bool(rest_diff["ADR"]["differs"])
            non_adr_vs_rest = [a for a in distinguishing if a != "ADR"]
            condition_a = bool(adr_vs_rest and len(non_adr_vs_rest) == 0)
            only_adr_pairs = []
            for other in cluster_ids:
                if other == c:
                    continue
                diff = pairwise[(c, other)]
                pair_dist = [a for a, v in diff.items() if v["differs"]]
                if pair_dist == ["ADR"]:
                    only_adr_pairs.append(other)
            condition_b = len(only_adr_pairs) > 0
            price_pass = not (condition_a or condition_b)
            checks.append(
                {
                    "check": "not_merely_price_band",
                    "status": "PASS" if price_pass else "FAIL",
                    "evidence": {
                        "condition_a_adr_only_vs_pooled_rest": condition_a,
                        "adr_distinguishing_vs_rest": adr_vs_rest,
                        "non_adr_distinguishing_vs_rest": non_adr_vs_rest,
                        "condition_b_adr_only_pairwise_clusters": only_adr_pairs,
                    },
                }
            )

        failed_checks = [c0["check"] for c0 in checks if c0["status"] == "FAIL"]
        for check in checks:
            rows.append(
                {
                    "weighting": weighting,
                    "cluster": c,
                    "cluster_size": n_c,
                    "cluster_share": share_c,
                    "check": check["check"],
                    "status": check["status"],
                    "evidence": _evidence_text(check["check"], check["evidence"]),
                }
            )
        per_cluster[str(c)] = {
            "cluster_size": n_c,
            "cluster_share": share_c,
            "passes": len(failed_checks) == 0,
            "failed_checks": failed_checks,
            "distinguishing_attributes_vs_pooled_rest": distinguishing,
        }

    # --- Phase 3: Aggregate failing clusters, check counts and pass/fail summary ---
    failing_clusters = sorted(
        int(c) for c in cluster_ids if len(per_cluster[str(c)]["failed_checks"]) > 0
    )
    failing_checks = int(sum(1 for row in rows if row["status"] == "FAIL"))
    check_fail_counts: dict[str, int] = {}
    check_status_counts: dict[str, dict[str, int]] = {}
    for row in rows:
        check_fail_counts.setdefault(row["check"], 0)
        check_status_counts.setdefault(row["check"], {})
        check_status_counts[row["check"]][row["status"]] = (
            check_status_counts[row["check"]].get(row["status"], 0) + 1
        )
        if row["status"] == "FAIL":
            check_fail_counts[row["check"]] += 1

    summary = {
        "weighting": weighting,
        # A weighting passes only if every cluster passes all checks and no pair of clusters
        # is indistinguishable on the attribute margins.
        "passes": bool(failing_checks == 0 and len(near_duplicate_pairs) == 0),
        "failing_clusters": len(failing_clusters),
        "failing_cluster_ids": failing_clusters,
        "failing_checks": failing_checks,
        "check_fail_counts": check_fail_counts,
        "check_status_counts": check_status_counts,
        "near_duplicate_pairs": near_duplicate_pairs,
        "n_clusters": len(cluster_ids),
        "per_cluster": per_cluster,
    }
    return rows, summary


def _build_block_diagnostics(
    output_dir: Path,
    preprocessing_dir: Path,
    metadata: dict[str, Any],
    selection: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    rows: list[pd.DataFrame] = []
    labels_by_weighting: dict[str, np.ndarray] = {}
    for weighting in core.WEIGHTINGS:
        cfg = selection["per_weighting"][weighting]
        config_id = str(cfg["config_id"])
        k = int(cfg["k"])
        # Use the saved seed-42 tree's fitted labels (cut to k), not full-population nearest-
        # center labels, because interpretability describes the clusters actually fitted.
        row_ids, X = common.load_sample_matrix(
            preprocessing_dir, metadata, weighting=weighting, representation="main"
        )
        Z = np.load(
            common.MODEL_ARTIFACT_DIR
            / "linkage"
            / weighting
            / f"{config_id}_Z.npy"
        )
        labels = core.cut_tree_all_k(Z, [k], expected_n=len(row_ids))[0][k]
        labels_by_weighting[weighting] = labels
        entry = metadata["matrices"][weighting]["main"]
        diag = core.compute_block_diagnostics(
            X, labels, entry["feature_columns"], entry["blocks"]
        )
        diag.insert(0, "weighting", weighting)
        diag.insert(1, "config_id", config_id)
        diag.insert(2, "k", k)
        diag["artifact_set"] = "with_adr"
        rows.append(diag)
    return pd.concat(rows, ignore_index=True), labels_by_weighting


def run_diagnostics(
    output_dir: Path = common.MODEL_OUTPUT_DIR,
    artifact_dir: Path = common.MODEL_ARTIFACT_DIR,
    preprocessing_dir: Path = common.PREPROCESSING_OUTPUT_DIR,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    preprocessing_dir = Path(preprocessing_dir)
    # --- Phase 1: Set up output paths, logging and load locked upstream metadata ---
    started = common.utc_now()
    stage_start = time.perf_counter()
    block_dir = output_dir / "block_diagnostics"
    interp_dir = output_dir / "interpretability"
    block_dir.mkdir(parents=True, exist_ok=True)
    interp_dir.mkdir(parents=True, exist_ok=True)

    logger = common.setup_logger(
        interp_dir / "run.log", logger_name="agglomerative.diagnostics"
    )
    versions = common.environment_versions()
    spec_sha = common.spec_commit_sha()
    metadata = common.load_preprocessing_metadata(preprocessing_dir)
    selection = json.loads(
        (output_dir / "grid_search" / "grid_search_selection.json").read_text(encoding="utf-8")
    )
    grouping_info = json.loads(
        (preprocessing_dir / "category_grouping.json").read_text(encoding="utf-8")
    )

    logger.info("Agglomerative block diagnostics + interpretability started")
    logger.info("Spec commit SHA: %s", spec_sha)

    # --- Phase 2: Compute and validate block sum-of-squares diagnostics ---
    block_df, labels_by_weighting = _build_block_diagnostics(
        output_dir, preprocessing_dir, metadata, selection
    )
    block_df.to_csv(block_dir / "block_diagnostics.csv", index=False)
    for weighting in core.WEIGHTINGS:
        sub = block_df.loc[block_df["weighting"] == weighting]
        total_contrib = float(sub["contribution"].sum())
        logger.info(
            "Block diagnostics %s: blocks=%d, sum(Contribution)=%.12f, "
            "Contribution_ADR=%.6f",
            weighting,
            len(sub),
            total_contrib,
            float(sub.loc[sub["block"] == "ADR", "contribution"].iloc[0]),
        )
        if abs(total_contrib - 1.0) > 1e-9:
            raise ValueError(f"Block contributions do not sum to 1 for {weighting}")

    # --- Phase 3: Build attribute shares and run the locked interpretability checks ---
    # Interpretability attribute table for the shared seed-42 reference sample.
    # Sample row ids/order are shared across weightings, so reading them from one matrix suffices.
    sample_ids, _ = common.load_sample_matrix(
        preprocessing_dir, metadata, weighting="norm_based", representation="main"
    )
    profiling = pd.read_csv(preprocessing_dir / "profiling_clean.csv")
    attrs = _build_attribute_values(sample_ids, profiling, grouping_info)

    all_check_rows: list[dict[str, Any]] = []
    interp_summary: dict[str, Any] = {}
    for weighting in core.WEIGHTINGS:
        labels = labels_by_weighting[weighting]
        rows, summary = evaluate_interpretability_for_weighting(weighting, labels, attrs)
        all_check_rows.extend(rows)
        interp_summary[weighting] = summary
        logger.info(
            "Interpretability %s: passes=%s, failing_clusters=%d, failing_checks=%d, "
            "near_duplicate_pairs=%s",
            weighting,
            summary["passes"],
            summary["failing_clusters"],
            summary["failing_checks"],
            summary["near_duplicate_pairs"],
        )

    # --- Phase 4: Persist check rows, per-weighting summary and run metadata ---
    checks_df = pd.DataFrame(all_check_rows)
    checks_df.to_csv(interp_dir / "interpretability_checks.csv", index=False)
    summary_payload = {
        "stage": "interpretability",
        "evaluated_on": "seed-42 10,000-row Main fitted labels per weighting, in original units",
        "thresholds": {
            "size_guard_min_share": core.MIN_CLUSTER_SHARE,
            "share_margin": core.INTERPRETABILITY_SHARE_MARGIN,
            "continuous_margin_pooled_sd": core.INTERPRETABILITY_CONTINUOUS_MARGIN,
            "rare_level_overall_share_lt": core.RARE_LEVEL_THRESHOLD,
        },
        "attribute_universe": {
            "continuous": CONTINUOUS_ATTRS,
            "share": SHARE_ATTRS,
            "note": "Original variables/attributes; one-hot levels are levels within a share attribute.",
        },
        "per_weighting": interp_summary,
        "environment": versions,
        "spec_commit_sha": spec_sha,
    }
    (interp_dir / "interpretability_summary.json").write_text(
        json.dumps(common.json_safe(summary_payload), indent=2), encoding="utf-8"
    )

    elapsed = float(time.perf_counter() - stage_start)
    meta = {
        "stage": "diagnostics_and_interpretability",
        "started_utc": started,
        "finished_utc": common.utc_now(),
        "stage_elapsed_seconds": elapsed,
        "spec_commit_sha": spec_sha,
        "outputs": {
            "block_diagnostics": (block_dir / "block_diagnostics.csv").relative_to(common.PROJECT_ROOT).as_posix(),
            "interpretability_checks": (interp_dir / "interpretability_checks.csv").relative_to(common.PROJECT_ROOT).as_posix(),
            "interpretability_summary": (interp_dir / "interpretability_summary.json").relative_to(common.PROJECT_ROOT).as_posix(),
        },
        "interpretability": {
            w: {
                "passes": interp_summary[w]["passes"],
                "failing_clusters": interp_summary[w]["failing_clusters"],
                "failing_checks": interp_summary[w]["failing_checks"],
            }
            for w in core.WEIGHTINGS
        },
    }
    (interp_dir / "run_metadata.json").write_text(
        json.dumps(common.json_safe(meta), indent=2), encoding="utf-8"
    )
    logger.info("Block diagnostics + interpretability completed in %.2f s", elapsed)
    return {
        "block_diagnostics": block_df,
        "interpretability_checks": checks_df,
        "interpretability_summary": interp_summary,
        "metadata": meta,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run block diagnostics and interpretability checks.")
    parser.add_argument("--output-dir", type=Path, default=common.MODEL_OUTPUT_DIR)
    parser.add_argument("--artifact-dir", type=Path, default=common.MODEL_ARTIFACT_DIR)
    parser.add_argument("--preprocessing-dir", type=Path, default=common.PREPROCESSING_OUTPUT_DIR)
    args = parser.parse_args(argv)
    result = run_diagnostics(args.output_dir, args.artifact_dir, args.preprocessing_dir)
    print("\nBlock diagnostics (Contribution):")
    print(
        result["block_diagnostics"].pivot(
            index="block", columns="weighting", values="contribution"
        ).to_string()
    )
    print("\nInterpretability summary:")
    for w, s in result["interpretability_summary"].items():
        print(f"  {w}: passes={s['passes']} failing_clusters={s['failing_clusters']} failing_checks={s['failing_checks']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
