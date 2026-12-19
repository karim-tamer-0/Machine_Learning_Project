"""Deterministic preprocessing for the agglomerative clustering experiment.

This module implements the agreed preprocessing specification for Task C:

* booking-time feature contract with excluded columns kept aside for profiling;
* full-row deduplication followed by rule-based cleaning and feature-key dedup;
* capped numeric features, predeclared transform selection, numeric scaling;
* category grouping, two block-weighting variants, four representations;
* fixed 10k seed-42 sample plus stability draws (seeds 42..46);
* block-variance diagnostics and saved matrices/metadata.

Run from the project root:

    python -m src.Preprocessing.Clustering.agglomerative_preprocessing

The input defaults to ``data/H2.csv`` (byte-identical to the original H2 file).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "H2.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "Clustering" / "agglomerative" / "preprocessing"
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "clustering" / "agglomerative" / "preprocessing"

SOURCE_COLUMNS = [
    "IsCanceled",
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateMonth",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "ReservedRoomType",
    "AssignedRoomType",
    "BookingChanges",
    "DepositType",
    "Agent",
    "Company",
    "DaysInWaitingList",
    "CustomerType",
    "ADR",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
    "ReservationStatus",
    "ReservationStatusDate",
]

# Non-booking-time/post-booking columns are excluded from clustering features but remain in
# profiling_clean.csv for description and after-the-fact checks only.
EXCLUDED_COLUMNS = [
    "IsCanceled",
    "ReservationStatus",
    "ReservationStatusDate",
    "BookingChanges",
    "AssignedRoomType",
    "TotalOfSpecialRequests",
    "DepositType",
    "DistributionChannel",
    "DaysInWaitingList",
    "Agent",
    "Company",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "RequiredCarParkingSpaces",
    "ArrivalDateYear",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
]

COMMON_DEDUPE_KEY = [
    "LeadTime",
    "ADR",
    "Adults",
    "HasChildren",
    "TotalNights",
    "HasWeekendNight",
    "ArrivalDateMonth",
    "Meal",
    "MarketSegment",
    "ReservedRoomType",
    "CustomerType",
    "Country",
]

NUMERIC_FEATURES = ["LeadTime", "ADR", "Adults", "TotalNights"]
FLAG_FEATURES = ["HasChildren", "HasWeekendNight"]
CATEGORICAL_BLOCKS = ["Meal", "MarketSegment", "ReservedRoomType", "CustomerType", "Country"]
WEIGHTINGS = ["norm_based", "variance_matched"]
REPRESENTATIONS = ["main", "no_adr", "no_customer_type", "is_prt"]

MONTHS = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}

# Predeclared preprocessing and sampling choices. Keep these fixed before inspecting
# clustering scores so transforms, caps and sample sizes are not tuned to the result.
CAP_PERCENTILE = 0.99
TOTAL_NIGHTS_CAP = 14.0
RARE_ROOM_THRESHOLD = 0.01
TOP_N_COUNTRIES = 15
MEAL_MAPPING = {"FB": "HB"}
ACCEPTABLE_ABS_SKEW = 0.5
TRANSFORM_PREFERENCE = {"sqrt": 0, "yeo_johnson": 1, "log1p": 2}

SAMPLE_SIZE = 10_000
STABILITY_SEEDS = [42, 43, 44, 45, 46]
PRIMARY_SEED = 42
REFERENCE_SEED = 42

EXPECTED_FINAL_ROWS = 49_859


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    """Convert pandas/numpy scalars to JSON-serializable Python values."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def _skew(values: np.ndarray) -> float:
    return float(pd.Series(np.asarray(values, dtype=float)).skew())


# ---------------------------------------------------------------------------
# Loading, cleaning, deduplication
# ---------------------------------------------------------------------------


def load_source_table(path: Path = DEFAULT_INPUT) -> pd.DataFrame:
    """Load H2 and strip whitespace from string columns and column names."""
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    # The locked 31-column order is checked exactly, not just by set membership, so column
    # positions and later concatenations stay consistent across runs.
    if list(df.columns) != SOURCE_COLUMNS:
        missing = sorted(set(SOURCE_COLUMNS) - set(df.columns))
        extra = sorted(set(df.columns) - set(SOURCE_COLUMNS))
        raise ValueError(f"Unexpected H2 schema. Missing={missing}; extra={extra}")

    string_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in string_cols:
        df[col] = df[col].astype("string").str.strip()
    return df


def clean_and_deduplicate(
    raw: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run the predeclared cleaning waterfall and feature-key deduplication."""
    df = raw.copy()
    steps: list[dict[str, Any]] = []

    # `remove` always records before/after counts, building the auditable cleaning waterfall.
    def record(step: str, before: int, removed: int, remaining: int, notes: str = "") -> None:
        steps.append(
            {
                "step_order": len(steps),
                "step": step,
                "rows_before": int(before),
                "rows_removed": int(removed),
                "rows_remaining": int(remaining),
                "notes": notes,
            }
        )

    def remove(mask: pd.Series, step: str, notes: str = "") -> None:
        nonlocal df
        before = len(df)
        removed = int(mask.sum())
        df = df.loc[~mask].reset_index(drop=True)
        record(step, before, removed, len(df), notes)

    # --- Phase 1: Run the predeclared cleaning waterfall with audited counts ---
    record("Load source H2", len(df), 0, len(df), "Whitespace-stripped source table.")

    # 1. Full-row deduplication on the normalized source table.
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    record(
        "Remove full-row duplicates",
        before,
        before - len(df),
        len(df),
        "Exact duplicates across all 31 source columns after whitespace stripping.",
    )

    # Numeric validation/conversion.
    for col in [
        "LeadTime",
        "Children",
        "Adults",
        "Babies",
        "StaysInWeekendNights",
        "StaysInWeekNights",
        "ADR",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    missing_children = int(df["Children"].isna().sum())
    df["Children"] = df["Children"].fillna(0)
    record(
        "Fill missing Children with 0",
        len(df),
        0,
        len(df),
        f"Filled {missing_children} missing Children values; no rows removed.",
    )

    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    guests = df["Adults"] + df["Children"] + df["Babies"]

    remove(df["TotalNights"] == 0, "Remove zero-night rows", "TotalNights == 0.")

    # Recompute the guest mask after dropping zero-night rows so its index aligns with the
    # reset dataframe.
    guests = df["Adults"] + df["Children"] + df["Babies"]
    remove(guests == 0, "Remove zero-guest rows", "Adults + Children + Babies == 0.")

    adults_le_zero = df["Adults"] <= 0
    family_rows = int((adults_le_zero & ((df["Children"] + df["Babies"]) > 0)).sum())
    remove(
        adults_le_zero,
        "Remove Adults <= 0",
        f"{family_rows} of the removed rows had Children + Babies > 0.",
    )

    remove(
        df["MarketSegment"] == "Undefined",
        "Remove MarketSegment Undefined",
        "Removed the two undefined market-segment records.",
    )

    remove(
        np.isclose(df["ADR"].to_numpy(dtype=float), 5400.0),
        "Remove ADR == 5400 error",
        "Removed the ADR = 5400 data-entry error.",
    )

    # --- Phase 2: Derive flags, deduplicate on the feature key and assign stable row ids ---
    # Derived features. These are created before feature-key deduplication.
    df["HasChildren"] = ((df["Children"] + df["Babies"]) > 0).astype(int)
    df["HasWeekendNight"] = (df["StaysInWeekendNights"] > 0).astype(int)

    before = len(df)
    df = df.drop_duplicates(subset=COMMON_DEDUPE_KEY, keep="first").reset_index(drop=True)
    record(
        "Feature-key deduplication",
        before,
        before - len(df),
        len(df),
        "Duplicates on final raw/engineered clustering key, before capping/encoding.",
    )

    # Row identities are assigned only after deduplication/filtering, so row_id is a stable
    # 0..n-1 key shared by all downstream weights, representations and sample draws.
    df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))
    keep_columns = ["row_id"] + SOURCE_COLUMNS + ["TotalNights", "HasChildren", "HasWeekendNight"]
    df = df[keep_columns]

    waterfall = pd.DataFrame(steps)
    details = {
        "missing_children_filled": missing_children,
        "adults_le_zero_family_rows_removed": family_rows,
        "final_rows": int(len(df)),
        "dedupe_key": COMMON_DEDUPE_KEY,
    }
    return df, waterfall, details


# ---------------------------------------------------------------------------
# Capping and transforms
# ---------------------------------------------------------------------------


def select_transform(skew_table: pd.DataFrame) -> str:
    """Apply the predeclared skewness-first transform selection rule.

    Among selectable candidates, choose |skew| <= 0.5. If more than one is
    acceptable, prefer sqrt, then Yeo-Johnson, then log1p. If none is
    acceptable, choose the smallest |skew|. Reference-only rows are ignored.
    """
    candidates = skew_table.loc[skew_table["selectable"].astype(bool)].copy()
    if candidates.empty:
        raise ValueError("No selectable transform candidates were supplied.")

    acceptable = candidates.loc[candidates["acceptable"].astype(bool)]
    if not acceptable.empty:
        acceptable = acceptable.sort_values(
            ["preference_rank", "abs_skewness", "candidate"], kind="mergesort"
        )
        return str(acceptable.iloc[0]["candidate"])

    candidates = candidates.sort_values(
        ["abs_skewness", "preference_rank", "candidate"], kind="mergesort"
    )
    return str(candidates.iloc[0]["candidate"])


def _transform_skew_table(
    feature: str,
    values: np.ndarray,
    cap: float,
    cap_basis: str,
) -> tuple[pd.DataFrame, str, PowerTransformer, dict[str, np.ndarray]]:
    values = np.asarray(values, dtype=float)
    capped = np.minimum(values, cap)
    rows_above_cap = int((values > cap).sum())

    # Compute all three candidate transforms on the capped values, including the reference
    # identity row for reporting. Selection uses only selectable (non-reference) rows.
    yj = PowerTransformer(method="yeo-johnson", standardize=False)
    yj_values = yj.fit_transform(capped.reshape(-1, 1)).ravel()
    candidate_arrays = {
        "sqrt": np.sqrt(capped),
        "yeo_johnson": yj_values,
        "log1p": np.log1p(capped),
    }

    rows: list[dict[str, Any]] = []

    def add_row(
        candidate: str,
        array: np.ndarray,
        selectable: bool,
        preference_rank: float,
        note: str = "",
    ) -> None:
        skewness = _skew(array)
        rows.append(
            {
                "feature": feature,
                "cap_value": float(cap),
                "cap_basis": cap_basis,
                "rows_above_cap": rows_above_cap,
                "candidate": candidate,
                "preference_rank": preference_rank,
                "selectable": bool(selectable),
                "skewness": skewness,
                "abs_skewness": abs(skewness),
                "acceptable": bool(abs(skewness) <= ACCEPTABLE_ABS_SKEW),
                "yeo_johnson_lambda": (
                    float(yj.lambdas_[0]) if candidate == "yeo_johnson" else np.nan
                ),
                "note": note,
            }
        )

    add_row(
        "capped_identity",
        capped,
        selectable=False,
        preference_rank=np.nan,
        note="Reference only; not a transform candidate.",
    )
    for candidate in ("sqrt", "yeo_johnson", "log1p"):
        add_row(candidate, candidate_arrays[candidate], selectable=True, preference_rank=float(TRANSFORM_PREFERENCE[candidate]))

    table = pd.DataFrame(rows)
    selected = select_transform(table)
    table["selected"] = table["candidate"].eq(selected) & table["selectable"]
    return table, selected, yj, candidate_arrays


@dataclass
class TransformResult:
    table: pd.DataFrame
    selected: dict[str, str]
    caps: dict[str, float]
    details: dict[str, Any]
    transformer_map: dict[str, PowerTransformer]
    transformed_arrays: dict[str, np.ndarray]


def build_transforms(clean: pd.DataFrame) -> TransformResult:
    lead_values = clean["LeadTime"].to_numpy(dtype=float)
    adr_values = clean["ADR"].to_numpy(dtype=float)
    nights_values = clean["TotalNights"].to_numpy(dtype=float)

    # Caps come from the cleaned population (99th percentile for LeadTime/ADR, fixed 14-night
    # cap for TotalNights). ADR is only capped; LeadTime and TotalNights also get the
    # predeclared skew-based transform, and Adults is used as-is.
    lead_cap = float(np.quantile(lead_values, CAP_PERCENTILE))
    adr_cap = float(np.quantile(adr_values, CAP_PERCENTILE))
    nights_cap = float(TOTAL_NIGHTS_CAP)

    lead_table, lead_selected, lead_yj, lead_arrays = _transform_skew_table(
        "LeadTime", lead_values, lead_cap, f"{CAP_PERCENTILE:.2f} quantile"
    )
    nights_table, nights_selected, nights_yj, nights_arrays = _transform_skew_table(
        "TotalNights", nights_values, nights_cap, "fixed long-stay cap at 14 nights"
    )

    table = pd.concat([lead_table, nights_table], ignore_index=True)
    selected = {"LeadTime": lead_selected, "TotalNights": nights_selected}
    caps = {"LeadTime": lead_cap, "ADR": adr_cap, "TotalNights": nights_cap}

    details: dict[str, Any] = {
        "acceptable_abs_skew": ACCEPTABLE_ABS_SKEW,
        "preference_order": list(TRANSFORM_PREFERENCE),
        "rule": (
            "Compute capped skewness for sqrt, Yeo-Johnson and log1p. Accept |skew| <= 0.5; "
            "if multiple candidates are acceptable, prefer sqrt then Yeo-Johnson then log1p; "
            "otherwise choose the smallest |skew|. Chosen before any clustering score."
        ),
        "caps": caps,
        "rows_above_cap": {
            "LeadTime": int((lead_values > lead_cap).sum()),
            "ADR": int((adr_values > adr_cap).sum()),
            "TotalNights": int((nights_values > nights_cap).sum()),
        },
        "selected": selected,
        "yeo_johnson_lambdas": {
            "LeadTime": float(lead_yj.lambdas_[0]),
            "TotalNights": float(nights_yj.lambdas_[0]),
        },
    }
    transformer_map = {"TotalNights": nights_yj, "LeadTime": lead_yj}
    transformed_arrays = {
        "LeadTime": lead_arrays[lead_selected],
        "ADR": np.minimum(adr_values, adr_cap),
        "Adults": clean["Adults"].to_numpy(dtype=float),
        "TotalNights": nights_arrays[nights_selected],
    }
    return TransformResult(
        table=table,
        selected=selected,
        caps=caps,
        details=details,
        transformer_map=transformer_map,
        transformed_arrays=transformed_arrays,
    )


def build_numeric_scaled(
    clean: pd.DataFrame,
    transform_result: TransformResult,
) -> tuple[pd.DataFrame, StandardScaler]:
    raw_numeric = pd.DataFrame(
        {feature: transform_result.transformed_arrays[feature] for feature in NUMERIC_FEATURES}
    )
    # Standardize on the full cleaned population, not on the 10k clustering sample, so every
    # weighting/representation and the live encoder share one consistent numeric scale.
    scaler = StandardScaler()
    scaled = scaler.fit_transform(raw_numeric.to_numpy(dtype=float))
    numeric_scaled = pd.DataFrame(scaled, columns=NUMERIC_FEATURES)
    numeric_scaled.insert(0, "row_id", clean["row_id"].to_numpy())
    return numeric_scaled, scaler


# ---------------------------------------------------------------------------
# Category grouping, month features, flags
# ---------------------------------------------------------------------------


def group_categories(clean: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    grouped = pd.DataFrame({"row_id": clean["row_id"].to_numpy()})

    grouped["Meal"] = clean["Meal"].astype("string").replace(MEAL_MAPPING)
    grouped["MarketSegment"] = clean["MarketSegment"].astype("string")
    grouped["CustomerType"] = clean["CustomerType"].astype("string")

    # Room levels below the 1% share threshold are collapsed into a synthetic "Other" bucket.
    room_share = clean["ReservedRoomType"].astype("string").value_counts(normalize=True)
    rare_rooms = sorted(room_share.loc[room_share < RARE_ROOM_THRESHOLD].index.tolist())
    kept_rooms = room_share.loc[room_share >= RARE_ROOM_THRESHOLD].index
    grouped["ReservedRoomType"] = (
        clean["ReservedRoomType"]
        .astype("string")
        .where(clean["ReservedRoomType"].astype("string").isin(kept_rooms), "Other")
    )

    # Keep the 15 most frequent countries by frequency order; all other/missing countries
    # become "Other". Country levels are sorted later for matrix columns, while this saved
    # frequency order is used by the live dropdown.
    country_filled = clean["Country"].astype("string").fillna("__MISSING__")
    top_countries_freq_order = (
        country_filled.value_counts().head(TOP_N_COUNTRIES).index.tolist()
    )
    grouped["Country"] = (
        country_filled.where(country_filled.isin(top_countries_freq_order), "Other")
    )
    grouped["IsPRT"] = (clean["Country"].astype("string") == "PRT").fillna(False).astype(int)

    shares: dict[str, dict[str, float]] = {}
    for block in ["Meal", "MarketSegment", "ReservedRoomType", "CustomerType", "Country"]:
        counts = grouped[block].value_counts(normalize=True).sort_index()
        shares[block] = {str(level): float(value) for level, value in counts.items()}

    missing_country_count = int(clean["Country"].isna().sum())
    info: dict[str, Any] = {
        "meal_mapping": MEAL_MAPPING,
        "meal_levels": shares["Meal"],
        "market_segment_levels": shares["MarketSegment"],
        "customer_type_levels": shares["CustomerType"],
        "rare_room_threshold": RARE_ROOM_THRESHOLD,
        "rare_room_levels": rare_rooms,
        "room_levels": shares["ReservedRoomType"],
        "top_n_countries": TOP_N_COUNTRIES,
        "top_countries_frequency_order": top_countries_freq_order,
        "country_levels": shares["Country"],
        "missing_country_mapped_to_other": missing_country_count,
        "is_prt_share": float(grouped["IsPRT"].mean()),
    }
    return grouped, {"shares": shares, "info": info}


def build_month_features(clean: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    month_number = pd.to_numeric(
        clean["ArrivalDateMonth"].astype("string").map(MONTHS), errors="coerce"
    )
    if month_number.isna().any():
        raise ValueError("ArrivalDateMonth contains missing or unknown month names.")
    # Months are cyclical, so represent them by sin/cos at equal angle spacing. The variances
    # are saved so norm_based (fixed 1/sqrt(2) per column) and variance_matched (block variance 1)
    # can weight this pair consistently later.
    angle = 2.0 * np.pi * (month_number.to_numpy(dtype=float) - 1.0) / 12.0
    month_df = pd.DataFrame(
        {
            "row_id": clean["row_id"].to_numpy(),
            "month_sin": np.sin(angle),
            "month_cos": np.cos(angle),
        }
    )
    var_sin = float(np.var(month_df["month_sin"].to_numpy(), ddof=0))
    var_cos = float(np.var(month_df["month_cos"].to_numpy(), ddof=0))
    stats = {
        "var_sin": var_sin,
        "var_cos": var_cos,
        "var_sum": var_sin + var_cos,
        "norm_weight_each": float(1.0 / np.sqrt(2.0)),
        "variance_matched_weight_each": float(1.0 / np.sqrt(var_sin + var_cos)),
    }
    return month_df, stats


def build_flags(clean: pd.DataFrame, grouped: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "row_id": clean["row_id"].to_numpy(),
            "HasChildren": clean["HasChildren"].to_numpy(dtype=int),
            "HasWeekendNight": clean["HasWeekendNight"].to_numpy(dtype=int),
            "IsPRT": grouped["IsPRT"].to_numpy(dtype=int),
        }
    )


# ---------------------------------------------------------------------------
# Weighting, matrices, block variance table
# ---------------------------------------------------------------------------


def block_weights(block: str, weighting: str, shares: dict[str, dict[str, float]], month_stats: dict[str, float]) -> tuple[float, dict[str, float]]:
    """Return (weight per column, level shares) for a categorical block."""
    if block == "month_pair":
        stats = month_stats
        if weighting == "norm_based":
            weight = float(1.0 / np.sqrt(2.0))
        elif weighting == "variance_matched":
            weight = float(1.0 / np.sqrt(stats["var_sum"]))
        else:
            raise ValueError(f"Unknown weighting: {weighting}")
        return weight, {}

    p = shares[block]
    if weighting == "norm_based":
        # Equal total weight per block: each of d levels receives 1/sqrt(d), making the
        # block's expected one-hot norm independent of how many categories it has.
        return float(1.0 / np.sqrt(len(p))), p
    if weighting == "variance_matched":
        # Under independent Bernoulli(p_j) indicators, sum(w^2 p_j(1-p_j)) = w^2(1 - sum p^2).
        # Choosing w = 1/sqrt(1 - sum p^2) gives every categorical block variance 1.
        denom = 1.0 - float(sum(v * v for v in p.values()))
        if denom <= 0:
            raise ValueError(f"Block {block!r} has zero variance.")
        return float(1.0 / np.sqrt(denom)), p
    raise ValueError(f"Unknown weighting: {weighting}")


def build_matrix(
    weighting: str,
    representation: str,
    numeric_scaled: pd.DataFrame,
    flags: pd.DataFrame,
    month_df: pd.DataFrame,
    grouped: pd.DataFrame,
    shares: dict[str, dict[str, float]],
    month_stats: dict[str, float],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build one weighted representation with a single stable row order."""
    if weighting not in WEIGHTINGS:
        raise ValueError(f"Unknown weighting: {weighting}")
    if representation not in REPRESENTATIONS:
        raise ValueError(f"Unknown representation: {representation}")

    features = pd.DataFrame({"row_id": numeric_scaled["row_id"].to_numpy()})
    blocks: list[dict[str, Any]] = []

    # Numeric standardized features.
    num_cols = [
        col
        for col in NUMERIC_FEATURES
        if not (representation == "no_adr" and col == "ADR")
    ]
    for col in num_cols:
        values = numeric_scaled[col].to_numpy(dtype=float)
        features[col] = values
        blocks.append(
            {
                "name": col,
                "type": "numeric_standardized",
                "columns": [col],
                "weight_per_column": 1.0,
                "block_variance": float(np.var(values, ddof=0)),
            }
        )

    # 0/1 flags, intentionally unscaled in both weightings.
    # `is_prt` keeps only this single Portugal flag in place of the full country block.
    flag_cols = ["HasChildren", "HasWeekendNight"]
    if representation == "is_prt":
        flag_cols.append("IsPRT")
    for col in flag_cols:
        values = flags[col].to_numpy(dtype=float)
        features[col] = values
        p = float(np.mean(values))
        blocks.append(
            {
                "name": col,
                "type": "binary_flag_unscaled",
                "columns": [col],
                "weight_per_column": 1.0,
                "block_variance": float(p * (1.0 - p)),
            }
        )

    # Cyclic month pair.
    month_weight, _ = block_weights("month_pair", weighting, shares, month_stats)
    month_sin = month_df["month_sin"].to_numpy(dtype=float) * month_weight
    month_cos = month_df["month_cos"].to_numpy(dtype=float) * month_weight
    features["month_sin"] = month_sin
    features["month_cos"] = month_cos
    blocks.append(
        {
            "name": "month_pair",
            "type": "cyclic_pair",
            "columns": ["month_sin", "month_cos"],
            "weight_per_column": month_weight,
            "block_variance": float(
                month_weight**2 * (month_stats["var_sin"] + month_stats["var_cos"])
            ),
        }
    )

    # One-hot categorical blocks (all d levels, no reference dropped).
    # Ablations drop a whole block rather than merely zeroing its weights so representation
    # differences are visible as a different feature space and variance total.
    cat_blocks = ["Meal", "MarketSegment", "ReservedRoomType", "CustomerType", "Country"]
    if representation == "no_customer_type":
        cat_blocks = [b for b in cat_blocks if b != "CustomerType"]
    if representation == "is_prt":
        cat_blocks = [b for b in cat_blocks if b != "Country"]

    for block in cat_blocks:
        p = shares[block]
        levels = sorted(p.keys())
        d = len(levels)
        if d < 2:
            raise ValueError(f"Categorical block {block!r} has fewer than two levels.")
        weight, _ = block_weights(block, weighting, shares, month_stats)
        column_names: list[str] = []
        for level in levels:
            col_name = f"{block}_{level}"
            values = (
                (grouped[block].astype("string") == level).astype(float).to_numpy()
                * weight
            )
            features[col_name] = values
            column_names.append(col_name)
        # Variance_matched deliberately normalizes each categorical block to variance 1;
        # norm_based leaves variance = (1 - sum p^2)/d, which depends on the level shares.
        sum_p_sq = float(sum(v * v for v in p.values()))
        if weighting == "norm_based":
            block_var = (1.0 - sum_p_sq) / d
        else:
            block_var = 1.0
        blocks.append(
            {
                "name": block,
                "type": "categorical_one_hot",
                "columns": column_names,
                "weight_per_column": float(weight),
                "block_variance": float(block_var),
                "d": d,
                "sum_p_sq": sum_p_sq,
            }
        )

    feature_columns = [c for c in features.columns if c != "row_id"]
    values = features[feature_columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite value produced for {weighting}/{representation}.")

    metadata = {
        "weighting": weighting,
        "representation": representation,
        "n_rows": int(len(features)),
        "n_features": int(len(feature_columns)),
        "feature_columns": feature_columns,
        "blocks": blocks,
    }
    return features, metadata


def build_block_variance_table(
    numeric_scaled: pd.DataFrame,
    flags: pd.DataFrame,
    month_stats: dict[str, float],
    shares: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """Create the block-variance table accepted in the specification."""
    rows: list[dict[str, Any]] = []

    for feature in NUMERIC_FEATURES:
        var = float(np.var(numeric_scaled[feature].to_numpy(dtype=float), ddof=0))
        rows.append(
            {
                "block": feature,
                "block_type": "numeric_standardized",
                "d": 1,
                "sum_p_sq": np.nan,
                "norm_weight_per_column": 1.0,
                "norm_variance": var,
                "variance_matched_weight_per_column": 1.0,
                "variance_matched_variance": var,
                "notes": "Standardized numeric feature; variance 1 by construction.",
            }
        )

    cat_order = ["Meal", "MarketSegment", "ReservedRoomType", "CustomerType", "Country"]
    for block in cat_order:
        p = shares[block]
        d = len(p)
        sum_p_sq = float(sum(v * v for v in p.values()))
        var_within = float(sum(v * (1.0 - v) for v in p.values()))
        w_norm = 1.0 / np.sqrt(d)
        w_vm = 1.0 / np.sqrt(1.0 - sum_p_sq)
        norm_var = float(var_within * w_norm**2)
        vm_var = float(var_within * w_vm**2)
        display = "Country (top 15 + Other)" if block == "Country" else block
        rows.append(
            {
                "block": display,
                "block_type": "categorical_one_hot",
                "d": d,
                "sum_p_sq": sum_p_sq,
                "norm_weight_per_column": float(w_norm),
                "norm_variance": norm_var,
                "variance_matched_weight_per_column": float(w_vm),
                "variance_matched_variance": vm_var,
                "notes": "All d levels encoded; block variance = sum of weighted column variances.",
            }
        )

    var_sum = month_stats["var_sin"] + month_stats["var_cos"]
    w_norm_month = 1.0 / np.sqrt(2.0)
    w_vm_month = 1.0 / np.sqrt(var_sum)
    rows.append(
        {
            "block": "month_pair",
            "block_type": "cyclic_pair",
            "d": 2,
            "sum_p_sq": np.nan,
            "norm_weight_per_column": float(w_norm_month),
            "norm_variance": float(var_sum * w_norm_month**2),
            "variance_matched_weight_per_column": float(w_vm_month),
            "variance_matched_variance": float(var_sum * w_vm_month**2),
            "notes": (
                f"Var(sin)={month_stats['var_sin']:.6f}, "
                f"Var(cos)={month_stats['var_cos']:.6f}, sum={var_sum:.6f}."
            ),
        }
    )

    for flag in ["HasChildren", "HasWeekendNight", "IsPRT"]:
        p = float(flags[flag].mean())
        var = float(p * (1.0 - p))
        rows.append(
            {
                "block": flag,
                "block_type": "binary_flag_unscaled",
                "d": 1,
                "sum_p_sq": np.nan,
                "norm_weight_per_column": 1.0,
                "norm_variance": var,
                "variance_matched_weight_per_column": 1.0,
                "variance_matched_variance": var,
                "notes": f"Unscaled 0/1 flag in both weightings; p={p:.6f}.",
            }
        )

    return pd.DataFrame(rows)


def draw_samples(row_ids: np.ndarray, seeds: list[int] = STABILITY_SEEDS) -> tuple[dict[int, np.ndarray], pd.DataFrame]:
    """Draw fixed-size samples without replacement for each predeclared seed."""
    row_ids = np.asarray(row_ids)
    samples: dict[int, np.ndarray] = {}
    records: list[pd.DataFrame] = []
    for seed in seeds:
        if SAMPLE_SIZE > len(row_ids):
            raise ValueError(f"Sample size {SAMPLE_SIZE} exceeds population {len(row_ids)}.")
        rng = np.random.default_rng(seed)
        # Sort chosen row_ids after sampling so sample matrices are stored in a stable order
        # independent of the RNG's draw order; row_id still identifies each selected booking.
        chosen = np.sort(rng.choice(row_ids, size=SAMPLE_SIZE, replace=False))
        if len(np.unique(chosen)) != SAMPLE_SIZE:
            raise ValueError(f"Sample for seed {seed} contains duplicate row_ids.")
        samples[seed] = chosen
        records.append(pd.DataFrame({"seed": seed, "row_id": chosen.astype(int)}))
    return samples, pd.concat(records, ignore_index=True)


# ---------------------------------------------------------------------------
# Orchestration and saving
# ---------------------------------------------------------------------------


@dataclass
class PreprocessingState:
    input_path: str
    input_sha256: str
    raw_shape: tuple[int, int]
    clean: pd.DataFrame
    profiling_table: pd.DataFrame
    waterfall: pd.DataFrame
    cleaning_details: dict[str, Any]
    transforms: pd.DataFrame
    transform_details: dict[str, Any]
    caps: dict[str, float]
    selected_transforms: dict[str, str]
    yj_transformers: dict[str, PowerTransformer]
    numeric_scaler: StandardScaler
    numeric_scaled: pd.DataFrame
    grouped: pd.DataFrame
    grouping_info: dict[str, Any]
    month_stats: dict[str, float]
    flags: pd.DataFrame
    block_variance_table: pd.DataFrame
    matrices: dict[str, dict[str, pd.DataFrame]]
    matrix_metadata: dict[str, dict[str, dict[str, Any]]]
    samples: dict[int, np.ndarray]
    sample_table: pd.DataFrame
    transform_table: pd.DataFrame = field(repr=False)


def build_preprocessing_state(input_path: Path = DEFAULT_INPUT) -> PreprocessingState:
    # --- Phase 1: Load raw input and run the audited cleaning waterfall ---
    input_path = Path(input_path)
    raw = load_source_table(input_path)
    raw_shape = (int(raw.shape[0]), int(raw.shape[1]))
    clean, waterfall, cleaning_details = clean_and_deduplicate(raw)

    # --- Phase 2: Fit predeclared transforms, category grouping, month features and flags ---
    transform_result = build_transforms(clean)
    numeric_scaled, numeric_scaler = build_numeric_scaled(clean, transform_result)
    grouped, grouping_payload = group_categories(clean)
    shares = grouping_payload["shares"]
    grouping_info = grouping_payload["info"]
    month_df, month_stats = build_month_features(clean)
    flags = build_flags(clean, grouped)

    # --- Phase 3: Assemble every weighting/representation matrix and block-variance report ---
    # Build all 2 weightings x 4 representations from the same cleaned rows and sample draws,
    # so representations differ only in the intended feature-space ablation.
    matrices: dict[str, dict[str, pd.DataFrame]] = {}
    matrix_metadata: dict[str, dict[str, dict[str, Any]]] = {}
    for weighting in WEIGHTINGS:
        matrices[weighting] = {}
        matrix_metadata[weighting] = {}
        for representation in REPRESENTATIONS:
            matrix, metadata = build_matrix(
                weighting=weighting,
                representation=representation,
                numeric_scaled=numeric_scaled,
                flags=flags,
                month_df=month_df,
                grouped=grouped,
                shares=shares,
                month_stats=month_stats,
            )
            matrices[weighting][representation] = matrix
            matrix_metadata[weighting][representation] = metadata

    block_variance = build_block_variance_table(
        numeric_scaled=numeric_scaled,
        flags=flags,
        month_stats=month_stats,
        shares=shares,
    )

    # --- Phase 4: Draw deterministic stability samples and return the preprocessing state ---
    samples, sample_table = draw_samples(clean["row_id"].to_numpy())
    profiling_table = clean[["row_id"] + SOURCE_COLUMNS].copy()

    return PreprocessingState(
        input_path=str(input_path),
        input_sha256=sha256_file(input_path),
        raw_shape=raw_shape,
        clean=clean,
        profiling_table=profiling_table,
        waterfall=waterfall,
        cleaning_details=cleaning_details,
        transforms=transform_result.table,
        transform_details=transform_result.details,
        caps=transform_result.caps,
        selected_transforms=transform_result.selected,
        yj_transformers=transform_result.transformer_map,
        numeric_scaler=numeric_scaler,
        numeric_scaled=numeric_scaled,
        grouped=grouped,
        grouping_info=grouping_info,
        month_stats=month_stats,
        flags=flags,
        block_variance_table=block_variance,
        matrices=matrices,
        matrix_metadata=matrix_metadata,
        samples=samples,
        sample_table=sample_table,
        transform_table=transform_result.table,
    )


def _build_metadata(state: PreprocessingState) -> dict[str, Any]:
    # Metadata is the contract downstream stages and the live encoder read: input hash,
    # cleaning counts, caps/transforms/scaler state, grouping levels and matrix schemas.
    matrix_metadata = {
        weighting: {
            representation: dict(meta)
            for representation, meta in reps.items()
        }
        for weighting, reps in state.matrix_metadata.items()
    }
    return _json_safe(
        {
            "input": {
                "file_name": Path(state.input_path).name,
                "sha256": state.input_sha256,
                "raw_shape": list(state.raw_shape),
                "final_rows": int(len(state.clean)),
            },
            "cleaning": state.cleaning_details,
            "caps": state.caps,
            "selected_transforms": state.selected_transforms,
            "transform_selection": state.transform_details,
            "numeric_scaler": {
                "features": list(NUMERIC_FEATURES),
                "mean": state.numeric_scaler.mean_.tolist(),
                "scale": state.numeric_scaler.scale_.tolist(),
                "variance_of_scaled_full_population": {
                    col: float(np.var(state.numeric_scaled[col].to_numpy(dtype=float), ddof=0))
                    for col in NUMERIC_FEATURES
                },
            },
            "grouping": state.grouping_info,
            "month_stats": state.month_stats,
            "samples": {
                "size": SAMPLE_SIZE,
                "seeds": STABILITY_SEEDS,
                "primary_seed": PRIMARY_SEED,
                "reference_panel_seed": REFERENCE_SEED,
            },
            "matrices": matrix_metadata,
        }
    )


def save_preprocessing_outputs(
    state: PreprocessingState,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
) -> dict[str, Any]:
    """Write the preprocessing tables, sample/full matrices, metadata and bundle."""
    output_dir = Path(output_dir)
    artifact_dir = Path(artifact_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    # --- Phase 1: Write preprocessing tables and category grouping ---
    state.waterfall.to_csv(output_dir / "cleaning_waterfall.csv", index=False)
    state.profiling_table.to_csv(output_dir / "profiling_clean.csv", index=False)
    state.transforms.to_csv(output_dir / "transform_skewness.csv", index=False)
    state.block_variance_table.to_csv(output_dir / "block_variance_table.csv", index=False)
    state.sample_table.to_csv(output_dir / "sample_row_ids.csv", index=False)
    (output_dir / "category_grouping.json").write_text(
        json.dumps(_json_safe(state.grouping_info), indent=2), encoding="utf-8"
    )

    # --- Phase 2: Build metadata and write sample/full matrices per weighting and representation ---
    metadata = _build_metadata(state)
    primary_ids = state.samples[PRIMARY_SEED]
    matrix_dir = output_dir / "matrices"
    full_dir = artifact_dir / "full_matrices"

    # Sample matrices (10k rows) stay under outputs for quick inspection and downstream
    # metrics; full 49,859-row matrices are gzipped under artifacts because they are large.
    for weighting in WEIGHTINGS:
        for representation in REPRESENTATIONS:
            matrix = state.matrices[weighting][representation]
            sample_matrix = matrix.loc[matrix["row_id"].isin(primary_ids)].copy()
            sample_matrix = sample_matrix.sort_values("row_id").reset_index(drop=True)

            sample_path = matrix_dir / weighting / f"{representation}.csv"
            sample_path.parent.mkdir(parents=True, exist_ok=True)
            sample_matrix.to_csv(sample_path, index=False)

            full_path = full_dir / weighting / f"{representation}.csv.gz"
            full_path.parent.mkdir(parents=True, exist_ok=True)
            matrix.to_csv(full_path, index=False, compression="gzip")

            meta = metadata["matrices"][weighting][representation]
            meta["sample_matrix_path"] = sample_path.relative_to(output_dir).as_posix()
            meta["full_matrix_artifact_path"] = full_path.relative_to(artifact_dir).as_posix()
            meta["sample_rows"] = int(len(sample_matrix))
            meta["full_rows"] = int(len(matrix))

    # --- Phase 3: Write metadata files and the live preprocessing bundle ---
    (output_dir / "preprocessing_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (artifact_dir / "preprocessing_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    # The bundle contains only fitted objects and metadata needed to encode a new booking
    # exactly as training did; it is loaded by live_agglomerative without refitting anything.
    bundle = {
        "caps": state.caps,
        "selected_transforms": state.selected_transforms,
        "yeo_johnson_transformers": state.yj_transformers,
        "numeric_scaler": state.numeric_scaler,
        "numeric_features": list(NUMERIC_FEATURES),
        "grouping_info": state.grouping_info,
        "month_stats": state.month_stats,
        "matrix_metadata": state.matrix_metadata,
        "sample_row_ids": state.samples,
        "input_sha256": state.input_sha256,
    }
    joblib.dump(bundle, artifact_dir / "preprocessing_bundle.joblib")

    return metadata


def run_preprocessing(
    input_path: Path = DEFAULT_INPUT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
) -> tuple[PreprocessingState, dict[str, Any]]:
    state = build_preprocessing_state(input_path)
    metadata = save_preprocessing_outputs(state, output_dir, artifact_dir)
    return state, metadata


def _print_summary(state: PreprocessingState, output_dir: Path, artifact_dir: Path) -> None:
    print("Agglomerative preprocessing complete")
    print(f"  Final cleaned rows: {len(state.clean):,}")
    print(
        "  Selected transforms: "
        + ", ".join(f"{k}={v}" for k, v in state.selected_transforms.items())
    )
    print(
        "  Caps: "
        + ", ".join(f"{k}={v:.4f}" for k, v in state.caps.items())
    )
    print(f"  Outputs: {output_dir}")
    print(f"  Artifacts: {artifact_dir}")
    print(f"  Matrices written: {len(WEIGHTINGS) * len(REPRESENTATIONS)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build deterministic agglomerative-clustering preprocessing outputs."
    )
    # Both output and artifact roots are configurable so a verification run can be sent to
    # temporary directories without overwriting tracked deliverables.
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path to H2 CSV.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    args = parser.parse_args(argv)

    state, _ = run_preprocessing(args.input, args.output_dir, args.artifact_dir)
    _print_summary(state, args.output_dir, args.artifact_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
