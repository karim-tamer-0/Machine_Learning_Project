"""Loading and verification of the clustering feature matrix (Task C).

The preprocessing script writes outputs/Clustering/kmeans_cleaned_scaled.csv without row
ids. To interpret clusters with unscaled values we rebuild the same row filter and numeric
transformations from data/H2.csv and verify that they reproduce the CSV.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]

NUMERIC = ["LeadTime", "Adults", "Children", "TotalOfSpecialRequests",
           "StaysInWeekendNights", "StaysInWeekNights", "ArrivalDateDayOfMonth"]
ONE_HOT_PREFIXES = ["Meal_", "MarketSegment_", "DistributionChannel_",
                    "ReservedRoomType_", "CustomerType_", "Country_"]
CLIPPED = ["StaysInWeekendNights", "StaysInWeekNights"]
# Outcome / post-booking columns that must never be an input of the clustering.
FORBIDDEN = {"IsCanceled", "ReservationStatus", "ReservationStatusDate", "ADR",
             "AssignedRoomType", "BookingChanges", "DaysInWaitingList"}


def load_config(path=PROJECT_ROOT / "config.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_scaled(config=None):
    """Load the teammate's scaled matrix, drop constant columns, check for leakage."""
    config = config or load_config()
    df = pd.read_csv(PROJECT_ROOT / config["clustering"]["scaled_path"])
    leaked = FORBIDDEN & set(df.columns)
    if leaked:
        raise ValueError(f"Leakage-prone columns in the clustering matrix: {sorted(leaked)}")
    constant = [c for c in df.columns if df[c].nunique() == 1]
    df = df.drop(columns=constant)
    if df.isna().any().any():
        raise ValueError("NaN values in the clustering matrix")
    return df, constant


def load_raw_aligned(n_expected, config=None):
    """Return the retained H2 rows and all rows, with babies merged into Children.

    A booking with any positive Babies value adds exactly one to Children. Rows with
    Adults <= 0 are removed; the standalone Babies column is not returned downstream.
    """
    config = config or load_config()
    raw = pd.read_csv(PROJECT_ROOT / config["data"]["raw_path"])
    for c in raw.select_dtypes(exclude="number"):
        raw[c] = raw[c].str.strip()
    raw_all = raw.copy()
    keep = raw["Adults"] > 0
    raw["Children"] = raw["Children"].fillna(0) + raw["Babies"].gt(0).astype(int)
    kept = raw[keep].drop(columns=["Babies"]).copy()
    if len(kept) != n_expected:
        raise ValueError(f"Rebuilt filter keeps {len(kept)} rows, CSV has {n_expected}")
    return kept.reset_index(drop=True), raw_all


def verify_alignment(scaled, raw_kept):
    """Check that the filtered and transformed numeric rows match the saved matrix."""
    numeric_columns = [column for column in NUMERIC if column in scaled.columns]
    numeric = raw_kept[numeric_columns].astype(float).copy()
    for column in CLIPPED:
        if column in numeric:
            q1 = numeric[column].quantile(0.25)
            q3 = numeric[column].quantile(0.75)
            iqr = q3 - q1
            numeric[column] = numeric[column].clip(
                lower=q1 - 1.5 * iqr,
                upper=q3 + 1.5 * iqr,
            )
    if "LeadTime" in numeric:
        numeric["LeadTime"] = np.log1p(numeric["LeadTime"])
    z = StandardScaler().fit_transform(numeric)
    if not np.allclose(z, scaled[numeric_columns].to_numpy(), atol=1e-6):
        raise ValueError(
            "Scaled CSV does not match H2.csv rows or preprocessing "
            "(different filters, transforms, or order)"
        )
    months = ["January", "February", "March", "April", "May", "June", "July", "August",
              "September", "October", "November", "December"]
    m = raw_kept["ArrivalDateMonth"].map({n: i for i, n in enumerate(months)}).to_numpy()
    if not np.allclose(
        np.sin(2 * np.pi * m / 12), scaled["Month_sin"].to_numpy(), atol=1e-9
    ):
        raise ValueError("Month encoding does not match H2.csv rows")
    if not np.allclose(
        np.cos(2 * np.pi * m / 12), scaled["Month_cos"].to_numpy(), atol=1e-9
    ):
        raise ValueError("Month encoding does not match H2.csv rows")
    return True


def load_aligned(config=None):
    """(scaled, raw_kept, dup_mask, dropped_constant); dup_mask = exact duplicate raw rows."""
    config = config or load_config()
    scaled, constant = load_scaled(config)
    raw_kept, raw_all = load_raw_aligned(len(scaled), config)
    verify_alignment(scaled, raw_kept)
    dup_all = raw_all.duplicated(keep="first")
    keep = raw_all["Adults"] > 0
    dup_mask = dup_all[keep].to_numpy()
    return scaled, raw_kept, dup_mask, constant
