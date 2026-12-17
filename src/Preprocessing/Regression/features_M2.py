"""Stateless, row-wise engineered features for Milestone 2 ADR regression.

[ML CONCEPT] Stateless row-wise feature engineering computes every new column purely
from values within the same booking row (no cross-row means, quantiles, or aggregations).
Because no dataset-wide statistics are learned, it causes ZERO train/val/test leakage.
"""
import numpy as np
import pandas as pd

# =====================================================================
# SECTION 1: ENGINEERED FEATURE GROUPS & ACTIVE SELECTION (B + D)
# =====================================================================
# [VARIABLE / PARAM] Candidate feature groups evaluated during Milestone 2 ablation:
# - Group A (Stay & Occupancy): guest count, total nights, weekend share, child flag.
# - Group B (Arrival Calendar): arrival day-of-week, day-of-year, weekend arrival flag.
# - Group C (Departure Calendar): checkout day-of-week, day-of-year, spans-weekend flag.
# - Group D (Booking Calendar): month and weekday when reservation was originally placed.
FEATURE_GROUP_COLUMNS = {
    "A": ("total_guests", "total_nights", "weekend_night_share", "has_children"),
    "B": ("arrival_dow", "arrival_dayofyear", "arrival_is_weekend"),
    "C": ("departure_dow", "departure_dayofyear", "stay_spans_weekend"),
    "D": ("booking_month", "booking_dow"),
}
ALL_FEATURE_GROUPS = ("A", "B", "C", "D")
# [DESIGN CHOICE] Groups B+D (5 calendar features) were chosen via 5x3 repeated-CV
# ablation (feature_set_confirmation_M2.py): captures seasonality & booking-window pricing
# without adding redundant collinear stay features (52 base + 5 B+D = 57 final features).
DEFAULT_FEATURE_GROUPS = ("B", "D")
ENGINEERED_COLUMNS = tuple(
    column
    for group in ALL_FEATURE_GROUPS
    for column in FEATURE_GROUP_COLUMNS[group]
)


# =====================================================================
# SECTION 2: GROUP VALIDATION & CALENDAR HELPERS
# =====================================================================
def resolve_feature_groups(groups=None):
    """Return validated group names; None uses DEFAULT_FEATURE_GROUPS."""
    if groups is None:
        groups = DEFAULT_FEATURE_GROUPS
    # Allow comma-separated string inputs such as env var "B,D" -> ["B", "D"].
    if isinstance(groups, str):
        groups = [part.strip().upper() for part in groups.split(",") if part.strip()]
    # dict.fromkeys deduplicates group letters while preserving their original order.
    normalized = tuple(dict.fromkeys(str(group).strip().upper() for group in groups))
    unknown = [group for group in normalized if group not in FEATURE_GROUP_COLUMNS]
    if unknown:
        raise ValueError(f"Unknown engineered feature groups: {unknown}")
    return normalized


def _arrival_dates(df):
    """Build arrival dates or raise when any date cannot be built."""
    # Combine year, numeric month (1..12), and day into pandas Timestamps.
    # errors="coerce" turns impossible calendar dates into NaT so we can fail cleanly.
    dates = pd.to_datetime(
        {
            "year": df["ArrivalDateYear"],
            "month": df["ArrivalDateMonth"],
            "day": df["ArrivalDateDayOfMonth"],
        },
        errors="coerce",
    )
    if dates.isna().any():
        bad_rows = int(dates.isna().sum())
        raise ValueError(f"Could not build arrival date for {bad_rows} rows.")
    return dates


def _stay_spans_weekend(arrival_dow, total_nights):
    """Return 1 when any night in the stay is a Saturday or Sunday."""
    # In pandas dt.day_of_week: 0=Monday .. 4=Friday, 5=Saturday, 6=Sunday.
    dow = np.asarray(arrival_dow, dtype=int)
    nights = np.asarray(total_nights, dtype=int)
    # Any stay of 7+ nights automatically covers at least one full week (Sat & Sun).
    spans = (nights >= 7).astype(int)
    # For shorter stays (1..6 nights), check each occupied night using modulo-7 wrap-around.
    max_offset = min(int(nights.max()) if len(nights) else 0, 6)
    for offset in range(max_offset):
        day = (dow + offset) % 7
        is_weekend = (day == 5) | (day == 6)
        spans |= ((nights > offset) & is_weekend).astype(int)
    return spans


# =====================================================================
# SECTION 3: FEATURE GENERATION & ABLATION FILTERING
# =====================================================================
def add_engineered_features(df, groups=None):
    """Return a copy of df with the enabled row-wise feature groups added."""
    enabled = resolve_feature_groups(groups)
    # Work on a copy so callers' input DataFrames are never mutated in place.
    result = df.copy()
    needs_arrival = any(group in enabled for group in ("B", "C", "D"))
    needs_nights = "A" in enabled or "C" in enabled
    arrival = _arrival_dates(result) if needs_arrival else None

    if needs_nights:
        result["total_nights"] = (
            result["StaysInWeekendNights"] + result["StaysInWeekNights"]
        ).astype(int)

    if "A" in enabled:
        result["total_guests"] = (
            result["Adults"] + result["Children"] + result["Babies"]
        ).astype(int)
        # Guard against division by zero if total_nights == 0 (e.g., synthetic unit-test rows).
        result["weekend_night_share"] = np.where(
            result["total_nights"] == 0,
            0.0,
            result["StaysInWeekendNights"] / result["total_nights"],
        )
        result["has_children"] = (
            (result["Children"] + result["Babies"]) > 0
        ).astype(int)

    if arrival is not None:
        arrival_dow = arrival.dt.day_of_week.astype(int)

    # Group B: Arrival calendar timing (Sat=5, Sun=6 -> arrival_is_weekend=1).
    if "B" in enabled:
        result["arrival_dow"] = arrival_dow
        result["arrival_dayofyear"] = arrival.dt.day_of_year.astype(int)
        result["arrival_is_weekend"] = (arrival_dow >= 5).astype(int)

    # Group C: Departure timing computed by shifting arrival forward by total_nights.
    if "C" in enabled:
        departure = arrival + pd.to_timedelta(result["total_nights"], unit="D")
        result["departure_dow"] = departure.dt.day_of_week.astype(int)
        result["departure_dayofyear"] = departure.dt.day_of_year.astype(int)
        result["stay_spans_weekend"] = _stay_spans_weekend(
            arrival_dow, result["total_nights"]
        )

    # Group D: Booking creation calendar date reconstructed as (arrival_date - LeadTime).
    # [LEAKAGE CONTROL] LeadTime is known at booking time, so booking_month/dow are valid.
    if "D" in enabled:
        booking = arrival - pd.to_timedelta(result["LeadTime"], unit="D")
        result["booking_month"] = booking.dt.month.astype(int)
        result["booking_dow"] = booking.dt.day_of_week.astype(int)

    return result


def select_feature_groups(frame, groups=None):
    """Return original columns plus the enabled engineered feature columns."""
    # Used in ablation runs to test subsets of engineered columns without re-cleaning raw data.
    enabled = resolve_feature_groups(groups)
    engineered = [column for group in enabled for column in FEATURE_GROUP_COLUMNS[group]]
    original = [column for column in frame.columns if column not in ENGINEERED_COLUMNS]
    return frame[original + engineered]
