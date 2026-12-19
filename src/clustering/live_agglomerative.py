"""Live clustering for the Agglomerative model: assign ONE new booking to a segment.

Hierarchical clustering has no `predict()`: the tree is built from the training rows only. The
project's own pipeline (agglomerative_final.py) already handles bookings outside the tree by
giving them the label of the NEAREST CLUSTER CENTER, using the same distance as the tree
(Manhattan for the selected model; the center is the coordinate-wise median). This file does the
same for one new booking. The segment shown is therefore the nearest-center assignment, which
agrees with the tree cut on the large majority of bookings (the pipeline reports the exact
agreement as `tree_vs_nearest_ari`), not the tree cut itself.

How it fits together
--------------------
    raw booking --encode_frame--> 44 weighted features --nearest center--> segment

* `encode_frame` repeats the steps of src/Preprocessing/Clustering/agglomerative_preprocessing.py
  using the fitted values that script saved in `preprocessing_bundle.joblib` (caps, the chosen
  transforms, the Yeo-Johnson transformers, the scaler, category levels and weights). It imports the
  script's own constants and `block_weights`, so the two cannot drift apart.
* The centers come from `final_bundle.joblib`, written by the final stage of the pipeline.
* `python -m src.clustering.live_agglomerative check` proves the encoder reproduces the saved
  full feature matrix and the saved segment labels.

Nothing is trained or tuned here.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.clustering import agglomerative_core as core
from src.Preprocessing.Clustering import agglomerative_preprocessing as ap

PROJECT_ROOT = ap.PROJECT_ROOT
PREPROCESSING_BUNDLE = ap.DEFAULT_ARTIFACT_DIR / "preprocessing_bundle.joblib"
FINAL_ARTIFACT_ROOT = PROJECT_ROOT / "artifacts" / "clustering" / "agglomerative" / "final"
REGENERATE = ("python -m src.Preprocessing.Clustering.agglomerative_preprocessing\n"
              "python -m src.clustering.agglomerative_pipeline")
MONTH_NAMES = list(ap.MONTHS)  # January ... December


# ----------------------------------------------------------------------------- loading
def find_final_bundle():
    """Path of the saved final bundle (the newest one if there are several), or None."""
    # Artifacts are stored per run as .../final/<run>/final_bundle.joblib. Using modification
    # time means a fresh pipeline run automatically becomes the model used by the live form.
    found = sorted(FINAL_ARTIFACT_ROOT.glob("*/*/final_bundle.joblib"), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


def is_available():
    """True when both bundles needed for live assignment exist."""
    return PREPROCESSING_BUNDLE.exists() and find_final_bundle() is not None


def load_bundles():
    """(preprocessing bundle, final bundle); a clear error says which command creates what is missing."""
    final_path = find_final_bundle()
    if not PREPROCESSING_BUNDLE.exists() or final_path is None:
        raise FileNotFoundError("The agglomerative artifacts are missing. Create them with:\n" + REGENERATE)
    return joblib.load(PREPROCESSING_BUNDLE), joblib.load(final_path)


def _shares(prep):
    """Category level shares per block, in the layout `block_weights` expects."""
    # The preprocessing metadata stores grouping keys in snake_case, while block_weights uses
    # the feature-block names below.
    info = prep["grouping_info"]
    return {"Meal": info["meal_levels"], "MarketSegment": info["market_segment_levels"],
            "ReservedRoomType": info["room_levels"], "CustomerType": info["customer_type_levels"],
            "Country": info["country_levels"]}


def form_options(prep):
    """Choices for the form fields: the levels seen in training."""
    # "Other" is a catch-all dummy rather than a real bookable room type, so it is omitted from
    # the dropdown. The encoder still maps any non-kept room value to that fallback bucket.
    info, shares = prep["grouping_info"], _shares(prep)
    return {
        "meal": sorted(shares["Meal"]), "market_segment": sorted(shares["MarketSegment"]),
        "reserved_room_type": sorted(level for level in shares["ReservedRoomType"] if level != "Other"),
        "customer_type": sorted(shares["CustomerType"]),
        "country": list(info["top_countries_frequency_order"]),
    }


# ----------------------------------------------------------------------------- encoding
def _transform(prep, name, capped):
    """Apply the transform chosen for this feature during preprocessing (sqrt / Yeo-Johnson / log1p)."""
    choice = prep["selected_transforms"][name]
    if choice == "sqrt":
        return np.sqrt(capped)
    if choice == "log1p":
        return np.log1p(capped)
    if choice == "yeo_johnson":
        # Reuse the transformer fitted on the training sample; fitting a new one per booking
        # would change the scale of every other feature the encoder expects.
        return prep["yeo_johnson_transformers"][name].transform(capped.reshape(-1, 1)).ravel()
    raise ValueError(f"Unknown transform {choice!r} for {name}")


def encode_frame(prep, raw, feature_columns, weighting):
    """Raw bookings -> the model's weighted feature columns, in training order.

    `raw` needs the source columns LeadTime, ADR, Adults, Children, Babies, StaysInWeekendNights,
    StaysInWeekNights, ArrivalDateMonth (month name), Meal, MarketSegment, ReservedRoomType,
    CustomerType and Country. Rows are expected to satisfy the cleaning rules (at least one
    night, at least one adult); the form enforces that.
    """
    # --- Phase 1: Cap, transform and standardize the numeric feature block ---
    caps, shares, info = prep["caps"], _shares(prep), prep["grouping_info"]
    month_stats = prep["month_stats"]
    num = lambda column: pd.to_numeric(raw[column], errors="coerce").to_numpy(dtype=float)  # noqa: E731

    lead = _transform(prep, "LeadTime", np.minimum(num("LeadTime"), caps["LeadTime"]))
    nights_raw = num("StaysInWeekendNights") + num("StaysInWeekNights")
    nights = _transform(prep, "TotalNights", np.minimum(nights_raw, caps["TotalNights"]))
    numeric = np.column_stack([lead, np.minimum(num("ADR"), caps["ADR"]), num("Adults"), nights])
    scaled = prep["numeric_scaler"].transform(numeric)  # columns follow ap.NUMERIC_FEATURES
    features = pd.DataFrame(scaled, columns=ap.NUMERIC_FEATURES, index=raw.index)

    # --- Phase 2: Derive 0/1 flags and cyclical month features ---
    features["HasChildren"] = ((num("Children") + num("Babies")) > 0).astype(float)
    features["HasWeekendNight"] = (num("StaysInWeekendNights") > 0).astype(float)
    country = raw["Country"].astype("string")
    features["IsPRT"] = (country == "PRT").fillna(False).astype(float).to_numpy()

    # Month is cyclical: encode sin/cos, then apply the same weighting computed for the month
    # block. Unlike training-level grouping, an unrecognised form month is an input error.
    month = raw["ArrivalDateMonth"].astype("string").map(ap.MONTHS)
    if month.isna().any():
        raise ValueError("ArrivalDateMonth must be a month name such as 'July'.")
    angle = 2.0 * np.pi * (month.to_numpy(dtype=float) - 1.0) / 12.0
    month_weight, _ = ap.block_weights("month_pair", weighting, shares, month_stats)
    features["month_sin"] = np.sin(angle) * month_weight
    features["month_cos"] = np.cos(angle) * month_weight

    # --- Phase 3: Apply training grouping and block weights, then align columns ---
    # Anything outside the kept training levels falls into the synthetic "Other" bucket before
    # one-hot encoding, matching how rare/unseen categories were treated during preprocessing.
    kept_rooms = [level for level in shares["ReservedRoomType"] if level != "Other"]
    grouped = {
        "Meal": raw["Meal"].astype("string").replace(ap.MEAL_MAPPING),
        "MarketSegment": raw["MarketSegment"].astype("string"),
        "CustomerType": raw["CustomerType"].astype("string"),
        "ReservedRoomType": raw["ReservedRoomType"].astype("string").where(
            raw["ReservedRoomType"].astype("string").isin(kept_rooms), "Other"),
        "Country": country.fillna("__MISSING__").where(
            country.fillna("__MISSING__").isin(info["top_countries_frequency_order"]), "Other"),
    }
    for block, values in grouped.items():
        weight, _ = ap.block_weights(block, weighting, shares, month_stats)
        for level in sorted(shares[block]):
            features[f"{block}_{level}"] = (values == level).astype(float).to_numpy() * weight
    # Align to the exact saved training column order; any absent block columns become 0.
    return features.reindex(columns=list(feature_columns), fill_value=0.0)


def booking_to_frame(booking):
    """One booking as typed in the form, as a one-row table of source columns.

    Keys: lead_time, adr, adults, children, babies, weekend_nights, week_nights,
    arrival_month (name), meal, market_segment, reserved_room_type, customer_type, country.
    """
    return pd.DataFrame([{
        "LeadTime": booking["lead_time"], "ADR": booking["adr"], "Adults": booking["adults"],
        "Children": booking["children"], "Babies": booking["babies"],
        "StaysInWeekendNights": booking["weekend_nights"], "StaysInWeekNights": booking["week_nights"],
        "ArrivalDateMonth": booking["arrival_month"], "Meal": booking["meal"],
        "MarketSegment": booking["market_segment"], "ReservedRoomType": booking["reserved_room_type"],
        "CustomerType": booking["customer_type"], "Country": booking["country"] or None,
    }])


# ----------------------------------------------------------------------------- assignment
def assign_matrix(final, X):
    """Nearest-center segment for encoded rows (the same rule the pipeline uses for non-sample rows)."""
    # `assign_nearest_centers` owns the distance and tie-breaking rules (ties go to the lowest
    # cluster id), so live assignment cannot disagree with the pipeline's labelling.
    labels = core.assign_nearest_centers(X, final["cluster_ids"], final["centers"], final["config"]["metric"])
    return labels


def assign(booking, bundles=None):
    """Assign one booking. Returns {'cluster', 'distances', 'metric', 'k', 'linkage'}.

    `distances` is the distance from the booking to each segment center (smaller = closer), in the
    distance the model uses (Manhattan or Euclidean).
    """
    prep, final = bundles or load_bundles()
    X = encode_frame(prep, booking_to_frame(booking), final["feature_columns"],
                     final["weighting"]).to_numpy(dtype=float)
    cluster = int(assign_matrix(final, X)[0])
    # Report distances with the model's own metric: L1 for Manhattan, L2 for Euclidean.
    diff = X - np.asarray(final["centers"], dtype=float)
    metric = final["config"]["metric"]
    distances = np.abs(diff).sum(axis=1) if metric == "manhattan" else np.sqrt((diff ** 2).sum(axis=1))
    return {"cluster": cluster, "metric": metric, "k": int(final["config"]["k"]),
            "linkage": final["config"]["linkage"],
            "distances": {int(c): float(d) for c, d in zip(final["cluster_ids"], distances)}}


# ----------------------------------------------------------------------------- check / CLI
def check(rows=None):
    """Prove the encoder reproduces the saved feature matrix and segment labels.

    1. Re-encodes every cleaned booking and compares with the full matrix saved by the
       preprocessing script.
    2. Assigns every booking to its nearest center and compares with the labels saved by the final
       stage. Bookings outside the 10,000-booking tree sample must match exactly; sample bookings
       carry the tree-cut label, so a small difference there is expected.
    Prints a summary and returns True when everything is consistent.
    """
    # --- Phase 1: Re-encode cleaned bookings and compare with the saved feature matrix ---
    prep, final = load_bundles()
    clean, _, _ = ap.clean_and_deduplicate(ap.load_source_table(ap.DEFAULT_INPUT))
    matrix_path = (ap.DEFAULT_ARTIFACT_DIR / "full_matrices" / final["weighting"] / f"{final['representation']}.csv.gz")
    saved = pd.read_csv(matrix_path)
    if rows:
        clean, saved = clean.head(rows), saved.head(rows)
    features = [c for c in saved.columns if c != "row_id"]
    encoded = encode_frame(prep, clean, features, final["weighting"])
    worst = float(np.abs(encoded.to_numpy() - saved[features].to_numpy()).max())
    ok = worst < 1e-9
    print(f"Feature matrix: {len(saved):,} rows x {len(features)} columns, largest difference "
          f"{worst:.2e} -> {'MATCH' if ok else 'MISMATCH'}")

    # --- Phase 2: Compare nearest-center labels with the saved final assignments ---
    X = encode_frame(prep, clean, final["feature_columns"], final["weighting"]).to_numpy(dtype=float)
    mine = assign_matrix(final, X)
    # Saved full labels use tree-cut labels for the sample and nearest-center labels for the
    # rest. Reindex by row_id because saved rows need not be in the cleaned dataframe's order.
    expected = pd.Series(final["full_labels"], index=final["full_row_ids"]).reindex(clean["row_id"]).to_numpy()
    in_sample = clean["row_id"].isin(final["sample_row_ids"]).to_numpy()
    outside_same = bool((mine[~in_sample] == expected[~in_sample]).all())
    sample_share = float((mine[in_sample] == expected[in_sample]).mean()) if in_sample.any() else 1.0
    print(f"Bookings outside the tree sample: same segment as saved -> {'MATCH' if outside_same else 'MISMATCH'}")
    print(f"Bookings inside the tree sample: nearest center equals the tree label for {sample_share:.1%}")
    return ok and outside_same


def main(argv=None):
    """`python -m src.clustering.live_agglomerative check`"""
    command = (argv or sys.argv[1:] or ["check"])[0]
    if command == "check":
        return 0 if check() else 1
    print("Usage: python -m src.clustering.live_agglomerative check")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
