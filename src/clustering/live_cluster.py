"""Live clustering: assign ONE new booking to a K-Means or GMM segment.

Why this file exists
--------------------
`src/Preprocessing/Clustering/kg_preprocessing.py` is a script. It fits its numbers (medians,
outlier caps, RobustScaler, top countries, rare categories) on the whole dataset, writes the
feature matrix, and never saves what it learned. A new booking therefore cannot be passed
through it. This file repeats exactly the same steps, but keeps the learned numbers in an
encoder object so that a single booking (or many) can be encoded the same way.

How it fits together
--------------------
    raw booking  --encode_frame-->  40 features  --(GMM only: FeatureScaler)-->  model.predict

* The encoder is fitted from data/H2.csv with the same row filters as the script (exact
  duplicates removed, at least one adult) and saved to artifacts/clustering/kg_encoder.joblib.
  It is built automatically on first use.
* The model is the saved `kmeans_model.joblib` / `gmm_model.joblib` that the K-Means and GMM
  scripts already write (tuned version first, baseline if there is no tuned file).
* `python -m src.clustering.live_cluster check` proves the encoder matches the saved feature
  matrix, so the live path and the training path cannot drift apart.

Nothing here is trained or tuned; it only reuses saved models.
"""
import calendar
import os
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.preprocessing import RobustScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)

ENCODER_PATH = PROJECT_ROOT / "artifacts" / "clustering" / "kg_encoder.joblib"

# Settings copied from kg_preprocessing.py; if they change there, change them here too
# (the `check` command fails when the two disagree).
TOP_N_COUNTRIES = 15
RARE_CAT_MIN_FRAC = 0.01
ONEHOT_WEIGHT = 0.4
CAP_QUANTILE = 0.995
CLIP_VALUE = 5
NUMERIC_COLUMNS = ["lead_time", "adults", "special_requests", "children_merged"]
CATEGORICAL_COLUMNS = ["meal", "market_segment", "distribution_channel",
                       "reserved_room_type", "customer_type", "deposit_type"]
COUNTRY_FIXES = {"CN": "CHN"}
CONTINENT = {
    "FRA": "Europe", "GBR": "Europe", "DEU": "Europe", "ESP": "Europe", "ITA": "Europe",
    "BEL": "Europe", "NLD": "Europe", "CHE": "Europe", "IRL": "Europe", "AUT": "Europe",
    "SWE": "Europe", "POL": "Europe", "RUS": "Europe", "NOR": "Europe", "DNK": "Europe",
    "FIN": "Europe", "ROU": "Europe", "LUX": "Europe", "GRC": "Europe", "CZE": "Europe",
    "HUN": "Europe", "UKR": "Europe", "TUR": "Europe", "PRT": "Europe",
    "CHN": "Asia", "IND": "Asia", "JPN": "Asia", "KOR": "Asia", "ISR": "Asia", "SAU": "Asia",
    "ARE": "Asia", "IRN": "Asia", "THA": "Asia", "SGP": "Asia", "LBN": "Asia", "KAZ": "Asia",
    "IDN": "Asia", "MYS": "Asia",
    "USA": "North America", "CAN": "North America", "MEX": "North America",
    "BRA": "South America", "ARG": "South America", "COL": "South America",
    "CHL": "South America", "VEN": "South America", "PER": "South America",
    "URY": "South America", "ECU": "South America",
    "AGO": "Africa", "MAR": "Africa", "DZA": "Africa", "ZAF": "Africa", "EGY": "Africa",
    "TUN": "Africa", "MOZ": "Africa", "NGA": "Africa", "CPV": "Africa",
    "AUS": "Oceania", "NZL": "Oceania",
}

# Where the K-Means / GMM scripts save their models (same variables as .env.example).
# Each tuple is (environment variable, default folder, model filename); model_path resolves
# relative folders against the project root so the UI works from any current directory.
MODEL_FILES = {
    "K-Means": {"tuned": ("kmeans_tuned_output", "outputs/Clustering/kmeans/tuned", "kmeans_model.joblib"),
                "baseline": ("kmeans_baseline_output", "outputs/Clustering/kmeans/baseline", "kmeans_model.joblib")},
    "GMM": {"tuned": ("gmm_tuned_output", "outputs/Clustering/gmm/tuned", "gmm_model.joblib"),
            "baseline": ("gmm_baseline_output", "outputs/Clustering/gmm/baseline", "gmm_model.joblib")},
}
REGENERATE = {
    "K-Means": "python src/clustering/kmeans/kmeans_tuned.py",
    "GMM": "python src/clustering/gmm/gmm_tuned.py",
}


# ----------------------------------------------------------------------------- helpers
def to_snake_case(column_name):
    """LeadTime -> lead_time (same rule as the preprocessing script)."""
    name = str(column_name).strip().replace(" ", "_")
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    name = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", name)
    return name.lower()


def clean_text_column(series):
    """Blank / NULL / nan text becomes missing (same rule as the preprocessing script)."""
    series = series.astype("string").str.strip()
    return series.replace(["", "NULL", "nan", "None"], pd.NA)


def make_country_group(code, top_countries):
    """Portugal stays alone; other frequent countries become their continent; the rest 'Others'."""
    if pd.isna(code) or code not in top_countries:
        return "Others"
    if code == "PRT":
        return "PRT"
    return CONTINENT.get(code, "Others")


def _numeric_frame(raw):
    """The four numeric inputs, cleaned as in the script (negatives become missing)."""
    numeric = pd.DataFrame(index=raw.index)
    numeric["lead_time"] = pd.to_numeric(raw["lead_time"], errors="coerce")
    numeric["adults"] = pd.to_numeric(raw["adults"], errors="coerce")
    numeric["special_requests"] = pd.to_numeric(raw["total_of_special_requests"], errors="coerce")
    children = pd.to_numeric(raw["children"], errors="coerce").fillna(0)
    babies = pd.to_numeric(raw["babies"], errors="coerce").fillna(0)
    # children_merged = children, plus 1 if the booking has any babies
    numeric["children_merged"] = children.clip(lower=0) + (babies > 0).astype(int)
    for column in ["lead_time", "adults", "special_requests"]:
        numeric.loc[numeric[column] < 0, column] = np.nan
    return numeric


def _month_numbers(raw):
    """Month number 1-12 from a month name (January...) or a number."""
    names = {name.lower(): number for number, name in enumerate(calendar.month_name) if name}
    month = raw["arrival_date_month"].astype(str).str.strip().str.lower().map(names)
    return month.fillna(pd.to_numeric(raw["arrival_date_month"], errors="coerce"))


def prepare_raw(raw):
    """Snake_case column names; the same filter as the script is applied by `fit_encoder` only."""
    raw = raw.copy()
    raw.columns = [to_snake_case(c) for c in raw.columns]
    return raw


# ----------------------------------------------------------------------------- fit
def fit_encoder(raw):
    """Learn everything the preprocessing script learns, and keep it.

    `raw` is the original H2 table. The same rows as the script are used: exact duplicates are
    removed first, then bookings with fewer than one adult.
    """
    df = prepare_raw(raw).drop_duplicates().reset_index(drop=True)
    # Keep the script's filter order: duplicates first, then require at least one adult, so
    # learned medians, quantiles and category counts match the training preprocessing exactly.
    df = df.loc[pd.to_numeric(df["adults"], errors="coerce") >= 1].reset_index(drop=True)

    numeric = _numeric_frame(df)
    medians = numeric.median()
    numeric = numeric.fillna(medians)
    caps = {"lead_time": float(numeric["lead_time"].quantile(CAP_QUANTILE)),
            "special_requests": float(numeric["special_requests"].quantile(CAP_QUANTILE)),
            "adults": 4.0, "children_merged": 4.0}
    for column, cap in caps.items():
        numeric[column] = numeric[column].clip(upper=cap)
    robust = RobustScaler().fit(numeric[NUMERIC_COLUMNS])

    country = clean_text_column(df["country"]).replace(COUNTRY_FIXES)
    top_countries = country.value_counts().nlargest(TOP_N_COUNTRIES).index.tolist()

    kept = {}
    for column in CATEGORICAL_COLUMNS:
        values = clean_text_column(df[column]).fillna("Unknown")
        shares = values.value_counts(normalize=True)
        kept[column] = [str(v) for v in shares[shares >= RARE_CAT_MIN_FRAC].index]

    return {"numeric_medians": medians.to_dict(), "caps": caps, "robust_scaler": robust,
            "month_median": float(_month_numbers(df).median()),
            "top_countries": [str(c) for c in top_countries], "kept_categories": kept,
            "rows_fitted": int(len(df))}


def build_encoder(csv_path=None, save=True):
    """Fit the encoder from H2.csv and (by default) save it to artifacts/clustering/."""
    csv_path = csv_path or os.getenv("H2_original_dataset") or (PROJECT_ROOT / "data" / "H2.csv")
    csv_path = Path(csv_path)
    if not csv_path.is_absolute():
        csv_path = PROJECT_ROOT / csv_path
    encoder = fit_encoder(pd.read_csv(csv_path))
    if save:
        ENCODER_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(encoder, ENCODER_PATH)
    return encoder


def get_encoder():
    """The saved encoder, built from H2.csv on first use."""
    if ENCODER_PATH.exists():
        return joblib.load(ENCODER_PATH)
    return build_encoder()


# ----------------------------------------------------------------------------- transform
def encode_frame(encoder, raw, feature_names):
    """Turn raw booking rows into the model's feature columns (same order as training).

    `raw` needs the source columns in snake_case: lead_time, adults, children, babies,
    total_of_special_requests, arrival_date_year / _month / _day_of_month, country and the six
    categorical columns. Dummy columns the model never saw are dropped; ones missing from the
    rows are filled with 0.
    """
    raw = prepare_raw(raw)
    # Impute before scaling, then cap the RobustScaler output at +/- CLIP_VALUE, mirroring
    # the order used when the training feature matrix was written.
    numeric = _numeric_frame(raw).fillna(pd.Series(encoder["numeric_medians"]))
    for column, cap in encoder["caps"].items():
        numeric[column] = numeric[column].clip(upper=cap)
    scaled = pd.DataFrame(encoder["robust_scaler"].transform(numeric[NUMERIC_COLUMNS]),
                          columns=NUMERIC_COLUMNS, index=raw.index).clip(-CLIP_VALUE, CLIP_VALUE)

    month = _month_numbers(raw)
    arrival = pd.to_datetime(pd.DataFrame({
        "year": pd.to_numeric(raw["arrival_date_year"], errors="coerce"), "month": month,
        "day": pd.to_numeric(raw["arrival_date_day_of_month"], errors="coerce")}), errors="coerce")
    month = month.fillna(encoder["month_median"])
    dates = pd.DataFrame({
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
        # Friday, Saturday and Sunday count as weekend, with the same 0.4 weight as the script
        "is_weekend": arrival.dt.dayofweek.isin([4, 5, 6]).astype(float) * ONEHOT_WEIGHT,
    }, index=raw.index)

    country = clean_text_column(raw["country"]).replace(COUNTRY_FIXES)
    group = country.map(lambda code: make_country_group(code, encoder["top_countries"]))
    blocks = [pd.get_dummies(group, prefix="country", prefix_sep="=", dtype=float) * ONEHOT_WEIGHT]
    for column in CATEGORICAL_COLUMNS:
        values = clean_text_column(raw[column]).fillna("Unknown").astype(str)
        values = values.where(values.isin(encoder["kept_categories"][column]), "Other")
        blocks.append(pd.get_dummies(values, prefix=column, prefix_sep="=", dtype=float) * ONEHOT_WEIGHT)

    features = pd.concat([scaled, dates] + blocks, axis=1)
    # Align to the exact column order stored with the model: unseen dummy columns become 0 and
    # columns from the training matrix that are absent here are simply unused by this booking.
    return features.reindex(columns=list(feature_names), fill_value=0.0)


def booking_to_frame(booking):
    """One booking, as typed in the form, as a one-row raw table.

    `booking` keys: arrival_date (datetime.date), lead_time, adults, children, babies,
    special_requests, country (3-letter code or ''), meal, market_segment, distribution_channel,
    reserved_room_type, customer_type, deposit_type.
    """
    arrival = booking["arrival_date"]
    return pd.DataFrame([{
        "lead_time": booking["lead_time"], "adults": booking["adults"],
        "children": booking["children"], "babies": booking["babies"],
        "total_of_special_requests": booking["special_requests"],
        "arrival_date_year": arrival.year, "arrival_date_month": calendar.month_name[arrival.month],
        "arrival_date_day_of_month": arrival.day, "country": booking.get("country", ""),
        **{column: booking[column] for column in CATEGORICAL_COLUMNS},
    }])


# ----------------------------------------------------------------------------- models
def model_path(algorithm, version):
    """Where the saved model of this algorithm/version is expected."""
    variable, default, filename = MODEL_FILES[algorithm][version]
    folder = Path(os.getenv(variable) or default)
    if not folder.is_absolute():
        folder = PROJECT_ROOT / folder
    return folder / filename


def available_versions(algorithm):
    """Versions ('tuned', 'baseline') whose saved model exists, tuned first."""
    return [v for v in ("tuned", "baseline") if model_path(algorithm, v).exists()]


def load_bundle(algorithm, version):
    """Load {'model', 'scaler', 'feature_names'} saved by the K-Means / GMM scripts."""
    path = model_path(algorithm, version)
    if not path.exists():
        raise FileNotFoundError(f"No saved {algorithm} model at {path}. Create it with: "
                                f"{REGENERATE[algorithm]}")
    # The GMM script pickled its FeatureScaler class as module `gmm_common` (the script is run
    # from its own folder), so that folder must be importable while loading.
    gmm_folder = str(PROJECT_ROOT / "src" / "clustering" / "gmm")
    if gmm_folder not in sys.path:
        sys.path.append(gmm_folder)
    return joblib.load(path)


def assign(booking, algorithm, version=None, encoder=None):
    """Assign one booking to a segment.

    Returns a dict: cluster (int), version used, and
      * 'probabilities' (GMM): probability of each segment, sums to 1
      * 'distances' (K-Means): distance to each segment centre, smaller = closer
    """
    version = version or (available_versions(algorithm) or ["tuned"])[0]
    bundle = load_bundle(algorithm, version)
    names = bundle["feature_names"]
    encoder = encoder or get_encoder()
    X = encode_frame(encoder, booking_to_frame(booking), names).to_numpy(dtype=float)
    return assign_matrix(bundle, X, algorithm, version)


def assign_matrix(bundle, X, algorithm, version="tuned"):
    """Assign rows that are already encoded (used by `assign` and by the check command)."""
    model, scaler = bundle["model"], bundle.get("scaler")
    if algorithm == "K-Means":
        if scaler is not None:
            raise NotImplementedError("This K-Means model used a scaler; the scripts set "
                                      "SCALE_NON_BINARY = False, so it is not expected.")
        cluster = int(model.predict(X)[0])
        distances = model.transform(X)[0]
        return {"cluster": cluster, "version": version,
                "distances": {int(i): float(d) for i, d in enumerate(distances)}}
    if scaler is not None:
        X = scaler.transform(X)
    probabilities = model.predict_proba(X)[0]
    # Choose the most likely component explicitly; it matches the model's own predict result.
    return {"cluster": int(np.argmax(probabilities)), "version": version,
            "probabilities": {int(i): float(p) for i, p in enumerate(probabilities)}}


PROFILE_COLUMNS = ["lead_time", "adults", "children", "stays_in_week_nights", "stays_in_weekend_nights",
                   "arrival_date_month", "market_segment", "distribution_channel", "meal", "country",
                   "reserved_room_type", "customer_type", "deposit_type", "total_of_special_requests"]


def segment_summary(algorithm, version, cluster):
    """Typical booking of one segment, read from the files saved next to that model.

    The files must come from the SAME run as the model (segment numbers differ between the
    baseline and the tuned model), so they are read from the model's own folder.
    Returns {'share', 'rows', 'profile'}; entries are None when a file is missing.
    """
    folder = model_path(algorithm, version).parent
    summary = {"share": None, "rows": None, "profile": None}
    sizes_path = folder / "cluster_sizes.csv"
    if sizes_path.exists():
        sizes = pd.read_csv(sizes_path).set_index("cluster")
        if cluster in sizes.index:
            summary["rows"] = int(sizes.loc[cluster, "rows"])
            percent = sizes.loc[cluster, "percent" if "percent" in sizes else "percentage"]
            summary["share"] = float(percent) / 100
    profile = None
    # The two algorithms save cluster profiles in different layouts: K-Means stores one long
    # row per cluster/feature, while GMM stores features as rows and clusters as columns.
    if algorithm == "K-Means" and (folder / "reference_profile.csv").exists():
        table = pd.read_csv(folder / "reference_profile.csv")
        table = table[table["cluster"] == cluster]
        profile = dict(zip(table["feature"], table["typical_value_or_mean"]))
    elif algorithm == "GMM" and (folder / "reference_cluster_profile.csv").exists():
        table = pd.read_csv(folder / "reference_cluster_profile.csv", index_col=0)
        if str(cluster) in table.columns:
            profile = table[str(cluster)].to_dict()
    if profile:
        summary["profile"] = {name: (value.strip() if isinstance(value, str) else value)
                              for name, value in profile.items() if name in PROFILE_COLUMNS}
    return summary


def form_options(encoder):
    """Choices for the form fields, taken from the fitted encoder (categories seen in training)."""
    # "Unknown" is the training-time missing marker, not a useful option for a new booking.
    options = {column: [c for c in encoder["kept_categories"][column] if c != "Unknown"]
               for column in CATEGORICAL_COLUMNS}
    options["country"] = list(encoder["top_countries"])
    return options


# ----------------------------------------------------------------------------- check / CLI
def check(feature_csv=None, raw_csv=None, rows=None):
    """Prove the encoder reproduces the saved feature matrix and the saved models' labels.

    Re-encodes the reference rows (the bookings the script kept, in the same order) and compares
    them with the feature matrix the script wrote. Prints a summary and returns True when all
    is well.
    """
    feature_csv = Path(feature_csv or os.getenv("output_kg_preprocessing")
                       or PROJECT_ROOT / "outputs/Clustering/kg_preprocessing.csv")
    raw_csv = Path(raw_csv or os.getenv("reference_kg_preprocessing")
                   or PROJECT_ROOT / "outputs/Clustering/kg_preprocessing_reference.csv")
    saved = pd.read_csv(feature_csv)
    reference = pd.read_csv(raw_csv)
    if rows:
        saved, reference = saved.head(rows), reference.head(rows)
    encoder = get_encoder()
    encoded = encode_frame(encoder, reference, saved.columns)
    worst = float(np.abs(encoded.to_numpy() - saved.to_numpy()).max())
    ok = worst < 1e-9
    print(f"Feature matrix: {len(saved):,} rows x {saved.shape[1]} columns, "
          f"largest difference {worst:.2e} -> {'MATCH' if ok else 'MISMATCH'}")
    for algorithm in MODEL_FILES:
        for version in available_versions(algorithm):
            bundle = load_bundle(algorithm, version)
            names = bundle["feature_names"]
            X = encode_frame(encoder, reference, names).to_numpy(dtype=float)
            if bundle.get("scaler") is not None:
                X = bundle["scaler"].transform(X)
            expected = bundle["model"].predict(saved[names].to_numpy(dtype=float) if bundle.get("scaler") is None
                                               else bundle["scaler"].transform(saved[names].to_numpy(dtype=float)))
            same = bool((bundle["model"].predict(X) == expected).all())
            print(f"{algorithm} ({version}): same segments as the saved matrix -> {'MATCH' if same else 'MISMATCH'}")
            ok = ok and same
    return ok


def main(argv=None):
    """`python -m src.clustering.live_cluster build|check`"""
    command = (argv or sys.argv[1:] or ["check"])[0]
    if command == "build":
        encoder = build_encoder()
        print(f"Encoder saved to {ENCODER_PATH} (fitted on {encoder['rows_fitted']:,} bookings)")
        return 0
    if command == "check":
        return 0 if check() else 1
    print("Usage: python -m src.clustering.live_cluster [build|check]")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
