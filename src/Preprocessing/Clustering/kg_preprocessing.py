"""
Hotel Booking (H2.csv) preprocessing for clustering.

This script preserves the original preprocessing pipeline:
1. Load and standardize column names.
2. Remove exact duplicate rows.
3. Remove bookings with fewer than one adult.
4. Build and clean numeric features.
5. Cap numeric outliers, apply RobustScaler, and clip extreme scaled values.
6. Create cyclic month and weekend features.
7. Group countries and encode categorical features.
8. Combine all features, remove constant columns, and save the feature matrix.
9. Save a reference CSV containing the matching original rows.

IMPORTANT:
- The preprocessed CSV is the file used by KMeans / GMM / Agglomerative.
- The reference CSV is ONLY for interpreting clusters after fitting.
- Do not use reference columns such as is_canceled as clustering features.
- The feature and reference CSV files are saved in matching row order.
"""

import os
import re
import calendar

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler


# =============================================================================
# 1. PATHS AND SETTINGS
# =============================================================================

INPUT_PATH = r"F:\College\3rd Year (Junior)\Semester 5\Introduction to Machine Learning CSE382\ML Project\Repo\Machine_Learning_Project\data\H2.csv"

# Main output: numerical feature matrix for clustering models.
OUTPUT_PATH = r"F:\College\3rd Year (Junior)\Semester 5\Introduction to Machine Learning CSE382\ML Project\Repo\Machine_Learning_Project\outputs\Clustering\kg_preprocessing.csv"

# Reference output: original, readable booking information aligned row-by-row
# with OUTPUT_PATH. Use this in the model's REFERENCE_CSV variable.
REFERENCE_PATH = r"F:\College\3rd Year (Junior)\Semester 5\Introduction to Machine Learning CSE382\ML Project\Repo\Machine_Learning_Project\outputs\Clustering\kg_preprocessing_reference.csv"

TOP_N_COUNTRIES = 15
RARE_CAT_MIN_FRAC = 0.01
ONEHOT_WEIGHT = 0.4
CAP_QUANTILE = 0.995
CLIP_VALUE = 5


# =============================================================================
# 2. COUNTRY GROUPING INFORMATION
# =============================================================================

CONTINENT = {
    # Europe
    "FRA": "Europe", "GBR": "Europe", "DEU": "Europe", "ESP": "Europe",
    "ITA": "Europe", "BEL": "Europe", "NLD": "Europe", "CHE": "Europe",
    "IRL": "Europe", "AUT": "Europe", "SWE": "Europe", "POL": "Europe",
    "RUS": "Europe", "NOR": "Europe", "DNK": "Europe", "FIN": "Europe",
    "ROU": "Europe", "LUX": "Europe", "GRC": "Europe", "CZE": "Europe",
    "HUN": "Europe", "UKR": "Europe", "TUR": "Europe", "PRT": "Europe",

    # Asia
    "CHN": "Asia", "IND": "Asia", "JPN": "Asia", "KOR": "Asia",
    "ISR": "Asia", "SAU": "Asia", "ARE": "Asia", "IRN": "Asia",
    "THA": "Asia", "SGP": "Asia", "LBN": "Asia", "KAZ": "Asia",
    "IDN": "Asia", "MYS": "Asia",

    # North America
    "USA": "North America", "CAN": "North America", "MEX": "North America",

    # South America
    "BRA": "South America", "ARG": "South America", "COL": "South America",
    "CHL": "South America", "VEN": "South America", "PER": "South America",
    "URY": "South America", "ECU": "South America",

    # Africa
    "AGO": "Africa", "MAR": "Africa", "DZA": "Africa", "ZAF": "Africa",
    "EGY": "Africa", "TUN": "Africa", "MOZ": "Africa", "NGA": "Africa",
    "CPV": "Africa",

    # Oceania
    "AUS": "Oceania", "NZL": "Oceania",
}

# The source dataset uses CN for China in some rows.
COUNTRY_FIXES = {"CN": "CHN"}

CATEGORICAL_COLUMNS = [
    "meal",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "customer_type",
    "deposit_type",
]


# =============================================================================
# 3. SMALL HELPER FUNCTIONS
# =============================================================================

def to_snake_case(column_name):
    """Convert names such as LeadTime to lead_time."""
    name = str(column_name).strip().replace(" ", "_")
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    name = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", name)
    return name.lower()


def clean_text_column(series):
    """Standardize missing/blank text values."""
    series = series.astype("string").str.strip()
    return series.replace(["", "NULL", "nan", "None"], pd.NA)


def make_country_group(code, top_countries):
    """Keep Portugal separate; group other frequent countries by continent."""
    if pd.isna(code) or code not in top_countries:
        return "Others"

    if code == "PRT":
        return "PRT"

    continent = CONTINENT.get(code)
    if continent is None:
        return "Others"

    return continent


# =============================================================================
# 4. LOAD DATA AND FILTER ROWS
# =============================================================================

print("\n[1/8] Loading the original dataset...")

df = pd.read_csv(INPUT_PATH)
df.columns = [to_snake_case(col) for col in df.columns]
print("Original shape:", df.shape)

# Remove exact duplicate bookings first.
before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print("Exact duplicates removed:", before - len(df))

# Keep only bookings with at least one adult.
# Invalid/missing adult values are also removed by this condition.
before = len(df)
adult_count = pd.to_numeric(df["adults"], errors="coerce")
df = df.loc[adult_count >= 1].reset_index(drop=True)
print("Rows removed because adults < 1 or invalid:", before - len(df))
print("Rows remaining:", len(df))


# =============================================================================
# 5. NUMERIC FEATURES: CLEANING, OUTLIER CAPS, AND SCALING
# =============================================================================

print("\n[2/8] Preparing numeric features...")

numeric = pd.DataFrame(index=df.index)

numeric["lead_time"] = pd.to_numeric(df["lead_time"], errors="coerce")
numeric["adults"] = pd.to_numeric(df["adults"], errors="coerce")
numeric["special_requests"] = pd.to_numeric(
    df["total_of_special_requests"], errors="coerce"
)

children = pd.to_numeric(df["children"], errors="coerce").fillna(0)
babies = pd.to_numeric(df["babies"], errors="coerce").fillna(0)

# Keep the original project's definition:
# children_merged = number of children + 1 if the booking has any babies.
numeric["children_merged"] = children.clip(lower=0) + (babies > 0).astype(int)

# Negative values are invalid for these booking counts.
for column in ["lead_time", "adults", "special_requests"]:
    numeric.loc[numeric[column] < 0, column] = np.nan

# Replace missing numeric values with the column median.
numeric = numeric.fillna(numeric.median())

# Cap extreme values before scaling.
numeric["lead_time"] = numeric["lead_time"].clip(
    upper=numeric["lead_time"].quantile(CAP_QUANTILE)
)
numeric["special_requests"] = numeric["special_requests"].clip(
    upper=numeric["special_requests"].quantile(CAP_QUANTILE)
)
numeric["adults"] = numeric["adults"].clip(upper=4)
numeric["children_merged"] = numeric["children_merged"].clip(upper=4)

# RobustScaler scales each numeric feature using its median and interquartile range.
# Clipping afterwards limits unusually large scaled values.
scaled_numeric = pd.DataFrame(
    RobustScaler().fit_transform(numeric),
    columns=numeric.columns,
    index=df.index,
).clip(-CLIP_VALUE, CLIP_VALUE)

print("Numeric features prepared:", list(scaled_numeric.columns))


# =============================================================================
# 6. DATE FEATURES
# =============================================================================

print("\n[3/8] Creating date features...")

# Convert month names (January, February...) into month numbers.
month_names = {
    name.lower(): number
    for number, name in enumerate(calendar.month_name)
    if name
}

month = (
    df["arrival_date_month"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map(month_names)
)

# Also allow numeric month values if they exist in the source.
numeric_month = pd.to_numeric(df["arrival_date_month"], errors="coerce")
month = month.fillna(numeric_month)

arrival_date = pd.to_datetime(
    pd.DataFrame({
        "year": pd.to_numeric(df["arrival_date_year"], errors="coerce"),
        "month": month,
        "day": pd.to_numeric(df["arrival_date_day_of_month"], errors="coerce"),
    }),
    errors="coerce",
)

print("Invalid arrival dates:", int(arrival_date.isna().sum()))

# Fill any missing month values before calculating sine and cosine.
month = month.fillna(month.median())

# Friday, Saturday, and Sunday are treated as weekend days, matching the
# original preprocessing decision.
is_weekend = arrival_date.dt.dayofweek.isin([4, 5, 6]).astype(float)

date_features = pd.DataFrame({
    # Cyclic encoding keeps December and January close to each other.
    "month_sin": np.sin(2 * np.pi * month / 12),
    "month_cos": np.cos(2 * np.pi * month / 12),

    # Keep the original weekend feature weight.
    "is_weekend": is_weekend * ONEHOT_WEIGHT,
}, index=df.index)


# =============================================================================
# 7. COUNTRY AND OTHER CATEGORICAL FEATURES
# =============================================================================

print("\n[4/8] Preparing country and categorical features...")

country = clean_text_column(df["country"]).replace(COUNTRY_FIXES)

# Find the 15 most frequent country codes.
top_countries = country.value_counts().nlargest(TOP_N_COUNTRIES).index.tolist()
print("Top country codes:", top_countries)

# Convert country codes into Portugal / continent / Others groups.
country_group = country.map(
    lambda code: make_country_group(code, top_countries)
)

# One-hot encode country groups and apply the original 0.4 weight.
country_features = (
    pd.get_dummies(
        country_group,
        prefix="country",
        prefix_sep="=",
        dtype=float,
    )
    * ONEHOT_WEIGHT
)

# Process the remaining categorical columns in the same way:
# clean missing values -> group rare categories -> one-hot encode -> weight.
categorical_blocks = [country_features]

for column in CATEGORICAL_COLUMNS:
    values = clean_text_column(df[column]).fillna("Unknown")

    frequencies = values.value_counts(normalize=True)
    rare_categories = frequencies[frequencies < RARE_CAT_MIN_FRAC].index

    values = values.where(~values.isin(rare_categories), "Other")

    encoded = pd.get_dummies(
        values.astype(str),
        prefix=column,
        prefix_sep="=",
        dtype=float,
    ) * ONEHOT_WEIGHT

    categorical_blocks.append(encoded)


# =============================================================================
# 8. COMBINE FEATURES AND SAVE BOTH CSV FILES
# =============================================================================

print("\n[5/8] Combining all clustering features...")

X = pd.concat(
    [scaled_numeric, date_features] + categorical_blocks,
    axis=1,
)

# Remove columns that have the same value for every booking.
constant_columns = X.columns[X.nunique() <= 1].tolist()

if constant_columns:
    print("Removing constant columns:", constant_columns)
    X = X.drop(columns=constant_columns)

# Final safety checks.
assert not X.isna().any().any(), "The feature matrix contains missing values."
assert np.isfinite(X.to_numpy(dtype=float)).all(), "The feature matrix contains infinity."

# Important: X and df have the same index and row order.
# The reference CSV therefore matches each feature row exactly.
assert len(X) == len(df), "Feature/reference row counts do not match."

print("\n[6/8] Saving output files...")

os.makedirs(os.path.dirname(OUTPUT_PATH) or ".", exist_ok=True)
os.makedirs(os.path.dirname(REFERENCE_PATH) or ".", exist_ok=True)

X.to_csv(OUTPUT_PATH, index=False)
df.to_csv(REFERENCE_PATH, index=False)

print("\n[7/8] Finished.")
print("Feature matrix shape:", X.shape)
print("Reference shape:", df.shape)
print("Feature columns:", list(X.columns))
print("\nPreprocessed features saved to:", OUTPUT_PATH)
print("Reference data saved to:", REFERENCE_PATH)
print("\nUse the reference path in your model code's REFERENCE_CSV variable.")
