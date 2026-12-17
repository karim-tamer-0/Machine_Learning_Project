"""Milestone 2 preprocessing pipeline for Task A (ADR Regression).

Turns the shared base table (`All_models_data.csv`) into leak-free train/val/test
splits (`50,473` cleaned rows -> `35,329` train / `7,573` val / `7,571` test, `57`
features + `ADR` target) and saves `artifacts/regression_preprocessor.joblib`.
"""
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
# Resolve project root so `python src/Preprocessing/Regression/Regression_M2.py` works directly.
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from src.Preprocessing.Regression.features_M2 import DEFAULT_FEATURE_GROUPS, add_engineered_features

# =====================================================================
# SECTION 1: PATHS, LABEL-CLEANING THRESHOLD & DATA LOADING
# =====================================================================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "..", "..",".."))

input_path = os.path.join(project_root, "src", "data", "All_models_data.csv")
output_dir = os.path.join(project_root, "src", "data", "regression_data", "Milestone 2")
artifacts_dir = os.path.join(project_root, "artifacts")

# [DESIGN CHOICE] MIN_VALID_ADR = 11.25 is the IQR lower fence (Q1 - 1.5 * IQR) from EDA
# (see ADR_noise_check.py). Drops 90 implausible near-zero rates (mean ~$5.3, max $10.0)
# that reflect symbolic/complimentary entries rather than real hotel room pricing.
MIN_VALID_ADR = 11.25
# [VARIABLE / PARAM] Allows switching engineered feature groups via env var for ablations;
# defaults to ("B", "D") -> 5 calendar features added to the 52 base predictors = 57 total.
enabled_feature_groups = os.environ.get("M2_FEATURE_GROUPS", ",".join(DEFAULT_FEATURE_GROUPS))

# Ensure output and artifact paths are directories (replaces empty placeholder files if present).
for folder in [output_dir, artifacts_dir]:
    if os.path.isfile(folder):
        os.remove(folder)
    os.makedirs(folder, exist_ok=True)

df = pd.read_csv(input_path)
print("1. Initial shape from All_models_data.csv:", df.shape)

# =====================================================================
# SECTION 2: WHITESPACE CLEANUP, "NULL" PARSING & BINARY FLAGS
# =====================================================================
# [DESIGN CHOICE] H2.csv contains whitespace-padded strings (e.g., " NULL"), so strip
# column names and string cells before checking missing-value markers.
df.columns = df.columns.str.strip()
str_cols = df.select_dtypes(include=["object", "string"]).columns
for col in str_cols:
    df[col] = df[col].str.strip()

# Convert literal "NULL"/"nan" text markers into true pandas missing values (<NA>).
df = df.replace(["NULL", " NULL", "nan"], pd.NA)

# [DESIGN CHOICE] Agent and Company are arbitrary ID codes with high cardinality and many
# missing Company values. Collapsing them into 0/1 flags (HasAgent, HasCompany) preserves
# whether a booking came via an agency or corporate account without exploding one-hot width.
df["HasAgent"] = df["Agent"].notna().astype(int)
df["HasCompany"] = df["Company"].notna().astype(int)

# =====================================================================
# SECTION 3: DROP TARGET-LEAKAGE & RAW ID COLUMNS
# =====================================================================
# [LEAKAGE CONTROL] Prediction point = booking creation time.
# Anything recorded AFTER the reservation is created would not exist at inference time
# and leaks future outcomes into ADR prediction, so all post-booking columns are dropped.
columns_to_drop = [
    "IsCanceled",             # Leakage: Future cancellation outcome (Task B target)
    "ReservationStatus",      # Leakage: Final checkout/cancel status
    "ReservationStatusDate",  # Leakage: Date of final status
    "AssignedRoomType",       # Leakage: Assigned at check-in (ReservedRoomType is kept)
    "BookingChanges",         # Leakage: Changes made after booking was created
    "DaysInWaitingList",      # Leakage: Waiting time measured after booking entry
    "Agent",                  # Replaced by binary HasAgent (0/1)
    "Company",                # Replaced by binary HasCompany (0/1)
]
df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])
print("2. Shape after dropping leakage & ID columns:", df.shape)

# =====================================================================
# SECTION 4: EXTREME OUTLIER REMOVAL & PRE-SPLIT DEDUPLICATION
# =====================================================================
# [DESIGN CHOICE] Remove the single corrupted H2 row with ADR = 5400 (> 1000). Leaving an
# extreme label outlier heavily distorts squared-error losses (MSE/RMSE) in regression.
# High legitimate ADRs (up to ~510) are kept; train-only caps (300/350) did not help.
df = df[df["ADR"] <= 1000]

# [LEAKAGE CONTROL] Deduplicate BEFORE splitting so identical booking rows cannot land
# in both Train and Validation/Test (which would artificially inflate validation scores).
df = df.drop_duplicates().reset_index(drop=True)
print("3. Shape after removing ADR > 1000 outlier and duplicates:", df.shape)

# =====================================================================
# SECTION 5: CALENDAR MAPPING, COUNTRY GROUPING, LOW-ADR FILTER & B+D
# =====================================================================
# Convert text month names to integers 1..12 (preserves calendar order and lets
# features_M2.py construct full arrival dates).
month_map = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12
}
df["ArrivalDateMonth"] = df["ArrivalDateMonth"].map(month_map)

# Fill any remaining missing Country values with the training/cleaned mode.
df["Country"] = df["Country"].fillna(df["Country"].mode()[0])

# [DESIGN CHOICE] Group ~150+ rare countries outside the top 10 into "Other" (11 levels)
# to prevent sparse, noisy one-hot dummy columns.
# [LEAKAGE CONTROL] Re-run drop_duplicates() immediately after grouping: collapsing two
# rare country codes into "Other" can make previously distinct rows identical pre-split.
top_10_countries = df["Country"].value_counts().nlargest(10).index
df["Country"] = df["Country"].where(df["Country"].isin(top_10_countries), "Other")
df = df.drop_duplicates().reset_index(drop=True)
print("4. Shape after country grouping and post-grouping deduplication:", df.shape)

# [DESIGN CHOICE] Drop (do NOT clip) implausible low-ADR rows (< 11.25) before splitting:
# clipping would turn corrupted/symbolic rates into fake $11.25 commercial bookings.
rows_before_low_adr_removal = len(df)
low_adr_mask = df["ADR"] < MIN_VALID_ADR
removed_low_adr = df.loc[low_adr_mask, "ADR"]
# Sanity assertion verifying the documented EDA count of exactly 90 low-ADR rows.
assert len(removed_low_adr) == 90, f"Expected 90 low-ADR rows, found {len(removed_low_adr)}"
print(f"5. Low-ADR rows removed (ADR < {MIN_VALID_ADR}): {len(removed_low_adr)}")
print(f"   Max ADR among removed rows: {removed_low_adr.max()}")
df = df.loc[~low_adr_mask].reset_index(drop=True)
print(f"6. Row count before/after low-ADR removal: {rows_before_low_adr_removal} / {len(df)}")

# Add stateless row-wise engineered features (default B+D: 5 calendar features).
df = add_engineered_features(df, enabled_feature_groups)
print(f"   Engineered groups: {enabled_feature_groups}; columns now {df.shape[1]}")

# Save the human-readable cleaned table (50,473 rows x 30 cols) before encoding/scaling.
df.to_csv(os.path.join(output_dir, "regression_cleaned.csv"), index=False)

# =====================================================================
# SECTION 6: TRAIN (70%) / VALIDATION (15%) / TEST (15%) SPLIT
# =====================================================================
# [LEAKAGE CONTROL] Golden rule: ALWAYS split BEFORE fitting encoders or scalers so
# validation/test distributions never influence training means, stds, or categories.
X = df.drop(columns=["ADR"])
y = df["ADR"]

# [ML CONCEPT] Two-stage split with fixed seed=42 for exact reproducibility:
# Stage 1: Hold out 15% locked Test (7,571 rows), leaving 85% in X_temp.
# Stage 2: Take 0.1765 of 85% (0.85 * 0.1765 ~= 15.0%) for Validation (7,573 rows),
#          leaving 70% for Training (35,329 rows).
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1765, random_state=42)

# Verify no rows were lost or duplicated during splitting.
split_total_before = len(df)
split_total_after = len(X_train) + len(X_val) + len(X_test)
assert split_total_after == split_total_before
print(f"7. Split rows before/after: {split_total_before} / {split_total_after} "
      f"(train={len(X_train)}, val={len(X_val)}, test={len(X_test)})")

# =====================================================================
# SECTION 7: ONE-HOT ENCODING & STANDARD SCALING (FIT ON TRAIN ONLY)
# =====================================================================
# [VARIABLE / PARAM] 7 nominal categorical columns vs 22 numeric/binary/calendar columns.
categorical_cols = [
    "Meal", "Country", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "DepositType", "CustomerType"
]
numerical_cols = [col for col in X_train.columns if col not in categorical_cols]

# [ML CONCEPT] OneHotEncoder fitted on X_train ONLY:
# - drop="first": removes 1 reference category per column to avoid the dummy-variable trap
#   (perfect multicollinearity) in linear models; expands 7 cols -> 35 binary dummies.
# - sparse_output=False: returns a dense array for easy DataFrame wrapping.
# - handle_unknown="ignore": encodes unseen val/test/production categories as all zeros.
encoder = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
encoder.fit(X_train[categorical_cols])

# [ML CONCEPT] StandardScaler fitted on X_train ONLY: computes z = (x - mean_train) / std_train.
# [DESIGN CHOICE] Tree models (Random Forest, XGBoost) are scale-invariant, so scaling
# neither helps nor hurts RF, while letting Linear models, PCA, RF, and XGBoost share
# one unified, leak-free feature matrix (22 scaled numeric + 35 one-hot = 57 features).
scaler = StandardScaler()
scaler.fit(X_train[numerical_cols])


def apply_preprocessing(X_split, y_split):
    """Transform one split using the train-fitted scaler and encoder, keeping ADR unscaled."""
    # Transform numerical features using train mean and standard deviation.
    num_df = pd.DataFrame(
        scaler.transform(X_split[numerical_cols]),
        columns=numerical_cols,
        index=X_split.index
    )
    # Transform categorical features into binary dummy columns.
    cat_df = pd.DataFrame(
        encoder.transform(X_split[categorical_cols]),
        columns=encoder.get_feature_names_out(categorical_cols),
        index=X_split.index
    )
    # Recombine 22 numeric + 35 one-hot columns = 57 predictors, plus raw dollar target ADR.
    final_df = pd.concat([num_df, cat_df], axis=1)
    final_df["ADR"] = y_split.values
    return final_df


train_final = apply_preprocessing(X_train, y_train)
val_final = apply_preprocessing(X_val, y_val)
test_final = apply_preprocessing(X_test, y_test)

# =====================================================================
# SECTION 8: EXPORT PREPROCESSED SPLITS & INFERENCE ARTIFACT
# =====================================================================
train_final.to_csv(os.path.join(output_dir, "train_regression.csv"), index=False)
val_final.to_csv(os.path.join(output_dir, "val_regression.csv"), index=False)
test_final.to_csv(os.path.join(output_dir, "test_regression.csv"), index=False)

# [DESIGN CHOICE] Save fitted scaler, encoder, top_10_countries, and exact feature_columns
# order to regression_preprocessor.joblib so inference (regression_inference.py) reproduces
# the exact training transformation on raw bookings without ever refitting.
feature_columns = numerical_cols + list(encoder.get_feature_names_out(categorical_cols))
joblib.dump(
    {"scaler": scaler, "encoder": encoder, "top_10_countries": list(top_10_countries), "feature_columns": feature_columns},
    os.path.join(artifacts_dir, "regression_preprocessor.joblib")
)

print("8. Saved preprocessed splits successfully!")
print("   Train shape:", train_final.shape)
print("   Val shape  :", val_final.shape)
print("   Test shape :", test_final.shape)

# =====================================================================
# SECTION 9: QUALITY ASSURANCE DIAGNOSTICS
# =====================================================================
print("\n================ DATA QUALITY INSPECTION ================")
print(f"1. Any missing values in Train? {train_final.isnull().sum().sum() == 0}")
print(f"2. Any missing values in Val?   {val_final.isnull().sum().sum() == 0}")
print(f"3. Any missing values in Test?  {test_final.isnull().sum().sum() == 0}")
print("\n4. Target Variable (ADR) Summary on Train:")
print(train_final["ADR"].describe())
print("\n5. First 5 Features in Train:")
print(list(train_final.columns[:5]))
print("=========================================================")