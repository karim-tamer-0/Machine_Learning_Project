import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
# M2 - Allow direct script execution to import project packages from the repository root.
import sys
# M2 - Resolve the repository root from this preprocessing file's location.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
# M2 - Import additive row-wise features without changing any existing feature.
from src.Preprocessing.Regression.features_M2 import DEFAULT_FEATURE_GROUPS, add_engineered_features

# =====================================================================
# 1. LOAD DATA FROM `All_models_data.csv`
# =====================================================================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "..", "..",".."))

input_path = os.path.join(project_root, "src", "data", "All_models_data.csv")
#M2 - Save Milestone 2 regression datasets into src/data/regression_data/Milestone 2
output_dir = os.path.join(project_root, "src", "data", "regression_data", "Milestone 2")
artifacts_dir = os.path.join(project_root, "artifacts")

# M2 - One-time label-cleaning threshold: IQR lower fence from full-dataset EDA.
# M2 - Removed low-ADR rows have mean ADR about 5.3, which is implausible for a hotel room.
# M2 - This fixed filter is applied equally to train/val/test and is not a fitted model parameter.
MIN_VALID_ADR = 11.25
# M2 - Allow engineered feature groups to be switched without editing existing preprocessing.
enabled_feature_groups = os.environ.get("M2_FEATURE_GROUPS", ",".join(DEFAULT_FEATURE_GROUPS))

# If `regression_data` or `artifacts` is an empty placeholder file, turn it into a folder
for folder in [output_dir, artifacts_dir]:
    if os.path.isfile(folder):
        os.remove(folder)
    os.makedirs(folder, exist_ok=True)

df = pd.read_csv(input_path)
print("1. Initial shape from All_models_data.csv:", df.shape)

# =====================================================================
# 2. CONVERT "NULL" TEXT STRINGS & CREATE AGENT/COMPANY FLAGS
# =====================================================================
#M2 - Remove leading/trailing spaces from column headers and string cells so padded "NULL" values match
df.columns = df.columns.str.strip()
str_cols = df.select_dtypes(include=["object", "string"]).columns
for col in str_cols:
    df[col] = df[col].str.strip()

# In H2.csv, missing Agent/Company/Country values are written as the word "NULL"
df = df.replace(["NULL", " NULL", "nan"], pd.NA)

# Create simple 0/1 flags for whether an Agent or Company was used
df["HasAgent"] = df["Agent"].notna().astype(int)
df["HasCompany"] = df["Company"].notna().astype(int)

# =====================================================================
# 3. DROP LEAKAGE COLUMNS & RAW ID COLUMNS
# =====================================================================
# We predict ADR at initial booking creation. Anything that happens LATER is leakage.
columns_to_drop = [
    "IsCanceled",             # Leakage: Future cancellation outcome (Task B target)
    "ReservationStatus",      # Leakage: Final checkout/cancel status
    "ReservationStatusDate",  # Leakage: Date of final status
    "AssignedRoomType",       # Leakage: Assigned at check-in (ReservedRoomType is kept)
    "BookingChanges",         # Leakage: Changes made after booking was created
    "DaysInWaitingList",      # Leakage: Waiting time measured after booking entry
    "Agent",                  # Replaced by HasAgent (0/1)
    "Company",                # Replaced by HasCompany (0/1)
]
df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])
print("2. Shape after dropping leakage & ID columns:", df.shape)

# =====================================================================
# 4. DROP EXTREME OUTLIER & DUPLICATE ROWS
# =====================================================================
# H2.csv has 1 corrupted row where ADR = 5400, which ruins Linear Regression
df = df[df["ADR"] <= 1000]

# Remove exact duplicate rows so identical rows don't appear in both Train and Test
df = df.drop_duplicates().reset_index(drop=True)
print("3. Shape after removing ADR > 1000 outlier and duplicates:", df.shape)

# =====================================================================
# 5. SIMPLE FEATURE PREPARATION
# =====================================================================
# Convert ArrivalDateMonth from text ("January".."December") to numbers (1..12)
month_map = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12
}
df["ArrivalDateMonth"] = df["ArrivalDateMonth"].map(month_map)

# Fill any remaining missing Country values with the mode
df["Country"] = df["Country"].fillna(df["Country"].mode()[0])

#M2 - Group rare countries into "Other" and drop newly identical rows before splitting to prevent split leakage
top_10_countries = df["Country"].value_counts().nlargest(10).index
df["Country"] = df["Country"].where(df["Country"].isin(top_10_countries), "Other")
df = df.drop_duplicates().reset_index(drop=True)
print("4. Shape after country grouping and post-grouping deduplication:", df.shape)

# M2 - Remove implausible low-ADR labels before splitting so all splits share the same filter.
# M2 - The threshold provenance is the IQR lower fence (Q1 - 1.5 * IQR) computed during full-dataset EDA.
rows_before_low_adr_removal = len(df)
low_adr_mask = df["ADR"] < MIN_VALID_ADR
removed_low_adr = df.loc[low_adr_mask, "ADR"]
# M2 - Guard the documented EDA count of exactly 90 low-ADR rows.
assert len(removed_low_adr) == 90, f"Expected 90 low-ADR rows, found {len(removed_low_adr)}"
# M2 - Print the removal count and the maximum removed ADR (expected 10.0).
print(f"5. Low-ADR rows removed (ADR < {MIN_VALID_ADR}): {len(removed_low_adr)}")
print(f"   Max ADR among removed rows: {removed_low_adr.max()}")
# M2 - Drop the low-ADR rows, not clip them.
df = df.loc[~low_adr_mask].reset_index(drop=True)
print(f"6. Row count before/after low-ADR removal: {rows_before_low_adr_removal} / {len(df)}")
# M2 - Add the enabled row-wise engineered features after label cleaning and before splitting.
df = add_engineered_features(df, enabled_feature_groups)
# M2 - Report the configured groups and the resulting column count for reproducibility.
print(f"   Engineered groups: {enabled_feature_groups}; columns now {df.shape[1]}")

# Save the clean, readable dataset before splitting/scaling
df.to_csv(os.path.join(output_dir, "regression_cleaned.csv"), index=False)

# =====================================================================
# 6. SPLIT INTO TRAIN (70%), VALIDATION (15%), AND TEST (15%)
# =====================================================================
# MUST split BEFORE fitting encoders or scalers to prevent Data Leakage!
X = df.drop(columns=["ADR"])
y = df["ADR"]

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1765, random_state=42)

# M2 - Print split row counts before and after using the unchanged 70/15/15 protocol.
split_total_before = len(df)
# M2 - All rows must be assigned to exactly one split.
split_total_after = len(X_train) + len(X_val) + len(X_test)
# M2 - Guard against accidental row loss or duplication during splitting.
assert split_total_after == split_total_before
# M2 - Report the split counts used by every downstream regression model.
print(f"7. Split rows before/after: {split_total_before} / {split_total_after} "
      f"(train={len(X_train)}, val={len(X_val)}, test={len(X_test)})")

# =====================================================================
# 7. ONE-HOT ENCODE CATEGORICALS & SCALE NUMERICALS (FIT ON TRAIN ONLY)
# =====================================================================
categorical_cols = [
    "Meal", "Country", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "DepositType", "CustomerType"
]
numerical_cols = [col for col in X_train.columns if col not in categorical_cols]

# Fit OneHotEncoder on X_train ONLY (drop='first' prevents multicollinearity in Linear Regression)
encoder = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
encoder.fit(X_train[categorical_cols])

# Fit StandardScaler on X_train ONLY
scaler = StandardScaler()
scaler.fit(X_train[numerical_cols])

def apply_preprocessing(X_split, y_split):
    # Scale numerical columns
    num_df = pd.DataFrame(
        scaler.transform(X_split[numerical_cols]),
        columns=numerical_cols,
        index=X_split.index
    )
    # Encode categorical columns
    cat_df = pd.DataFrame(
        encoder.transform(X_split[categorical_cols]),
        columns=encoder.get_feature_names_out(categorical_cols),
        index=X_split.index
    )
    # Combine back together with target ADR
    final_df = pd.concat([num_df, cat_df], axis=1)
    final_df["ADR"] = y_split.values
    return final_df

train_final = apply_preprocessing(X_train, y_train)
val_final = apply_preprocessing(X_val, y_val)
test_final = apply_preprocessing(X_test, y_test)

# =====================================================================
# 8. SAVE CSVs TO `src/data/regression_data/Milestone 2` & ARTIFACT TO `artifacts`
# =====================================================================
train_final.to_csv(os.path.join(output_dir, "train_regression.csv"), index=False)
val_final.to_csv(os.path.join(output_dir, "val_regression.csv"), index=False)
test_final.to_csv(os.path.join(output_dir, "test_regression.csv"), index=False)

# M2 - Store the final model input column order alongside the fitted preprocessing objects.
feature_columns = numerical_cols + list(encoder.get_feature_names_out(categorical_cols))
# M2 - Save the exact output feature names so inference can validate its input columns.
joblib.dump(
    # M2 - Include the saved feature-name order in the preprocessing artifact.
    {"scaler": scaler, "encoder": encoder, "top_10_countries": list(top_10_countries), "feature_columns": feature_columns},
    os.path.join(artifacts_dir, "regression_preprocessor.joblib")
)

# M2 - Renumber the completion message after adding the low-ADR and split diagnostics.
print("8. Saved preprocessed splits successfully!")
print("   Train shape:", train_final.shape)
print("   Val shape  :", val_final.shape)
print("   Test shape :", test_final.shape)

# =====================================================================
# 9. INSPECT PROCESSED DATA FOR QUALITY ASSURANCE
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