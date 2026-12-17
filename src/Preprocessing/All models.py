"""Stage 0 shared dataset cleaning: raw City Hotel data (H2.csv) -> All_models_data.csv.

Applies fixed, domain-validity cleaning rules shared across all project tasks
(Classification, Regression, Clustering) before any task-specific preprocessing.
"""
import pandas as pd
import os

# =====================================================================
# SECTION 1: LOAD RAW CITY HOTEL (H2) DATASET
# =====================================================================
# [VARIABLE / PARAM] df: Raw H2 dataset (79,330 booking rows x 31 columns).
df = pd.read_csv(
    'https://raw.githubusercontent.com/karim-tamer-0/Machine_Learning_Project/d1893f4709bbc6cdcc358064e15796f1b795262e/data/H2.csv'
)

# =====================================================================
# SECTION 2: MISSING VALUE IMPUTATION
# =====================================================================
# [DESIGN CHOICE] Blank Children values mean 0 children; cast from float (due to NaNs) to int.
df['Children'] = df['Children'].fillna(0).astype(int)

# [ML CONCEPT] Categorical mode imputation: fill missing Country values with the most
# frequent country in the dataset ('PRT'), avoiding row loss for missing origin codes.
country_mode = df['Country'].mode()[0]
df['Country'] = df['Country'].fillna(country_mode)

# =====================================================================
# SECTION 3: DOMAIN VALIDITY FILTERING (REMOVE IMPOSSIBLE BOOKINGS)
# =====================================================================
# [LEAKAGE CONTROL] All filters below are fixed deterministic domain rules (not fitted
# statistics like means or quantiles), so applying them pre-split causes zero data leakage.

# Remove free/complimentary or erroneous non-positive rates (Task A predicts commercial ADR).
df = df[df['ADR'] > 0]

# Remove non-stay bookings with 0 total nights.
df = df[(df['StaysInWeekNights'] + df['StaysInWeekendNights']) > 0]

# Remove ghost bookings with 0 total guests.
df = df[(df['Children'] + df['Adults'] + df['Babies']) > 0]

# =====================================================================
# SECTION 4: VERIFY CLEANING & EXPORT SHARED BASE DATASET
# =====================================================================
print("Dataset shape after cleaning:", df.shape)
print("Remaining NAs in 'Children':", df['Children'].isna().sum())
print("Remaining NAs in 'Country':", df['Country'].isna().sum())

# Save to src/data/All_models_data.csv
current_script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_script_dir, "..", ".."))
target_dir = os.path.join(project_root, "src", "data")
target_file = os.path.join(target_dir, "All_models_data.csv")
os.makedirs(target_dir, exist_ok=True)
df.to_csv(target_file, index=False, header=True)