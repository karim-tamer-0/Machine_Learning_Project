# Task A (Regression — ADR Prediction): Preprocessing Cleanup & Baseline Fix for Milestone 2

**Author:** Ahmed Abdelbaset (`ahmedlocal` / `AhmedAbdelbaset`)

**Course:** CSE 382 — Introduction to Machine Learning

**Team:** Team 28

**Target Variable:** Average Daily Rate (`ADR`)

**Dataset:** City Hotel (`H2.csv` — 79,330 raw records; `All_models_data.csv` — 78,092 shared records)

**Repository:** <https://github.com/karim-tamer-0/Machine_Learning_Project>

## 1. Overview & Motivation

In Milestone 1, temporary post-processing scripts (**Version 2** via `Regression2.py` and **Version 3** via `Regression3.py`) were created as workarounds around two structural issues in the initial regression preprocessing pipeline (`src/Preprocessing/Regression.py`, originally authored by Hamzah Elleithy):

1. **Padded `"NULL"` Strings Breaking `HasAgent` & `HasCompany`:** Raw values in `H2.csv` were padded with leading spaces (e.g., `"       NULL"`). Without stripping whitespace first, `.replace(["NULL", " NULL", "nan"], pd.NA)` failed to match them—causing `HasAgent` and `HasCompany` to evaluate to `1` across all rows (and `0.0` with zero variance after `StandardScaler`). Version 2 and Version 3 worked around this by dropping both columns.

2. **Trailing Whitespace & Post-Split Country Grouping:** Category strings contained trailing whitespace (creating padded headers like `"Meal_FB       "`), and country grouping occurred after `train_test_split`, allowing rows that differed only by rare countries to leak across splits after being grouped into `"Other"`.

For **Milestone 2**, I performed a complete repository and pipeline consolidation:

* **Removed Superseded Pipelines & Milestone 1 Outputs from the Repository:** I removed the intermediate Version 2 and Version 3 preprocessing directories/scripts as well as the Milestone 1 regression output directories from the active Git repository so that **only the graded Milestone 2 files remain in the repository**.

* **Saved Local Archives on My Laptop:** I saved a complete archive of the removed Version 2 and Version 3 directories along with the Milestone 1 outputs locally on my laptop for historical comparison and backup during the live grading discussion.

* **Unified Hamzah's Preprocessing Pipeline (`Regression_M2.py`):** I integrated all Milestone 2 fixes directly into Hamzah's preprocessing pipeline (`src/Preprocessing/Regression/Regression_M2.py`), tagging my updates with `#M2` comments while preserving the core 70/15/15 split, `OneHotEncoder`, and `StandardScaler` logic.

## 2. Key Preprocessing Updates (`Regression_M2.py`)

### 2.1 Consolidation & Repository Streamlining

* Replaced the multi-stage post-processing patches (`Regression2.py` and `Regression3.py`) with a single, self-contained, reproducible pipeline (`src/Preprocessing/Regression/Regression_M2.py`) building directly from `src/data/All_models_data.csv` (`78,092 × 31`).

* Removed superseded preprocessing folders and Milestone 1 output folders from the repository and archived them on my laptop so the repository stays clean and contains strictly the deliverables evaluated in Milestone 2.

### 2.2 Whitespace Stripping & Recovery of `HasAgent` and `HasCompany` (`#M2`)

* Added leading/trailing whitespace stripping (`.str.strip()`) to all column headers and string columns **before** matching `"NULL"` tokens and **before** one-hot encoding.

* **Recovered Predictive Signal (`~0.4%` gain):** Stripping `"       NULL"` $\rightarrow$ `"NULL"` properly distinguishes direct bookings (`0`) from agency/corporate bookings (`1`), restoring real binary variance to both features instead of dropping them:

  * **`HasAgent`:** `45,802` ones (`1`) / `4,761` zeros (`0`) in `regression_cleaned.csv`.

  * **`HasCompany`:** `2,314` ones (`1`) / `48,249` zeros (`0`) in `regression_cleaned.csv`.

* **Clean Encoded Feature Names:** Eliminated trailing whitespace from all 11 previously padded one-hot encoded headers (`Meal_FB`, `Meal_HB`, `Meal_SC`, `ReservedRoomType_B`–`G`, `DepositType_Non Refund`, `DepositType_Refundable`).

### 2.3 Pre-Split Country Grouping & Deduplication (`#M2`)

* Moved rare-country grouping (retaining the top 10 countries and mapping the rest to `"Other"`) and post-grouping deduplication **before** the 70% / 15% / 15% `train_test_split` (`random_state=42`).

* Prevented identical records (bookings differing only by a rare country code before `"Other"` grouping) from leaking across training, validation, and test sets.

* Fitted `OneHotEncoder(drop="first", handle_unknown="ignore")` and `StandardScaler` strictly on `X_train` only, saving the fitted preprocessor artifact to `artifacts/regression_preprocessor.joblib`.

## 3. Active Repository Dataset & Output Assets

| Asset | Path in Repository | Shape / Contents | Missing Values | Notes | 
| ----- | ----- | ----- | ----- | ----- | 
| **Cleaned Pre-Split Data** | `src/data/regression_data/Milestone 2/regression_cleaned.csv` | `50,563 × 25` | `0` | Deduplicated post-country-grouping; includes `HasAgent` & `HasCompany` | 
| **Training Split (70%)** | `src/data/regression_data/Milestone 2/train_regression.csv` | `35,392 × 51` | `0` | `50` standardized/one-hot features + `ADR` target | 
| **Validation Split (15%)** | `src/data/regression_data/Milestone 2/val_regression.csv` | `7,586 × 51` | `0` | Transformed using `train`-fitted preprocessor only | 
| **Test Split (15%)** | `src/data/regression_data/Milestone 2/test_regression.csv` | `7,585 × 51` | `0` | Held out / locked until final model evaluation | 
| **Milestone 2 Baseline Outputs** | `outputs/regression/Milestone 2/` | 5 output files | — | `baseline_cv_metrics.csv`, `baseline_validation_metrics.csv`, `linear_regression_coefficients.csv`, `linear_regression_predictions_val.csv`, `linear_regression_residuals.png` | 
| **Archived Files (Local Laptop Only)** | Local archive on my laptop (removed from repo) | Version 2, Version 3 & Milestone 1 outputs | — | Kept locally on my laptop for backup/reference so the repo holds only graded files | 

## 4. Baseline Fix & Performance Impact (`baseline_M2.py`)

### 4.1 Baseline Pipeline Alignment

* I updated the Linear Regression baseline (`src/regression/baseline_M2.py`) to load data exclusively from `src/data/regression_data/Milestone 2/` and write all evaluation outputs to `outputs/regression/Milestone 2/`.

* I kept the core baseline modeling logic (`VarianceThreshold(0.0)` $\rightarrow$ `LinearRegression()`, 5-fold `KFold(n_splits=5, shuffle=True, random_state=42)`) identical to Milestone 1 for a controlled comparison.

### 4.2 Quantitative Comparison (5-Fold Cross-Validation on Training Split)

| Metric (5-Fold CV) | Milestone 1 (Version 2 — Archived) | Version 3 (No Flags — Archived) | Milestone 2 (Unified Pipeline + `HasAgent` & `HasCompany`) | Net Change (M2 vs. V3) | Net Change (M2 vs. V2) | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **CV** $R^2$ **Mean** *(higher is better)* | `0.593168` | `0.594047` | **`0.594442`** | **`+0.000395`** | **`+0.001274`** | 
| **CV** $R^2$ **Std** | `0.008958` | `0.003658` | **`0.012200`** | `+0.008542` | `+0.003242` | 
| **Train** $R^2$ **Mean** | `0.595372` | `0.596365` | **`0.596569`** | `+0.000204` | `+0.001197` | 
| **CV RMSE Mean** *(lower is better)* | `$25.1632` | `$25.1875` | **`$25.1077`** | **`-$0.0798`** | **`-$0.0555`** | 
| **CV RMSE Std** | `$0.4419` | `$0.1733` | **`$0.4298`** | `+$0.2566` | `-$0.0121` | 
| **CV MAE Mean** *(lower is better)* | `$18.9258` | `$18.9174` | **`$18.9506`** | `+$0.0333` | `+$0.0248` | 
| **Fit Time / Fold (s)** | `0.0874s` | `0.0860s` | **`0.0889s`** | `+0.0030s` | `+0.0015s` | 

### 4.3 Interpretation of Results

* **Contribution of `HasAgent` & `HasCompany` (`~0.4%` Gain):** Stripping padded whitespace and restoring `HasAgent` and `HasCompany` added real booking-channel signal (`~0.4%` improvement), raising 5-fold CV $R^2$ to `0.594442` and reducing CV `RMSE` by **`-$0.08`** (`$25.19` $\rightarrow$ `$25.11`) relative to the unflagged deduplicated split.

* **Why `MAE` Shifted Slightly (+`$0.03`) While `RMSE` Dropped:** Ordinary Least Squares minimizes squared error ($\text{MSE}/\text{RMSE}$), so recovering `HasAgent` and `HasCompany` reduced larger pricing misses on agency/corporate bookings while shifting typical mid-range predictions by \~3 cents.

* **Value for Non-Linear Models:** Retaining `HasAgent` and `HasCompany` gives **Random Forest** and **XGBoost** in Milestone 2 informative binary split interactions (`LeadTime`, `DepositType`, `ReservedRoomType`) while keeping a consistent 50-feature schema across all regression models.

## 5. Reproduction Commands

Run all commands from the repository root (`Machine_Learning_Project`) using `.venv1`:

```powershell
# 1. Generate consolidated Milestone 2 datasets under src/data/regression_data/Milestone 2/
.venv1\Scripts\python.exe src\Preprocessing\Regression\Regression_M2.py

# 2. Run 5-fold CV baseline evaluation (saves baseline_cv_metrics.csv to outputs/regression/Milestone 2/)
.venv1\Scripts\python.exe -m src.regression.baseline_M2

# 3. Generate validation metrics, coefficients, predictions, and residual plot in outputs/regression/Milestone 2/
.venv1\Scripts\python.exe -c "from src.regression.baseline_M2 import run_validation_report; run_validation_report('all')"
```