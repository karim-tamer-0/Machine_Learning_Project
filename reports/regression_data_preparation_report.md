# Milestone 2: Task A - Regression Data Preparation & Leakage Audit Report

**Team 28 | CSE382: Introduction to Machine Learning**  
**Target Variable:** Average Daily Rate (`ADR`)  
**Dataset:** Hotel bookings (`H2.csv` - 79,330 initial bookings)  
**Active pipeline:** `src/Preprocessing/Regression/Regression_M2.py`  
**Active data:** `src/data/regression_data/Milestone 2/`

## 1. Executive Summary

This report documents the data understanding, leakage prevention audit, row-level cleaning, feature engineering, and split integrity checks for **Task A (Linear Regression / ADR Prediction)** using the active **Milestone 2** data.

Milestone 2 starts from the shared cleaned booking table, rebuilds the `HasAgent` and `HasCompany` flags correctly, removes the `ADR = 5400` outlier and exact duplicates, groups rare countries into `Other` before the final deduplication and split, removes implausible low-ADR labels (`ADR < 11.25`) before splitting, and then fits the one-hot encoder and scaler **strictly on the training partition**. The former post-split country-regrouping block was removed because it could recreate duplicates after the split and incorrectly restore `Country_USA`.

**Post-split-change note:** the low-ADR filter changed the row counts and regenerated the splits. The Linear Regression baseline below reflects the regenerated data; the PCA, Random Forest, and XGBoost sections are retained as historical results and must be rerun before being reported as current. See `reports/ADR_outlier_handling_M2.md`.

**Feature-engineering update:** the active regression matrix now adds selected row-wise groups B+D, changing the split shape from 52 to 57 predictors (58 CSV columns including `ADR`); the cleaned CSV has 30 columns. Shape and metric references to 61, 62, 52, 53, or 51 below are historical and must be rerun. See `reports/ADR_feature_engineering_M2.md`.

## 2. Prediction Point & Feature Eligibility (Leakage Audit)

The prediction point is **at initial booking creation in the hotel Property Management System (PMS)**. Any variable recorded after the initial request, or reflecting final stay outcomes, is excluded.

### Dropped Post-Booking Leakage & ID Variables

1. **`IsCanceled`**: target variable for Task B; cancellation status is finalized after booking.
2. **`ReservationStatus`**: final disposition (`Check-Out`, `Canceled`, `No-Show`) at the end of the stay.
3. **`ReservationStatusDate`**: timestamp of the final reservation status update.
4. **`AssignedRoomType`**: room type assigned at check-in, often after an operational upgrade.
5. **`BookingChanges`**: cumulative count of modifications after booking creation.
6. **`DaysInWaitingList`**: time the booking spent on the waiting list before confirmation.
7. **`Agent` and `Company`**: high-cardinality IDs with padded literal `"NULL"` strings. The raw columns are dropped, but `HasAgent` and `HasCompany` are retained as repaired binary flags.

## 3. Data Understanding & Zero-Inflation Analysis

A raw-data inspection across the 79,330 records showed the following zero-inflation distribution. It is descriptive only and does not determine the final Milestone 2 feature matrix.

| Feature | Zero count (%) | Interpretation and handling |
|-|:-:|-|
| **`Babies`** | 99.55% | Rare family demographic; retained as a count feature. |
| **`PreviousBookingsNotCanceled`** | 98.25% | Guest history indicator; preserved. |
| **`IsRepeatedGuest`** | 79.91% | Guest loyalty flag; preserved. |
| **`RequiredCarParkingSpaces`** | 97.60% | Rare parking request; preserved as a behavioral indicator. |
| **`DaysInWaitingList`** | 95.61% | Highly sparse waiting-list duration; dropped by the leakage audit. |
| **`Children`** | 93.53% | Missing/zero reliably indicates no children; imputed with 0. |
| **`PreviousCancellations`** | 93.21% | Behavioral risk signal; preserved. |
| **`BookingChanges`** | 87.31% | Post-booking amendment count; dropped because of lifecycle leakage. |
| **`TotalOfSpecialRequests`** | 60.51% | Customer engagement indicator; preserved. |

Sparse behavioral features were preserved rather than dropped by an arbitrary threshold. They represent rare conditions, not collection artifacts.

## 4. Row-Level Cleaning Workflow

1. **Target filtering:** remove rows with `ADR <= 0` (complimentary rooms and entry errors).
2. **Outlier removal:** remove the single corrupted `ADR = 5400` record. OLS minimizes squared error, so this point would otherwise distort coefficients.
3. **Duplicate removal before splitting:** remove exact duplicate rows from the cleaned table.
4. **Country grouping:** group countries outside the fixed top 10 (`PRT`, `FRA`, `GBR`, `DEU`, `ESP`, `ITA`, `BEL`, `BRA`, `NLD`, `USA`) into `Other`.
5. **Duplicate removal after grouping:** remove any new exact duplicates created by grouping.
6. **Low-ADR label cleaning:** remove rows with `ADR < 11.25` (the IQR lower fence from EDA) before splitting so the same filter applies to train, validation, and test.
7. **Split:** create 70% / 15% / 15% train/validation/test partitions with seed 42.
8. **Verification:** confirm zero duplicate rows within each split and zero overlap across splits.
9. **Fit transformations:** fit the one-hot encoder and scaler on the training split only.

The old pipeline grouped rare countries **after** splitting, which could create identical rows across partitions. Milestone 2 groups before the final deduplication and split, then removes the post-split regrouping block entirely.

**Row-count trail:**

- Raw `H2.csv`: 79,330 rows.
- Shared upstream-cleaned input: 78,092 rows.
- After `ADR <= 0`, outlier removal, and exact duplicate removal: 50,799 rows.
- After rare-country grouping and final duplicate removal: 50,563 rows.
- After low-ADR removal (`ADR < 11.25`): **50,473 rows** (`regression_cleaned.csv`, 25 columns).
- Final split sizes: **35,329 train / 7,573 validation / 7,571 test** rows, each with 53 columns (52 features plus `ADR`).
- **Current B+D update:** the active split now has 58 columns (57 features plus `ADR`), and `regression_cleaned.csv` has 30 columns. The 52-feature/53-column counts in this historical section are not current.

`HasAgent` and `HasCompany` counts in the cleaned table:

- `HasAgent`: 45,748 ones, 4,725 zeros.
- `HasCompany`: 2,309 ones, 48,164 zeros.

## 5. Feature Engineering & Preprocessing Pipeline

- **Text normalization:** column names and categorical values (`Meal`, `Country`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `DepositType`, `CustomerType`) are stripped of surrounding whitespace before grouping and encoding.
- **Binary flags:** `HasAgent` and `HasCompany` are built from the padded raw strings after stripping, so they are not constant.
- **Temporal mapping:** `ArrivalDateMonth` is mapped from text to integer (`1`-`12`).
- **High-cardinality categorical handling:** countries outside the fixed top 10 are grouped into `Other` before the final deduplication and split. The list is fixed in `Regression_M2.py`; it is not recomputed per split.
- **Dummy-variable trap:** `OneHotEncoder(drop='first', handle_unknown='ignore')` is used for linear regression.
- **Numerical scaling:** `StandardScaler` is fitted strictly on `X_train` and then applied to validation/test.

## 6. Train / Validation / Test Split Strategy

The Milestone 2 cleaned table is partitioned with `random_state=42` into:

- **Training set (70%):** 35,329 rows, used to fit the encoder, scaler, and regression weights.
- **Validation set (15%):** 7,573 rows, used for model selection and evaluation.
- **Test set (15%):** 7,571 rows, locked until final evaluation.

All split matrices are saved under `src/data/regression_data/Milestone 2/`:

- `train_regression.csv` (35,329 x 53)
- `val_regression.csv` (7,573 x 53)
- `test_regression.csv` (7,571 x 53)
- `regression_cleaned.csv` (50,473 x 25)

`Regression_M2.py` verifies zero duplicate rows within each split and zero overlap across train/validation/test. Only `src/data/regression_data/Milestone 2/` is active; the superseded Version 2 and Version 3 folders were removed from the repository and archived locally for reference.

## 7. Milestone 2 Model Results

### Linear Regression Baseline

| Evaluation stage | MAE ($) | MSE | RMSE ($) | R² |
|-|:-:|:-:|:-:|:-:|
| 5-fold CV (train) | 18.9085 ± 0.2294 | 630.2059 ± 26.0333 | 25.0987 ± 0.5113 | 0.5963 ± 0.0100 |
| Validation | 18.6155 | 616.0955 | 24.8213 | 0.6025 |
| Final Locked Test (`n=7,571`, no cap) | 18.8313 | 613.1626 | 24.7621 | 0.6063 |

### PCA (Linear Regression, Validation)

Historical results below are from the previous split and must be rerun on the regenerated data.

| Representation | Components | Val MAE ($) | Val RMSE ($) | Val R² |
|-|:-:|:-:|:-:|:-:|
| Full original features | 51 | 18.9400 | 25.2644 | 0.6075 |
| PCA 99% variance | 44 | 18.9425 | 25.3137 | 0.6060 |
| PCA 95% variance | 39 | 20.2272 | 26.8272 | 0.5574 |
| PCA 90% variance | 35 | 21.1526 | 27.7589 | 0.5262 |
| PCA 85% variance | 32 | 21.4919 | 28.0952 | 0.5146 |
| PCA 80% variance | 29 | 21.8570 | 28.6069 | 0.4968 |
| PCA 3 components | 3 | 28.3001 | 37.2407 | 0.1472 |
| PCA 2 components | 2 | 28.4763 | 37.7235 | 0.1249 |

### Random Forest & XGBoost Ensembles

Historical results below are from the previous split and must be rerun on the regenerated data.

| Model | Stage | MAE ($) | RMSE ($) | R² |
|-|-|:-:|:-:|:-:|
| Untuned Random Forest | 5-fold CV (train) | 10.7620 | 17.3675 | 0.8060 |
| Untuned Random Forest | Validation | 10.4321 | 16.8952 | 0.8245 |
| Tuned Random Forest | 5-fold CV (train) | 10.6536 | 16.9417 | 0.8154 |
| Tuned Random Forest | Validation | 10.3282 | 16.6034 | 0.8305 |
| Untuned XGBoost | 5-fold CV (train) | 11.5887 | 17.3863 | 0.8055 |
| Untuned XGBoost | Validation | 11.3287 | 16.7286 | 0.8279 |
| **Optuna-Tuned XGBoost (Selected)** | **5-fold CV (train)** | **10.6671** | **16.4272** | **0.8264** |
| **Optuna-Tuned XGBoost (Selected)** | **Validation** | **10.4546** | **16.0348** | **0.8419** |
| **Optuna-Tuned XGBoost (Selected)** | **Final Locked Test (`n=7,585`)** | **10.6177** | **17.4620** | **0.8128** |

Tuned Random Forest parameters (`RandomizedSearchCV`): `n_estimators=157`, `max_depth=37`, `max_features=0.5`, `min_samples_leaf=2`, `min_samples_split=2`.  
Tuned XGBoost parameters (`Optuna TPESampler`, 25 trials): `n_estimators=343`, `max_depth=10`, `learning_rate=0.0748`, `subsample=0.6080`, `colsample_bytree=0.6641`, `min_child_weight=4`, `reg_lambda=6.7406`.

## 8. How to Reproduce

```bash
python src/Preprocessing/Regression/Regression_M2.py
python main.py baseline --task regression --model linear_regression
python main.py evaluate --task regression --model linear_regression
python main.py tune --task regression --model all
python main.py pca --task regression
python main.py pca --task regression --model random_forest
python main.py compare --task regression
python main.py predict --task regression
python -m pytest -q --ignore=tests/test_clustering.py
```

Results are written to `outputs/regression/Milestone 2/` (including `comparison/`) and `outputs/regression/pca/`.
