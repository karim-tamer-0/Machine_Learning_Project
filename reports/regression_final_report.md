# Final Consolidated Report — Task A: Hotel ADR Regression

**Course:** CSE 382 — Introduction to Machine Learning  
**Team:** Team 28 (Subteam 1 / Task A)  
**Target Variable:** Average Daily Rate (`ADR`, in USD)  
**Dataset:** City Hotel (`H2.csv` — 79,330 raw records; `All_models_data.csv` — 78,092 shared base records; `50,473` cleaned records)  
**Prediction Point:** Booking creation time in the hotel Property Management System (PMS)  
**Active Feature Matrix:** Milestone 2 `B+D` schema (`57` predictors: `22` standardized numeric/binary/calendar features + `35` one-hot encoded dummies)  
**Selected Deployed Model:** Optuna-Tuned `XGBRegressor` (`Test RMSE = $15.51`, `Test MAE = $10.04`, `Test R² = 0.8456` on `n = 7,571` locked test bookings)

---

## Table of Contents

1. [Executive Summary & Companion Reports Map](#1-executive-summary--companion-reports-map)
2. [Problem Formulation, Prediction Point & Leakage Governance](#2-problem-formulation-prediction-point--leakage-governance)
3. [Data Cleaning, Pipeline Consolidation & Split Architecture](#3-data-cleaning-pipeline-consolidation--split-architecture)
4. [Target Outlier Diagnostics & High-ADR Cap Experiments](#4-target-outlier-diagnostics--high-adr-cap-experiments)
5. [Additive Row-Wise Feature Engineering (Groups A–D → B+D)](#5-additive-row-wise-feature-engineering-groups-ad--bd)
6. [Dimensionality Reduction (PCA) Experiments](#6-dimensionality-reduction-pca-experiments)
7. [Model Families, Baselines & Hyperparameter Tuning](#7-model-families-baselines--hyperparameter-tuning)
8. [Unified Model Comparison, 1-SD Selection & Final Test Evaluation](#8-unified-model-comparison-1-sd-selection--final-test-evaluation)
9. [Feature Importance, Interpretability & Test Error Analysis](#9-feature-importance-interpretability--test-error-analysis)
10. [Saved-Artifact Inference, Streamlit Frontend & Test Suite](#10-saved-artifact-inference-streamlit-frontend--test-suite)
11. [Complete Asset Inventory & Reproduction Guide](#11-complete-asset-inventory--reproduction-guide)

---

## 1. Executive Summary & Companion Reports Map

### 1.1 Executive Summary

This report consolidates and documents the complete engineering, statistical methodology, modeling experiments, evaluation results, and deployment architecture for **Task A (Average Daily Rate Regression)** on the City Hotel (`H2`) booking dataset. The operational goal is to predict a reservation's Average Daily Rate (`ADR`) **strictly at booking creation time**, using only attributes known when the reservation enters the hotel Property Management System (PMS).

Across Milestone 1 and Milestone 2, the regression workflow progressed through six disciplined stages:

1. **Preprocessing Consolidation & Leakage Elimination (`Regression_M2.py`):** Replaced ad-hoc Milestone 1 post-processing scripts with a single, leak-free pipeline. Stripping padded whitespace recovered real predictive variance in `HasAgent` and `HasCompany` and eliminated padded dummy headers, while moving top-10 country grouping and exact deduplication *prior* to splitting eliminated cross-partition duplicate leakage (`50,473` final cleaned bookings split 70% / 15% / 15% into `35,329` train / `7,573` validation / `7,571` locked test rows).
2. **Principled Target Outlier & Capping Audit:** Removed the single corrupted `ADR = $5,400` record, non-commercial `ADR <= 0` rows, and `90` implausible near-zero label errors (`ADR < $11.25` IQR lower fence), while retaining genuine luxury/peak rates (`ADR > $209.25`). Controlled train-only cap experiments (`$350` and `$300`) proved that capping high-ADR training rows yields zero validation gain beyond fold noise, confirming the **no-cap** policy.
3. **Cross-Model Feature Engineering (`features_M2.py`):** Evaluated four stateless row-wise calendar and stay feature groups (`A`, `B`, `C`, `D`) via two-stage 5-fold and `5 × 3` repeated-CV confirmation across both Random Forest and XGBoost without touching the test set. Selected **Groups `B+D`** (`arrival_dow`, `arrival_dayofyear`, `arrival_is_weekend`, `booking_month`, `booking_dow`), expanding the base `52` predictors to **`57` active predictors**.
4. **Dimensionality Reduction Checks (`pca_regression.py`, `random_forest_pca.py`):** Tested fold-isolated Principal Component Analysis across 80%–99% cumulative variance targets (and 2D/3D projections) on both Linear Regression and Random Forest. Retaining 95% variance (`23` components on pre-scaled inputs) degraded Linear Regression validation RMSE from `$24.38` to `$29.78` (`R²`: `0.6164 → 0.4279`), and degraded tuned Random Forest validation RMSE from `$16.23` to `$20.49` (`R²`: `0.8300 → 0.7291`). Consequently, the full 57-feature representation was retained.
5. **Multi-Family Modeling & Hyperparameter Tuning:** Benchmarked **8 configurations across 3 distinct model paradigms** under identical 5-fold training CV (`KFold(n_splits=5, shuffle=True, random_state=42)`):
   - *Linear family:* OLS baseline plus `GridSearchCV`-tuned Ridge (`L2`), Lasso (`L1`), and ElasticNet (`L1+L2`), plateauing at `Val RMSE = $24.38` (`Val R² = 0.6164`) due to strong non-linear calendar × room-tier interactions.
   - *Bagging tree ensemble:* Untuned and `RandomizedSearchCV`-tuned Random Forest, reaching `CV RMSE = $16.54 ± $0.77` and `Val RMSE = $16.23` (`Val R² = 0.8300`).
   - *Gradient-boosted trees:* Untuned and 60-trial `Optuna TPESampler`-tuned XGBoost, reaching `CV RMSE = $15.84 ± $0.68` and `Val RMSE = $15.51` (`Val R² = 0.8447`).
6. **1-SD Model Selection, Locked Test Evaluation & Production Delivery:** Under the pre-declared **1-Standard-Deviation CV rule**, Optuna-tuned XGBoost (`$15.8439 + $0.6824 = $16.5263` tie threshold) defeated second-place tuned Random Forest (`$16.5378`) outright. Unlocked **once** after freezing selection, the 7,571-row test set yielded **`Test MAE = $10.04` (`$10.0391`), `Test RMSE = $15.51` (`$15.5063`), and `Test R² = 0.8456`**, closely matching validation (`RMSE = $15.5143`, `R² = 0.8447`) with virtually zero global bias (`-$0.09`). The pipeline ships with zero-retraining CLI inference (`src/inference/regression_inference.py`), a 6-tab interactive Streamlit application (`app/regression.py`), and 12 automated `pytest` test modules.

### 1.2 Guide to Existing Specialist Sub-Reports

Several focused technical reports in `reports/` document individual chronological milestones during Milestone 2 development. Because earlier files were written before the low-ADR filter or the final 57-feature `B+D` selection, **this document serves as the single authoritative reference for final Milestone 2 schemas and metrics**, while the specialist files preserve full intermediate experimental audit trails:

| Report File | Primary Focus | Schema Stage | Status Relative to Final Report |
|---|---|---|---|
| `reports/preprocessing_cleanup_and_baseline_fix_for_milestone_2.md` | Whitespace repair (`HasAgent`/`HasCompany`), pre-split country grouping, removal of legacy V2/V3 scripts | 51 features (`50,563` rows, pre-low-ADR filter) | Historical preprocessing audit; superseded in row/feature counts by `B+D` |
| `reports/regression_data_preparation_report.md` | Leakage audit, zero-inflation analysis, cleaning workflow, split verification | 52 features (with notes pointing to 57-feature `B+D`) | Authoritative on domain/zero-inflation rationale; model tables superseded |
| `reports/ADR_outlier_handling_M2.md` | IQR diagnostics, `ADR < 11.25` removal (`90` rows), train-only `$350`/`$300` cap experiments | 52 features (plus updated OLS `B+D` comparison) | Authoritative on outlier/capping experiments |
| `reports/ADR_feature_engineering_M2.md` | Groups A–D definitions, 7-variant 5-fold ablation, `5 × 3` repeated-CV confirmation of `B+D` | **57 features (`B+D`, active)** | Authoritative on feature engineering & selection |
| `reports/regression_pca.md` | Linear Regression PCA variance curve, PC1–PC3 loadings, CV/validation degradation | **57 features (`B+D`, active)** | Authoritative on Linear Regression PCA |
| `reports/regression_baselines_B+D_M2.md` | Baselines, tuning, RF-PCA, XGBoost importances, and unified model selection | **57 features (`B+D`, active)** | Consolidated here with refreshed `final_test_metrics.csv` & residual analysis |

---

## 2. Problem Formulation, Prediction Point & Leakage Governance

### 2.1 Operational Prediction Point & Evaluation Metrics

- **Target:** `ADR` (Average Daily Rate in USD), defined in the PMS as total lodging revenue divided by total staying nights (`StaysInWeekendNights + StaysInWeekNights`).
- **Prediction Point:** Initial booking creation. Every feature fed to the model must be deterministically known at the moment a reservation request is submitted—before room assignment at check-in, post-booking modifications, waiting-list clearance, stay completion, or cancellation.
- **Primary Optimization Metric — RMSE (`$`):** Root Mean Squared Error is expressed directly in dollar units and penalizes large pricing misses quadratically, aligning with the squared-error objective optimized by OLS, Ridge/Lasso/ElasticNet, CART regression trees (Random Forest), and `reg:squarederror` gradient boosting (XGBoost).
- **Secondary Metrics — MAE (`$`), MSE (`$²`), and $R^2$:** Mean Absolute Error measures typical booking-level dollar deviation without outlier amplification; $R^2$ measures the proportion of `ADR` variance explained out-of-sample.

### 2.2 Excluded Post-Booking Leakage & Raw Identifier Columns

Eight columns present in `All_models_data.csv` are systematically dropped prior to modeling and during raw booking inference:

| Dropped Column | Category | Operational & Statistical Justification |
|---|---|---|
| `IsCanceled` | Post-booking outcome | Target variable for Task B; final cancellation status is unknown at reservation entry. |
| `ReservationStatus` | Post-booking outcome | Terminal stay state (`Check-Out`, `Canceled`, `No-Show`) recorded only after stay or cancellation. |
| `ReservationStatusDate` | Post-booking timestamp | Timestamp of final status change; leaks post-creation lifecycle timing. |
| `AssignedRoomType` | Check-in operational | Room physically assigned at check-in (may reflect complimentary operational upgrades when overbooked); `ReservedRoomType` is kept instead. |
| `BookingChanges` | Post-booking mutation | Cumulative count of amendments made *after* initial reservation entry. |
| `DaysInWaitingList` | Post-booking queue | Duration spent waiting before confirmation; not known upon initial submission (`95.61%` zeros). |
| `Agent` | High-cardinality ID | Arbitrary travel-agency ID codes (`200+` levels with whitespace-padded `"NULL"`). Dropped in raw form and distilled into binary `HasAgent` (`0`/`1`). |
| `Company` | High-cardinality ID | Arbitrary corporate account IDs (`>94%` missing/`"NULL"`). Dropped in raw form and distilled into binary `HasCompany` (`0`/`1`). |

### 2.3 End-to-End Leakage Controls & Documented Limitations

| Control Point | Implementation in Codebase | Leakage Risk Prevented |
|---|---|---|
| Pre-split deduplication (twice) | `drop_duplicates()` run after `ADR` filtering *and* re-run immediately after grouping rare countries into `"Other"` (`Regression_M2.py`) | Prevents identical booking profiles (or rows differing only by rare country codes) from straddling Train and Validation/Test. |
| Split-first transformation | `train_test_split` executed *before* fitting `OneHotEncoder` and `StandardScaler` (`Regression_M2.py`) | Validation and test distributions never influence feature means, standard deviations, or learned encoder categories. |
| Stateless feature engineering | `add_engineered_features()` (`features_M2.py`) uses pure row-wise calendar arithmetic (`arrival_date - LeadTime`) | Zero cross-row or population statistics enter engineered features prior to train-only scaling. |
| Fold-isolated CV pipelines | `VarianceThreshold`, regularized linear estimators, and `PCA` wrapped inside scikit-learn `Pipeline` objects | Each CV fold refits variance filtering and PCA strictly on its own `4/5` training fold before scoring the `1/5` held-out fold. |
| Train-only high-ADR caps | `$350` and `$300` caps drop rows from `X_train` only; `X_val` remains unmodified (`baseline_M2.py`) | Ensures cap variants are compared fairly on identical real-world validation targets rather than artificially shrunk target ranges. |
| Locked test partition | `load_regression_splits()` loads only `train` and `val`; `test_regression.csv` is loaded exclusively in `comparison.py` after `select_model()` freezes the winner | Zero test-set feedback into feature selection, outlier rules, PCA choices, or hyperparameter tuning. |

> **Documented Minor Methodological Limitation:** Both the `MIN_VALID_ADR = 11.25` label-cleaning lower fence (`Q1 - 1.5 × IQR`) and the top-10 country frequency ranking (`PRT`, `FRA`, `GBR`, `DEU`, `ESP`, `ITA`, `BEL`, `BRA`, `NLD`, `USA`) were determined on the cleaned pre-split table (`50,563` rows) so that one uniform cleaning contract applies across splits. Neither rule depends on validation/test model performance, and the top-10 country set is invariant between the full table and the 70% training split.

---

## 3. Data Cleaning, Pipeline Consolidation & Split Architecture

### 3.1 Milestone 2 Preprocessing Repairs (`Regression_M2.py`)

During Milestone 1, two subtle formatting defects in raw `H2.csv` required temporary workaround scripts (`Regression2.py`, `Regression3.py`), which were retired and consolidated into `src/Preprocessing/Regression/Regression_M2.py` in Milestone 2:

1. **Whitespace Stripping & Recovery of `HasAgent` / `HasCompany`:** Raw cells in `H2.csv` contained leading/trailing spaces (e.g., `"       NULL"`, `"BB       "`). Without stripping first, `"       NULL"` failed to match `"NULL"`, causing `HasAgent` and `HasCompany` to evaluate to `1` for every row (zero variance) and producing padded dummy names (`"Meal_FB       "`). Calling `.str.strip()` across all headers and string columns before `"NULL"` parsing restored informative booking-channel flags (`HasAgent`: `45,748` ones / `4,725` zeros; `HasCompany`: `2,309` ones / `48,164` zeros in the final `50,473`-row cleaned dataset) and clean one-hot column names.
2. **Elimination of Post-Split Country Regrouping:** An earlier post-split country-regrouping block could recreate duplicate rows across splits and inconsistently restore `Country_USA`. Grouping countries outside the top 10 into `"Other"` *once* before final deduplication and splitting guaranteed zero within-split duplicates and zero cross-split overlap.

### 3.2 Row-Level Cleaning Waterfall

| Pipeline Stage | Rule / Operation Applied | Rows Removed | Rows Remaining | Columns |
|---|---|---:|---:|---:|
| 0. Raw City Hotel dataset | Original `data/H2.csv` | — | `79,330` | `31` |
| 1. Shared upstream table | Common base filter (`src/data/All_models_data.csv`, drops `ADR <= 0` & invalid guests) | `1,238` | `78,092` | `31` |
| 2. Leakage/ID drop, extreme outlier & dedup | Build `HasAgent`/`HasCompany`, drop 8 leakage/ID cols, remove corrupted `ADR = $5,400` (`ADR > 1000`), drop exact duplicates (`25,771` in upstream table + post-projection duplicates) | `27,293` | `50,799` | `25` |
| 3. Rare-country grouping & 2nd dedup | Map `~150+` countries outside top 10 to `"Other"`, then drop newly identical rows | `236` | `50,563` | `25` |
| 4. Low-ADR label error filter | Drop `ADR < $11.25` (IQR lower fence; `max = $10.00`, `mean = $5.32`, guarded by `assert len == 90`) | `90` | **`50,473`** | `25` |
| 5. Additive `B+D` feature engineering | Compute 5 row-wise arrival & booking calendar features (`regression_cleaned.csv`) | `0` | **`50,473`** | **`30`** |

### 3.3 Preservation of Zero-Inflated Behavioral Features

Exploratory inspection of raw `H2.csv` showed heavy zero-inflation across several guest-demographics and history counts (`Babies`: `99.55%` zeros; `PreviousBookingsNotCanceled`: `98.25%`; `RequiredCarParkingSpaces`: `97.60%`; `Children`: `93.53%`, missing imputed as `0`; `PreviousCancellations`: `93.21%`; `IsRepeatedGuest`: `79.91%`; `TotalOfSpecialRequests`: `60.51%`). Rather than applying an arbitrary sparsity cutoff, all booking-creation-time sparse counts were retained because non-zero occurrences represent high-signal pricing regimes (e.g., extra child occupancy charges, corporate repeat-guest discounts, and upsell engagement). Indeed, `Children` subsequently ranked **6th in XGBoost Gain Importance** (`6.33%`) and **8th in Validation Permutation Importance** (`+$2.35` RMSE when permuted).

### 3.4 Train / Validation / Test Partition & Target Distribution

`regression_cleaned.csv` (`50,473 × 30`) is partitioned via a two-stage `train_test_split` (`random_state=42`): first holding out `15%` (`7,571` rows) as the locked test set, then splitting `17.65%` of the remaining `85%` (`7,573` rows, `15.0%` overall) as validation, leaving `70.0%` (`35,329` rows) for training. Zero missing cells exist across all splits, and `ADR` distributions match closely across partitions:

| Partition | Share | Rows | Columns (`X` + `ADR`) | Mean ADR | Std ADR | Min | Q1 (25%) | Median | Q3 (75%) | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Training (`train_regression.csv`)** | 70.0% | `35,329` | `57 + 1 = 58` | `$114.00` | `$39.51` | `$12.00` | `$85.50` | `$107.10` | `$135.13` | `$510.00` |
| **Validation (`val_regression.csv`)** | 15.0% | `7,573` | `57 + 1 = 58` | `$113.58` | `$39.37` | `$12.00` | `$85.50` | `$106.20` | `$135.15` | `$451.50` |
| **Locked Test (`test_regression.csv`)** | 15.0% | `7,571` | `57 + 1 = 58` | `$114.01` | `$39.47` | `$12.00` | `$86.40` | `$107.00` | `$135.00` | `$372.33` |

### 3.5 Final 57-Predictor Schema (`X`)

Both `StandardScaler` and `OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")` are fitted **exclusively on `X_train`**, producing one unified 57-column design matrix shared across Linear models, PCA, Random Forest, and XGBoost (tree splits are invariant to monotonic standardization):

- **17 Base Numerical & Binary Predictors (standardized):** `LeadTime`, `ArrivalDateYear`, `ArrivalDateMonth` (`1`–`12`), `ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`, `Children`, `Babies`, `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled`, `RequiredCarParkingSpaces`, `TotalOfSpecialRequests`, `HasAgent`, `HasCompany`.
- **5 Engineered `B+D` Calendar Predictors (standardized):** `arrival_dow`, `arrival_dayofyear`, `arrival_is_weekend`, `booking_month`, `booking_dow`.
- **35 One-Hot Encoded Categorical Dummies (`drop="first"` across 7 nominal columns):**
  - `Meal` (3 dummies, ref `BB`): `Meal_FB`, `Meal_HB`, `Meal_SC`
  - `Country` (10 dummies, ref `BEL`): `Country_BRA`, `Country_DEU`, `Country_ESP`, `Country_FRA`, `Country_GBR`, `Country_ITA`, `Country_NLD`, `Country_Other`, `Country_PRT`, `Country_USA`
  - `MarketSegment` (7 dummies, ref `Aviation`): `MarketSegment_Complementary`, `MarketSegment_Corporate`, `MarketSegment_Direct`, `MarketSegment_Groups`, `MarketSegment_Offline TA/TO`, `MarketSegment_Online TA`, `MarketSegment_Undefined`
  - `DistributionChannel` (4 dummies, ref `Corporate`): `DistributionChannel_Direct`, `DistributionChannel_GDS`, `DistributionChannel_TA/TO`, `DistributionChannel_Undefined`
  - `ReservedRoomType` (6 dummies, ref `A`): `ReservedRoomType_B`, `ReservedRoomType_C`, `ReservedRoomType_D`, `ReservedRoomType_E`, `ReservedRoomType_F`, `ReservedRoomType_G`
  - `DepositType` (2 dummies, ref `No Deposit`): `DepositType_Non Refund`, `DepositType_Refundable`
  - `CustomerType` (3 dummies, ref `Contract`): `CustomerType_Group`, `CustomerType_Transient`, `CustomerType_Transient-Party`

---

## 4. Target Outlier Diagnostics & High-ADR Cap Experiments

Full details and historical 52-feature tables are recorded in `reports/ADR_outlier_handling_M2.md`.

### 4.1 IQR Target Diagnostics & Low-ADR Label Cleaning

On the `50,563`-row deduplicated dataset (after removing `ADR <= 0` and the single corrupted `ADR = $5,400` entry), target quartiles were `Q1 = $85.50`, `Median = $107.00`, `Q3 = $135.00`, and `IQR = $49.50`, yielding Tukey fences at **`$11.25` (lower)** and **`$209.25` (upper)**:

- **Low-ADR Label Errors (`ADR < $11.25`, `90` rows):** Exhibited `min = $0.50`, `mean = $5.32`, and `max = $10.00`—representing symbolic complimentary/staff adjustments or data-entry errors rather than commercial hotel rates. Dropping (not clipping) these `90` rows prior to splitting reduced untuned OLS validation RMSE on the 52-feature matrix by `-$0.4431` (`$25.2644 → $24.8213`) and validation MAE by `-$0.3245` (`$18.9400 → $18.6155`). *(Note: Validation $R^2$ shifted from `0.6075` to `0.6025` solely because removing extreme near-zero outliers reduced total target variance in the $R^2$ denominator.)*
- **High-ADR Tail (`ADR > $209.25`, `1,314` rows; `42` rows `> $300`; `6` rows `> $350`; `1` row `> $500`):** Represents genuine peak-season and premium family-suite pricing (`ReservedRoomType_F`/`G` in late summer). Removing these from validation or test would artificially truncate the operational target domain.

### 4.2 Controlled Train-Only High-ADR Cap Experiment

To test whether extreme high-ADR observations destabilize squared-error OLS estimation, three training-only cap variants were evaluated against the **exact same uncapped validation split** (`n = 7,573`, 52-feature baseline):

| Training Cap Variant | Train Rows Kept | Train Rows Dropped | 5-Fold CV RMSE ($) | 5-Fold CV $R^2$ | Uncapped Val MAE ($) | Uncapped Val RMSE ($) | Uncapped Val $R^2$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **No Cap (Selected)** | **`35,329`** | **`0`** | **`25.0987 ± 0.5113`** | **`0.5963 ± 0.0100`** | **`18.6155`** | **`24.8213`** | **`0.6025`** |
| Drop Train `ADR > $350` | `35,326` | `3` | `24.9696 ± 0.2162` | `0.5984 ± 0.0053` | `18.6130` | `24.8207` | `0.6025` |
| Drop Train `ADR > $300` | `35,300` | `29` | `24.8517 ± 0.1469` | `0.5943 ± 0.0100` | `18.6176` | `24.8259` | `0.6023` |

**Decision:** **`No Cap` selected.** Dropping `ADR > $350` changed validation RMSE by just `$0.0006` (orders of magnitude smaller than the `$0.51` CV fold standard deviation), while dropping `ADR > $300` slightly *degraded* both validation RMSE (`+$0.0046`) and CV $R^2$. Keeping all legitimate high-ADR rows preserves unbiased premium-room predictions for tree ensembles.

---

## 5. Additive Row-Wise Feature Engineering (Groups A–D → B+D)

Full experimental logs are documented in `reports/ADR_feature_engineering_M2.md` (`src/Preprocessing/Regression/features_M2.py`, `src/regression/xgboost_feature_ablation_M2.py`, `src/regression/feature_set_confirmation_M2.py`).

### 5.1 Candidate Feature Groups

Four domain-motivated, purely row-wise feature groups (`12` candidate columns total) were designed using only booking-creation-time fields:

| Group | Columns (`n`) | Mathematical / Calendar Definition | Selected in Final Schema? |
|:-:|---|---|:---:|
| **A** | `total_guests`, `total_nights`, `weekend_night_share`, `has_children` (`4`) | Party size sum (`Adults + Children + Babies`), stay length sum, weekend ratio (`0` if `0` nights), and binary child/baby indicator | No (available via `M2_FEATURE_GROUPS`) |
| **B** | `arrival_dow`, `arrival_dayofyear`, `arrival_is_weekend` (`3`) | Day-of-week (`0=Mon..6=Sun`), ordinal day-of-year (`1..366`), and Sat/Sun indicator derived from `(ArrivalDateYear, ArrivalDateMonth, ArrivalDateDayOfMonth)` | **Yes** |
| **C** | `departure_dow`, `departure_dayofyear`, `stay_spans_weekend` (`3`) | Checkout day-of-week/day-of-year (`arrival_date + total_nights`) and whether any stay night falls on Sat/Sun | No (available via `M2_FEATURE_GROUPS`) |
| **D** | `booking_month`, `booking_dow` (`2`) | Reservation creation month (`1..12`) and day-of-week (`0..6`) reconstructed from `arrival_date - timedelta(days=LeadTime)` | **Yes** |

### 5.2 Two-Stage Cross-Model Selection Results (Train CV & Validation Only)

**Stage 1 (Single 5-Fold Ablation across 7 combinations):** Evaluated default untuned XGBoost and Random Forest on `Baseline (52)`, `A (56)`, `A+B (59)`, `A+B+C (62)`, `A+B+C+D (64)`, `A+B+D (61)`, and `B+D (57)`:
- Adding Group `A` alone hurt Random Forest (`CV RMSE`: `17.0621 → 17.2846`; `Val RMSE`: `16.7721 → 16.9281`) and hurt XGBoost validation (`16.3663 → 16.5080`) because tree ensembles already isolate `Adults`, `Children`, and night counts, while linear combinations diluted random feature subsampling in Random Forest.
- While `A+B+D` achieved the lowest single-split XGBoost validation RMSE (`16.1882`), Random Forest rejected `A+B+D` (`CV RMSE 17.1493` vs `17.0621` baseline, winning only `1/5` folds) and rejected `A+B` (worse in `4/5` folds). By contrast, **`B+D` (`57` features) improved 5-fold CV RMSE on *both* models simultaneously** (`5/5` folds on Random Forest).

**Stage 2 (`5-Fold × 3-Repeat` Paired Confirmation — 15 Identical Fold Assignments, Seeds 42/43/44):**

| Model (Untuned) | Feature Set | Features | 15-Fold Repeated CV RMSE ($) | Paired `B+D` CV Gain ($\Delta$ RMSE ± SE) | Folds Won by `B+D` | Validation MAE ($) | Validation RMSE ($) | Validation $R^2$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | Baseline | `52` | `17.0794 ± 0.5168` | `+0.1359 ± 0.0239` (vs Base) | **`15 / 15`** | `10.1971` | `16.7721` | `0.8185` |
| **Random Forest** | **`B+D` (Selected)** | **`57`** | **`16.9435 ± 0.5386`** | — | — | **`10.0838`** | **`16.5982`** | **`0.8222`** |
| Random Forest | `A+B+D` | `61` | `17.1332 ± 0.4992` | `+0.1897 ± 0.0374` (vs `A+B+D`) | **`14 / 15`** | `10.0923` | `16.8208` | `0.8174` |
| XGBoost | Baseline | `52` | `17.1664 ± 0.4994` | `+0.2209 ± 0.0248` (vs Base) | **`14 / 15`** | `10.8685` | `16.3663` | `0.8272` |
| **XGBoost** | **`B+D` (Selected)** | **`57`** | **`16.9455 ± 0.4935`** | — | — | **`10.7507`** | **`16.3886`** | **`0.8267`** |
| XGBoost | `A+B+D` | `61` | `16.9776 ± 0.4683` | `+0.0321 ± 0.0330` (vs `A+B+D`) | **`9 / 15`** | `10.7209` | `16.1882` | `0.8309` |

`B+D` also improved the untuned **Linear Regression** baseline substantially over the 52-feature matrix (`5-fold CV RMSE`: `$25.0987 → $24.7131`; `Val RMSE`: `$24.8213 → $24.3839`; `Val MAE`: `$18.6155 → $18.1256`; `Val R²`: `0.6025 → 0.6164`). Passing all three confirmation gates across every model family, **`B+D` (`57` predictors)** was locked as the final Milestone 2 representation. *(Methodological transparency note: `A+B` had originally been pre-declared as fallback before seeing Random Forest's `4/5`-fold rejection of Group `A`; adopting `B+D` was explicitly documented as an evidence-driven cross-model decision before any test evaluation.)*

---

## 6. Dimensionality Reduction (PCA) Experiments

Two complementary leak-free PCA experiments were conducted on the 57-feature `B+D` training and validation splits (`reports/regression_pca.md`, `src/regression/pca_regression.py`, `src/regression/random_forest_pca.py`).

### 6.1 Linear Regression PCA & Structural Loading Interpretation

Because `train_regression.csv` already has standardized continuous/binary columns and `0/1` dummy indicators, `pca_regression.py` fits `Pipeline([("pca", PCA(...)), ("model", LinearRegression())])` directly inside each CV fold without double-scaling:

- **Dominant Latent Axes (Training Loadings):**
  - **`PC1` (`14.69%` variance) — Seasonality & Calendar Axis:** Loaded on `ArrivalDateWeekNumber` (`+0.515`), `arrival_dayofyear` (`+0.514`), `ArrivalDateMonth` (`+0.512`), `ArrivalDateYear` (`-0.332`), and `booking_month` (`+0.285`). Captures the mid-year summer tariff cycle.
  - **`PC2` (`12.27%` variance) — Corporate/Agency Channel & Guest Loyalty Axis:** Loaded on `HasCompany` (`+0.447`), `HasAgent` (`-0.416`), `IsRepeatedGuest` (`+0.413`), and `PreviousBookingsNotCanceled` (`+0.341`). Contrasts corporate repeat accounts against third-party travel-agency bookings.
  - **`PC3` (`8.66%` variance) — Weekend Arrival & Stay Axis:** Loaded on `arrival_is_weekend` (`+0.615`), `arrival_dow` (`+0.578`), and `StaysInWeekendNights` (`+0.398`).

| Representation (`LinearRegression`) | Components | Cumulative Variance | 5-Fold CV RMSE ($) | 5-Fold CV $R^2$ | Val MAE ($) | Val RMSE ($) | Val $R^2$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **No PCA (Full `B+D` Matrix)** | **`57`** | **`100.00%`** | **`24.7131 ± 0.5335`** | **`0.6086`** | **`18.1256`** | **`24.3839`** | **`0.6164`** |
| PCA 99% variance target | `33` | `99.09%` | `27.7165 ± 0.5303` | `0.5077` | `20.3956` | `27.5892` | `0.5089` |
| **PCA 95% reference target** | **`23`** | **`95.12%`** | **`30.1278 ± 0.4021`** | **`0.4183`** | **`22.6362`** | **`29.7762`** | **`0.4279`** |
| PCA 90% variance target | `18` | `90.13%` | `30.5927 ± 0.4158` | `0.4002` | `23.1020` | `30.2323` | `0.4103` |
| PCA 85% variance target | `16` | `86.66%` | `30.6761 ± 0.4193` | `0.3969` | `23.2196` | `30.3339` | `0.4063` |
| PCA 80% variance target | `14` | `81.92%` | `32.3616 ± 0.3833` | `0.3289` | `24.5314` | `31.7403` | `0.3500` |
| PCA 3 components (3D check) | `3` | `35.62%` | `38.5909 ± 0.5266` | `0.0457` | `29.4674` | `38.3696` | `0.0501` |
| PCA 2 components (2D plot) | `2` | `26.96%` | `38.6431 ± 0.5263` | `0.0431` | `29.5202` | `38.4278` | `0.0472` |

### 6.2 Random Forest PCA Comparison

`random_forest_pca.py` evaluated a train-fitted `VarianceThreshold → StandardScaler → PCA → RandomForestRegressor` pipeline (re-standardizing binary one-hot indicators alongside numeric columns to equal variance before PCA rotation) for both untuned and tuned Random Forests:

| Representation (`RandomForestRegressor`) | Components | Retained Variance | Untuned Val RMSE ($) | Untuned Val $R^2$ | Tuned Val RMSE ($) | Tuned Val $R^2$ |
|---|---:|---:|---:|---:|---:|---:|
| **Original `B+D` Features** | **`57`** | **`100.00%`** | **`16.5982`** | **`0.8222`** | **`16.2336`** | **`0.8300`** |
| PCA 99% variance | `47` | `99.04%` | `20.2758` | `0.7347` | `20.0431` | `0.7408` |
| PCA 95% variance | `42` | `95.81%` | `20.7533` | `0.7221` | `20.4900` | `0.7291` |
| PCA 90% variance | `37` | `90.76%` | `21.8637` | `0.6916` | `21.7024` | `0.6961` |
| PCA 80% variance | `31` | `81.57%` | `22.2948` | `0.6793` | `22.0010` | `0.6877` |

### 6.3 Why PCA Hurts ADR Prediction

1. **Unsupervised Variance $\neq$ Supervised Pricing Signal:** PCA orders axes strictly by input feature variance. Low-frequency binary indicators (such as premium suite types `ReservedRoomType_F` and `ReservedRoomType_G`, or `Meal_HB`) contribute little total input variance and get truncated in the trailing 1%–5% tail, yet carry huge `+$40` to `+$93` ADR rate shifts! That explains why dropping even the last `0.91%` of variance in Linear Regression costs `+$3.21` RMSE (`$24.38 → $27.59`).
2. **Axis-Aligned Tree Degradation:** Decision trees partition space with axis-aligned thresholds (e.g., `ReservedRoomType_F == 1` and `arrival_dayofyear > 190`). Orthogonal PCA rotations smear discrete room-tier flags and calendar boundaries across dozens of dense linear combinations, forcing trees into deep staircase approximations (`+$3.81` RMSE penalty even at 99% retained variance).
3. **Decision:** Reject PCA for predictive modeling; retain all **57 interpretable `B+D` features**.

---

## 7. Model Families, Baselines & Hyperparameter Tuning

All baseline and tuning experiments use the exact same 5-fold cross-validation splitter (`KFold(n_splits=5, shuffle=True, random_state=42)`) on `train_regression.csv` (`35,329 × 57`), minimizing **mean CV RMSE**. Validation (`7,573` rows) is scored once per finalized model; the test set (`7,571` rows) is never loaded.

### 7.1 Linear Regression Family (`OLS`, `Ridge`, `Lasso`, `ElasticNet`)

Implemented in `src/regression/baseline_M2.py` and `src/regression/linear_tuning.py` (`Pipeline([("variance", VarianceThreshold(0.0)), ("model", ...)])`):

- **Search Spaces (`GridSearchCV`, 5-fold CV):**
  - `Ridge` (`L2`): `13` log-spaced `alpha` values in $[10^{-3}, 10^{3}]$. Best: `alpha = 0.001` (lower grid boundary).
  - `Lasso` (`L1`, `max_iter=5000`): `9` log-spaced `alpha` values in $[10^{-2}, 10^{0}]$ (below `0.01`, coordinate descent faces non-convergence from the `0.995` collinearity between `arrival_dayofyear`, `ArrivalDateMonth`, and `ArrivalDateWeekNumber`). Best: `alpha = 0.01`.
  - `ElasticNet` (`L1 + L2`, `max_iter=5000`): `5` log-spaced `alpha` values in $[10^{-2}, 10^{0}] \times l_1\text{-ratio} \in \{0.1, 0.5, 0.9\}$ (`15` candidates). Best: `alpha = 0.01, l1_ratio = 0.9`.

| Linear Model | Tuning / Config | CV MAE ($) | CV RMSE ($) | CV $R^2$ | Train $R^2$ | Val MAE ($) | Val RMSE ($) | Val $R^2$ | Zeroed Coeffs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **OLS Baseline** | Untuned | **`18.4623 ± 0.2055`** | **`24.7131 ± 0.5335`** | **`0.6086 ± 0.0103`** | `0.6108` | **`18.1256`** | **`24.3839`** | **`0.6164`** | `0 / 57` |
| **Ridge (`L2`)** | `alpha=0.001` | `18.4625 ± 0.2055` | `24.7131 ± 0.5334` | `0.6086 ± 0.0103` | `0.6108` | `18.1257` | `24.3839` | `0.6164` | `0 / 57` |
| **Lasso (`L1`)** | `alpha=0.01` | `18.8369 ± 0.2279` | `25.0289 ± 0.5164` | `0.5985 ± 0.0102` | `0.6003` | `18.5209` | `24.7164` | `0.6058` | `6 / 57` |
| **ElasticNet** | `alpha=0.01, l1=0.9` | `18.8887 ± 0.2262` | `25.0993 ± 0.5159` | `0.5963 ± 0.0098` | `0.5978` | `18.5859` | `24.8099` | `0.6029` | `7 / 57` |

**Diagnostic Interpretation:** With `35,329` training rows and only `57` predictors ($\approx 620$ observations per parameter), OLS exhibits virtually zero overfitting (`Train R² = 0.6108` vs `CV R² = 0.6086` and `Val R² = 0.6164`). Consequently, shrinkage (`L1`/`L2`) has no variance error to remove and only introduces bias: Ridge selects its smallest possible penalty (`0.001`), while Lasso zeros 6 ultra-rare dummies (`Meal_FB`, `MarketSegment_Undefined`, `ReservedRoomType_C`, `DistributionChannel_Undefined`, `DepositType_Refundable`, `CustomerType_Transient-Party`) and ElasticNet additionally zeros collinear `arrival_dayofyear`, losing `$0.33–$0.43` validation RMSE. The linear family's ceiling (`R² ≈ 0.616`) is **underfitting (approximation bias)**—an additive hyperplane cannot capture multiplicative seasonal surges (e.g., an August weekend multiplier on a Type `G` suite vs a Type `A` room).

### 7.2 Bagging Tree Ensemble — Random Forest (`random_forest.py`, `random_forest_tuning.py`)

- **Untuned Baseline:** `RandomForestRegressor(n_estimators=100, random_state=42)` (unrestricted tree depth, `max_features=1.0`, `min_samples_leaf=1`). Immediately slashes validation RMSE by **`-$7.79`** compared to OLS (`$24.3839 → $16.5982`, `Val R²`: `0.6164 → 0.8222`), confirming strong non-linear feature interactions, though unpruned leaves memorize training noise (`Train R² = 0.9741` vs `CV R² = 0.8156`).
- **Tuning (`RandomizedSearchCV`, `n_iter=15` $\times$ `5` folds `= 75` fits, `seed=42`):**
  - Search distributions: `n_estimators` $\in [100, 300]$, `max_depth` $\in [8, 40]$, `min_samples_leaf` $\in [1, 10]$, `min_samples_split` $\in [2, 20]$, `max_features` $\in \{0.3, 0.5, 0.7, 1.0\}$.
  - **Best Configuration:** `n_estimators = 157`, `max_depth = 37`, `max_features = 0.5` (`~28` features considered per split), `min_samples_leaf = 2`, `min_samples_split = 2`.
  - **Impact:** Halving `max_features` (`1.0 → 0.5`) decorrelates individual trees so dominant predictors (`ReservedRoomType_F`, `arrival_dayofyear`) do not monopolize every root split, while `min_samples_leaf = 2` smooths single-booking leaf spikes. Overfitting drops (`Train R²`: `0.9741 → 0.9479`) while `CV RMSE` improves by **`-$0.4212`** (`$16.9590 → $16.5378`) and `Val RMSE` improves by **`-$0.3646`** (`$16.5982 → $16.2336`, `Val R² = 0.8300`).

### 7.3 Gradient-Boosted Trees — XGBoost (`xgboost_regressor.py`, `xgboost_tuning.py`)

- **Untuned Baseline:** `XGBRegressor(tree_method="hist", random_state=42)` (`n_estimators=100`, `max_depth=6`, `learning_rate=0.3`, `subsample=1.0`, `colsample_bytree=1.0`, `reg_lambda=1.0`). Achieves `CV RMSE = $16.9464 ± $0.7015` and `Val RMSE = $16.3886` (`Val R² = 0.8267`) in just `0.16s` per fit (`14×` faster than untuned Random Forest).
- **Bayesian Tuning (`Optuna TPESampler(seed=42)`, `60` trials $\times$ `5` folds `= 300` fits):**
  - Trial 0 explicitly enqueued the untuned library defaults (`CV RMSE = $16.9464`), which finished **54th out of 60 trials**, proving substantial headroom over default `learning_rate=0.3, max_depth=6`.

| XGBoost Hyperparameter | Optuna Search Range | Distribution | Untuned Default (Trial 0) | Best Optuna Value |
|---|---|---|---|---|
| `n_estimators` | `[100, 600]` | Uniform integer | `100` | **`474`** |
| `max_depth` | `[3, 10]` | Uniform integer | `6` | **`10`** |
| `learning_rate` | `[0.01, 0.30]` | Log-uniform float | `0.30` | **`0.06510`** |
| `subsample` | `[0.60, 1.00]` | Uniform float | `1.00` | **`0.77996`** |
| `colsample_bytree` | `[0.50, 1.00]` | Uniform float | `1.00` | **`0.53939`** |
| `min_child_weight` | `[1, 10]` | Uniform integer | `1` | **`8`** |
| `reg_alpha` (`L1`) | `[0.0, 10.0]` | Uniform float | `0.0` | **`0.92266`** |
| `reg_lambda` (`L2`) | `[0.001, 10.0]` | Log-uniform float | `1.0` | **`4.57737`** |
| `gamma` (min split loss) | `[0.0, 5.0]` | Uniform float | `0.0` | **`1.72637`** |

- **Why the Tuned Regime Excels:** Optuna paired deeper interaction trees (`max_depth = 10`, capturing multi-way `year × day-of-year × room-tier × channel × party-size` pricing rules) and `4.7×` more boosting stages (`474` trees) with a `4.6×` smaller learning rate (`0.0651`) and aggressive five-way regularization: row subsampling (`0.78`), feature subsampling (`0.54`), higher leaf Hessian weight (`min_child_weight = 8`), minimum split-gain pruning (`gamma = 1.73`), and `L1`/`L2` leaf-weight penalties (`reg_alpha = 0.92`, `reg_lambda = 4.58`). This reduced **5-fold CV RMSE by `-$1.1025`** (`$16.9464 → $15.8439`) and **Validation RMSE by `-$0.8743`** (`$16.3886 → $15.5143`, `Val MAE`: `$10.7507 → $9.7782`, `Val R²`: `0.8267 → 0.8447`).

---

## 8. Unified Model Comparison, 1-SD Selection & Final Test Evaluation

### 8.1 Master Comparison Table Across All 8 Configurations (`model_comparison.csv`)

Generated by `python main.py compare --task regression` (`src/regression/comparison.py`) on the identical 57-feature `B+D` splits (`35,329` train / `7,573` validation):

| CV Rank | Model | Family | Config | Tuning Method | 5-Fold CV MAE ($) | 5-Fold CV RMSE ($) | 5-Fold CV $R^2$ | Train $R^2$ | Val MAE ($) | Val RMSE ($) | Val $R^2$ | Fit Time (s) | Within 1-SD Tie? | Selected |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| **1** | **`xgboost`** | **Gradient Boosting** | **tuned** | **Optuna TPE (60 trials)** | **`10.2515 ± 0.1626`** | **`15.8439 ± 0.6824`** | **`0.8390 ± 0.0108`** | `0.9480` | **`9.7782`** | **`15.5143`** | **`0.8447`** | `1.39` | **Yes** | **Yes** |
| 2 | `random_forest` | Bagging Ensemble | tuned | RandomizedSearch (15 iter) | `10.4008 ± 0.2544` | `16.5378 ± 0.7700` | `0.8246 ± 0.0128` | `0.9479` | `9.9565` | `16.2336` | `0.8300` | `1.72` | No | No |
| 3 | `xgboost` | Gradient Boosting | baseline | None (defaults) | `11.2276 ± 0.1796` | `16.9464 ± 0.7015` | `0.8159 ± 0.0114` | `0.8859` | `10.7507` | `16.3886` | `0.8267` | `0.16` | No | No |
| 4 | `random_forest` | Bagging Ensemble | baseline | None (defaults) | `10.5428 ± 0.2539` | `16.9590 ± 0.7496` | `0.8156 ± 0.0123` | `0.9741` | `10.0838` | `16.5982` | `0.8222` | `2.32` | No | No |
| 5 | `linear_regression` | Linear (OLS) | baseline | None (OLS) | `18.4623 ± 0.2055` | `24.7131 ± 0.5335` | `0.6086 ± 0.0103` | `0.6108` | `18.1256` | `24.3839` | `0.6164` | `0.13` | No | No |
| 6 | `ridge` | Linear (`L2`) | tuned | GridSearchCV (13 alphas) | `18.4625 ± 0.2055` | `24.7131 ± 0.5334` | `0.6086 ± 0.0103` | `0.6108` | `18.1257` | `24.3839` | `0.6164` | `0.06` | No | No |
| 7 | `lasso` | Linear (`L1`) | tuned | GridSearchCV (9 alphas) | `18.8369 ± 0.2279` | `25.0289 ± 0.5164` | `0.5985 ± 0.0102` | `0.6003` | `18.5209` | `24.7164` | `0.6058` | `44.15` | No | No |
| 8 | `elasticnet` | Linear (`L1+L2`) | tuned | GridSearchCV (15 configs) | `18.8887 ± 0.2262` | `25.0993 ± 0.5159` | `0.5963 ± 0.0098` | `0.5978` | `18.5859` | `24.8099` | `0.6029` | `16.78` | No | No |

### 8.2 Pre-Declared 1-SD Selection Decision (`selection.json`)

1. **Primary Ranking:** Lowest 5-fold training `cv_RMSE_mean` $\rightarrow$ `xgboost (tuned)` leads at **`$15.8439`** (`std = $0.6824`).
2. **1-SD Tie Band:** $\text{Threshold} = 15.843868 + 0.682433 = \mathbf{\$16.5263}$. Any candidate with `cv_RMSE_mean <= $16.5263` is treated as statistically tied, with ties broken by lowest `val_RMSE` and then shortest `fit_time_s`.
3. **Outcome:** Second-place `random_forest (tuned)` scores `$16.5378 > $16.5263` (and is also `$0.72` worse on `val_RMSE` and slower to fit). **`xgboost (tuned)` wins outright** without invoking tie-breakers and without accessing the test set.

### 8.3 One-Time Locked Test-Set Evaluation (`final_test_metrics.csv`)

After freezing `xgboost (tuned)` and saving `artifacts/regression_selected_model.joblib`, `test_regression.csv` (`n = 7,571` unseen bookings, `57` features) was evaluated **once**:

| Evaluation Stage (`xgboost`, Optuna-Tuned) | Rows (`n`) | MAE ($) | MSE ($²) | RMSE ($) | $R^2$ |
|---|---:|---:|---:|---:|---:|
| 5-Fold Training Cross-Validation | `35,329` | `10.2515 ± 0.1626` | `251.4939` | `15.8439 ± 0.6824` | `0.8390 ± 0.0108` |
| Held-Out Validation Split | `7,573` | `9.7782` | `240.6934` | `15.5143` | `0.8447` |
| **Final Locked Test Split** | **`7,571`** | **`10.0391`** | **`240.4439`** | **`15.5063`** | **`0.8456`** |

**Generalization Check:** Test RMSE (`$15.5063`) matches Validation RMSE (`$15.5143`) to within **less than 1 cent (`$0.0080`)**, and Test $R^2$ (`0.8456`) slightly exceeds both Validation $R^2$ (`0.8447`) and 5-fold CV $R^2$ (`0.8390`). Relative to the OLS linear baseline (`Val RMSE $24.3839`, `Val R² 0.6164`), the deployed model reduces root-mean-squared pricing error by **`36.4%` (`-$8.88`)**, reduces mean absolute error by **`44.6%` (`-$8.09`)**, and explains **`84.6%`** of total room-rate variance at booking creation time.

---

## 9. Feature Importance, Interpretability & Test Error Analysis

### 9.1 Cross-Family Pricing Drivers (Linear vs. Random Forest vs. XGBoost)

Comparing learned weights across all three modeling paradigms (`linear_regression_coefficients.csv`, `random_forest_baseline_feature_importances.csv`, `xgboost_baseline_gain_importance_top15.csv`, and `xgboost_baseline_permutation_importance_top15.csv`) reveals a coherent economic picture of City Hotel pricing alongside a classic multicollinearity lesson:

| Pricing Dimension | Top Predictors | XGBoost Val Permutation ($\Delta$ RMSE $) | XGBoost Gain Share | Random Forest Impurity Share | OLS Linear Behavior |
|---|---|---:|---:|---:|---|
| **1. Seasonality & Calendar Timing** | `arrival_dayofyear` *(engineered B)*<br>`ArrivalDateYear`<br>`ArrivalDateWeekNumber`<br>`ArrivalDateMonth` | **`+10.151`** (#1)<br>**`+9.146`** (#2)<br>`+2.312` (#9)<br>`+0.994` (#15) | `1.92%` (#14)<br>`3.61%` (#9)<br>`—`<br>`2.80%` (#10) | **`11.61%`** (#3)<br>`7.90%` (#5)<br>`1.44%` (#15)<br>`3.92%` (#7) | Multicollinearity cancellation: `arrival_dayofyear = -658.90` vs `ArrivalDateMonth = +617.98` & `DayOfMonth = +58.09`; `ArrivalDateYear = +12.13/sd` (annual rate inflation) |
| **2. Booking Lead Horizon** | `LeadTime`<br>`booking_month` *(engineered D)*<br>`booking_dow` *(engineered D)* | **`+6.004`** (#3)<br>`—`<br>`—` | `—`<br>`—`<br>`—` | **`7.97%`** (#4)<br>`1.94%` (#13)<br>`1.22%` (#18) | `LeadTime = -7.83/sd` (advance bookings lock lower rates than last-minute demand surges) |
| **3. Reserved Room Tier** | `ReservedRoomType_F`<br>`ReservedRoomType_G`<br>`ReservedRoomType_D`<br>`ReservedRoomType_E` | **`+5.467`** (#4)<br>`+3.097` (#6)<br>`+2.203` (#10)<br>`+1.735` (#12) | **`21.72%`** (#1)<br>`7.68%` (#3)<br>`6.80%` (#4)<br>`10.34%` (#2) | **`13.91%`** (#1)<br>`5.30%` (#6)<br>`3.42%` (#9)<br>`2.65%` (#11) | Large positive tier premiums vs Standard Type `A`: `Type G = +$92.80`, `Type F = +$58.95`, `Type E = +$40.42`, `Type D = +$18.72` |
| **4. Party Occupancy** | `Adults`<br>`Children` | **`+3.930`** (#5)<br>`+2.351` (#8) | `6.52%` (#5)<br>`6.33%` (#6) | **`13.39%`** (#2)<br>`1.89%` (#14) | Extra-occupant surcharges: `Adults = +$6.58/sd`, `Children = +$5.38/sd` |
| **5. Meal Plan Add-Ons** | `Meal_HB` (Half Board)<br>`Meal_SC` (Self-Catering) | `+2.702` (#7)<br>`+1.709` (#13) | `3.95%` (#8)<br>`2.67%` (#11) | `3.30%` (#10)<br>`1.07%` (#19) | Relative to `BB` (Bed & Breakfast): `Meal_HB = +$30.36`, `Meal_FB = +$11.17`, `Meal_SC = -$12.91` |
| **6. Market Channel & Corporate Accounts** | `MarketSegment_Offline TA/TO`<br>`MarketSegment_Online TA`<br>`HasCompany` | `+1.947` (#11)<br>`+1.618` (#14)<br>`—` | `3.99%` (#7)<br>`2.24%` (#13)<br>`2.25%` (#12) | `3.81%` (#8)<br>`0.73%` (#22)<br>`1.31%` (#16) | Bulk/contract discounts vs retail OTA rates: `Offline TA/TO = -$14.04`, `Corporate = -$9.10`, `Online TA = +$11.68` |

**Key Interpretability Takeaways:**
- **Engineered `arrival_dayofyear` is the #1 Permutation Driver (`+$10.15` RMSE increase when shuffled):** Even though `ReservedRoomType_F` has the largest single-split *Gain* (`21.7%`) by separating high-priced suites early in each tree, `arrival_dayofyear` is relied upon across virtually every room tier to track fine-grained holiday, conference, and seasonal demand waves that coarse integer `ArrivalDateMonth` misses.
- **Why OLS Explodes on Collinear Calendar Features While Trees Thrive:** Because `arrival_dayofyear` is nearly an exact linear combination of `ArrivalDateMonth` and `ArrivalDateDayOfMonth` ($r \approx 0.995$), unregularized OLS assigns unstable opposing weights (`-658.9` vs `+618.0`), and ElasticNet zeros `arrival_dayofyear` out. Decision trees suffer zero variance inflation from collinearity and simply split on `arrival_dayofyear` directly.

### 9.2 Locked Test-Set Residual & Stratified Error Analysis (`final_test_predictions.csv`)

Analyzing `Residual = ActualADR - PredictedADR` across all `7,571` locked test bookings for the deployed Optuna-tuned XGBoost model confirms well-calibrated errors:

- **Global Residual Distribution:** Mean residual = **`-$0.0930`** (virtually zero systematic bias), Median = **`+$0.5014`**, IQR = **`[-$5.97, +$6.60]`**, 5th–95th percentile = **`[-$24.60, +$21.54]`** (`min = -$157.09`, `max = +$124.87`).
- **Dollar Accuracy Tolerance Bands on Unseen Test Bookings:**
  - Within **`±$5.00`**: **`41.83%`** (`3,167 / 7,571` bookings)
  - Within **`±$10.00`**: **`66.41%`** (`5,028 / 7,571` bookings — two-thirds of all reservations)
  - Within **`±$15.00`**: **`79.24%`** (`5,999 / 7,571` bookings)
  - Within **`±$20.00`**: **`86.75%`** (`6,568 / 7,571` bookings)
  - Within **`±$30.00`**: **`94.21%`** (`7,133 / 7,571` bookings)
  - Within **`±$50.00`**: **`98.55%`** (`7,461 / 7,571` bookings; only `1.45%` exceed `$50` error)

| Actual Test ADR Bracket | Test Bookings (`n`) | Share of Test Set | Segment MAE ($) | Segment RMSE ($) | Mean Bias ($\text{Pred} - \text{Actual}$) | Diagnostic Behaviour |
|---|---:|---:|---:|---:|---:|---|
| **Discount / Economy (`[$11.25, $75)`)** | `926` | `12.2%` | `$11.29` | `$19.44` | `+$9.62` (over-predicts) | Unobserved ad-hoc promotional/staff discounts pull actual rate below standard room-date expectation. |
| **Core Mid-Market (`[$75, $110)`)** | `3,156` | `41.7%` | **`$8.27`** | **`$12.52`** | `+$2.76` | Highest-density booking regime; sub-`$8.30` typical error. |
| **Upper Mid-Market (`[$110, $150)`)** | `2,239` | `29.6%` | **`$9.06`** | **`$12.63`** | `-$2.28` | Strong seasonal/tier calibration across standard & superior rooms. |
| **Premium (`[$150, $210)`)** | `1,043` | `13.8%` | `$13.85` | `$19.58` | `-$7.75` (under-predicts) | High-demand dates & family rooms; moderate regression toward the conditional mean. |
| **Luxury / Peak Surge (`[$210, $373]`)** | `207` | `2.7%` | `$22.81` | `$32.50` | `-$17.92` (under-predicts) | Thin upper tail (`2.7%` of bookings); unrecorded event surges or bespoke suite add-ons not present in PMS columns. |

Across the middle **`71.3%`** of hotel bookings (`$75–$150`), the model achieves an MAE of **`$8.27–$9.06`** (`RMSE ~$12.55`). Remaining tail errors reflect classic conditional-expectation shrinkage on unobserved promotional codes (low tail) and unrecorded city-wide event spikes or room add-ons (high tail).

---

## 10. Saved-Artifact Inference, Streamlit Frontend & Test Suite

### 10.1 Zero-Retraining Production Inference (`src/inference/regression_inference.py`)

To guarantee strict separation between offline training and online scoring:

1. **Saved Preprocessor Contract (`artifacts/regression_preprocessor.joblib`):** Stores the train-fitted `StandardScaler`, `OneHotEncoder`, `top_10_countries`, training `country_mode` (`"PRT"`), source/categorical column lists, and the exact 57-element `feature_columns` ordering.
2. **Saved Model Bundle (`artifacts/regression_selected_model.joblib`):** Stores `model_name` (`"xgboost"`), `config` (`"tuned"`), `params`, `feature_columns`, and the fitted `XGBRegressor` estimator (alongside individual `.joblib`/`.pkl` artifacts for OLS, Ridge, Lasso, ElasticNet, and Random Forest).
3. **Raw Booking Transformation (`transform_raw_bookings` & `predict_adr`):** Accepts raw single bookings (`dict`/JSON) or batch tables (CSV/Excel/DataFrame) in raw `H2.csv` format, strips whitespace, normalizes `"NULL"` tokens, derives `HasAgent`/`HasCompany`, drops any post-booking leakage columns if present, maps text month names (`"January".. "December"` $\rightarrow 1..12$), maps unseen/rare countries to `"Other"`, computes the 5 `B+D` calendar features, applies `.transform()` (never `.fit()`), asserts exact column-order parity against `feature_columns`, and outputs dollar `PredictedADR` (`~$134.21–$134.98` on the built-in French July Room-`D` family `SAMPLE_BOOKING`).

### 10.2 Interactive Streamlit Application (`app/regression.py`, `src/app/regression_page.py`)

Launching `streamlit run app/regression.py` serves a 6-tab interactive review and testing console that reads directly from saved outputs/artifacts without hidden background training:

1. **`Dataset` Tab:** Displays upstream `All_models_data.csv` summary grids (`78,092 × 31`), the full Milestone 2 cleaning row-count chain (`50,473` cleaned $\rightarrow$ `35,329` / `7,573` / `7,571`), missing-cell audits, dropped leakage column explanations, and training-only `ADR` distribution histograms.
2. **`Analysis results` Tab:** Presents Linear Regression, Random Forest, and XGBoost baseline CV/validation metrics, top gain/permutation feature importances, residual diagnostics, and both Linear Regression and Random Forest PCA tables and figures.
3. **`Train / artifacts` Tab:** Shows live presence/status checks for all 8 `.joblib`/`.pkl` artifacts in `artifacts/` and provides explicit user-confirmed triggers to regenerate preprocessing or model artifacts if missing on a fresh machine.
4. **`Tuning results` Tab:** Interactive side-by-side baseline-vs-tuned metric comparisons, hyperparameter search spaces, CV trial leaderboards, and regularized coefficient inspection across Ridge, Lasso, ElasticNet, XGBoost, and Random Forest.
5. **`Predict` Tab:** Supports choosing any saved regression artifact (`Selected model` default, OLS, Ridge, Lasso, ElasticNet, XGBoost, or Random Forest) for **(a)** validated single-booking form entry (enforcing training date/guest/night bounds) and **(b)** batch CSV/Excel file uploads—automatically computing live `MAE`, `MSE`, `RMSE`, and $R^2$ against ground truth whenever an `ADR` column is included in the uploaded file, plus one-click CSV download.
6. **`Selected model` Tab:** Highlights the 8-model 1-SD CV leaderboard, `model_comparison.png`, selection rationale (`selection.json`), and locked test-set metrics and residual plots (`final_test_diagnostics.png`).

### 10.3 Automated Verification (`tests/`)

Twelve dedicated `pytest` modules guard every contract of the regression subsystem:

| Test Module | Verified Contracts |
|---|---|
| `tests/test_features_m2.py` | Row-wise calendar formulas (`Groups A–D`), weekend logic, lead-time date subtraction, zero data leakage |
| `tests/test_regression_baseline.py` | Split loader integrity, missing-value rejection, OLS CV & validation metric reproducibility |
| `tests/test_regression_linear_tuning.py` | Ridge/Lasso/ElasticNet `GridSearchCV` execution, coefficient export, artifact persistence |
| `tests/test_regression_pca.py` | Fold-isolated Linear Regression PCA pipeline, variance thresholds, loadings & plot generation |
| `tests/test_regression_random_forest.py` | Random Forest baseline CV, validation predictions, impurity importance export |
| `tests/test_regression_random_forest_tuning.py` | `RandomizedSearchCV` search space serialization, tuned vs baseline comparison |
| `tests/test_regression_random_forest_pca.py` | Separate RF-PCA pipeline (`VarianceThreshold → StandardScaler → PCA → RF`) |
| `tests/test_regression_xgboost.py` | XGBoost `hist` baseline CV, validation diagnostics, gain & permutation importances |
| `tests/test_regression_xgboost_tuning.py` | Optuna Trial-0 baseline enqueueing, TPE trial logging, tuned artifact generation |
| `tests/test_regression_comparison.py` | 8-model aggregation, 1-SD CV tie-break selection logic, one-time locked test evaluation |
| `tests/test_regression_inference.py` | Raw booking cleanup, `"NULL"`/`HasAgent`/`HasCompany` handling, schema mismatch errors, zero-retraining prediction |
| `tests/test_regression_page.py` | Streamlit UI rendering, form validation bounds, batch CSV/Excel prediction, missing-artifact graceful states |

---

## 11. Complete Asset Inventory & Reproduction Guide

### 11.1 Repository Map for Task A (Regression)

- **Preprocessing & Feature Engineering:** `src/Preprocessing/Regression/Regression_M2.py`, `src/Preprocessing/Regression/features_M2.py`
- **Active Split Matrices (`58` cols = `57` features + `ADR`):** `src/data/regression_data/Milestone 2/{regression_cleaned.csv, train_regression.csv, val_regression.csv, test_regression.csv}`
- **Modeling, PCA, Tuning & Selection:** `src/regression/{baseline_M2.py, linear_tuning.py, save_linear_artifact.py, pca_regression.py, random_forest.py, random_forest_tuning.py, random_forest_pca.py, xgboost_regressor.py, xgboost_tuning.py, xgboost_importance_M2.py, xgboost_feature_ablation_M2.py, feature_set_confirmation_M2.py, ADR_noise_check.py, comparison.py}`
- **Inference & Frontend:** `src/inference/regression_inference.py`, `app/regression.py`, `src/app/regression_page.py`
- **Saved Evaluation Outputs & Plots:** `outputs/regression/Milestone 2/` (baselines, tuning CSV/JSONs, importances, diagnostics), `outputs/regression/Milestone 2/comparison/` (`model_comparison.csv`, `model_comparison.png`, `selection.json`, `final_test_metrics.csv`, `final_test_predictions.csv`, `final_test_diagnostics.png`), and `outputs/regression/pca/`
- **Git-Ignored Deployment Artifacts (`artifacts/`):** `regression_preprocessor.joblib`, `regression_selected_model.joblib`, `regression_linear_regression.pkl`, `regression_{ridge,lasso,elasticnet,random_forest,xgboost}_tuned.joblib`

### 11.2 End-to-End Reproduction Commands

Run from the repository root (`Machine_Learning_Project`) using the project virtual environment:

```bash
# 1. Regenerate leak-free 57-feature B+D splits and artifacts/regression_preprocessor.joblib
python src/Preprocessing/Regression/Regression_M2.py

# 2. Run untuned baselines (5-fold train CV + validation diagnostics)
python main.py baseline --task regression --model all
python main.py evaluate --task regression --model all
python -m src.regression.save_linear_artifact

# 3. Run hyperparameter tuning across all model families (Ridge, Lasso, ElasticNet, RF, XGBoost)
python main.py tune --task regression --model all

# 4. Run Linear Regression PCA and Random Forest PCA experiments
python main.py pca --task regression --model linear_regression
python main.py pca --task regression --model random_forest

# 5. Run unified 8-model 1-SD CV selection, save deployed model, and evaluate locked test set once
python main.py compare --task regression

# 6. Run saved-artifact CLI inference (built-in sample booking or custom JSON/CSV)
python -m src.inference.regression_inference
python -m src.inference.regression_inference --input path/to/new_bookings.csv --output predictions.csv

# 7. Launch the interactive Streamlit regression frontend
streamlit run app/regression.py

# 8. Execute all 12 automated regression pytest suites
python -m pytest tests/test_features_m2.py tests/test_regression_*.py -q
```
