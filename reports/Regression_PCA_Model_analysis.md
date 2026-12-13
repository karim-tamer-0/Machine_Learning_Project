# Task A (Linear Regression / ADR Prediction) - Milestone 2 Documentation

> **Split-change note:** This report predates the low-ADR removal (`ADR < 11.25`) and uses the previous 51-feature split. Its PCA, Random Forest, and model results must be rerun. See `reports/ADR_outlier_handling_M2.md` for the current split and Linear Regression results.

**Course:** CSE382 Introduction to Machine Learning  
**Team:** 28  
**Target Variable:** Average Daily Rate (`ADR`)  
**Dataset:** Hotel bookings (`H2.csv` - 79,330 raw records)  
**Active pipeline:** `src/Preprocessing/Regression/Regression_M2.py`  
**Active data:** `src/data/regression_data/Milestone 2/`

---

## 1. Summary of Contributions

The Task A regression subteam completed the Milestone 2 data and modeling pipeline:

1. **Milestone 2 preprocessing (`src/Preprocessing/Regression/Regression_M2.py`):**
   - Reads the shared cleaned booking data and keeps only pre-booking features.
   - Strips padded text before building `HasAgent` and `HasCompany`, so both flags retain usable variance instead of becoming constant.
   - Removes `ADR <= 0` rows and the single `ADR = 5400` outlier.
   - Removes exact duplicate rows before splitting.
   - Groups countries outside the fixed top 10 into `Other` before final deduplication and splitting.
   - Removes the former post-split country-regrouping block. That block could recreate identical rows after the split, restore `Country_USA` incorrectly, and leak duplicates across partitions.
   - Fits the one-hot encoder and standard scaler on the training split only.
   - Writes duplicate-free train/validation/test matrices under `src/data/regression_data/Milestone 2/`.

2. **Linear Regression baseline (`src/regression/baseline_M2.py`):**
   - OLS Linear Regression with 5-fold cross-validation on the training split.
   - Validation metrics, coefficients, prediction files, and residual diagnostics are written to `outputs/regression/Milestone 2/`.

3. **PCA analysis (`src/regression/pca_analysis.py`):**
   - PCA is fitted strictly on scaled training features.
   - Compares the full feature set with 99%, 95%, 90%, 85%, and 80% variance, plus 3D and 2D projections.
   - Outputs are written to `outputs/regression/pca/`.

4. **Random Forest (`src/regression/random_forest.py`, `random_forest_tuning.py`, `random_forest_pca.py`):**
   - Untuned baseline, cross-validation, validation evaluation, hyperparameter tuning, and PCA comparison.
   - Outputs are written to `outputs/regression/Milestone 2/`.

5. **Tests (`tests/test_regression_baseline.py`, `tests/test_regression_pca.py`, `tests/test_main.py`):**
   - Updated Milestone 2 shapes to `X_train = (35392, 51)`.
   - Updated split CSV expectations to `(35392, 52)`, `(7586, 52)`, and `(7585, 52)`.
   - Verify repaired flags, zero duplicates within and across splits, and test-set isolation.
   - Regression and CLI tests pass.

---

## 2. Model Performance

Regression accuracy is evaluated with continuous distance metrics:

- **R² (Coefficient of Determination):** fraction of ADR variance explained; closer to 1.0 is better.
- **MAE (Mean Absolute Error):** average absolute prediction error in dollars.
- **RMSE (Root Mean Squared Error):** penalizes large errors more heavily.

### 2.1 Linear Regression Baseline (Milestone 2 Data)

| Evaluation stage | MAE ($) | MSE | RMSE ($) | R² |
|-|:-:|:-:|:-:|:-:|
| **5-fold CV (train)** | 18.9506 ± 0.2428 | - | 25.1082 ± 0.4294 | 0.5944 ± 0.0122 |
| **Validation** | **18.9400** | **638.2915** | **25.2644** | **0.6075** |

The baseline predicts ADR within about $18.94 on average and explains about 60.75% of validation variance.

### 2.2 PCA Feature Compression (Linear Regression, Validation Set)

| Representation | Components (k) | Retained variance | Val MAE ($) | Val RMSE ($) | Val R² |
|-|:-:|:-:|:-:|:-:|:-:|
| **Full original features** | **51** | **100.0%** | **18.9400** | **25.2644** | **0.6075** |
| PCA 99% variance | 44 | 99.3% | 18.9425 | 25.3137 | 0.6060 |
| PCA 95% variance | 39 | 95.6% | 20.2272 | 26.8272 | 0.5574 |
| PCA 90% variance | 35 | 90.8% | 21.1526 | 27.7589 | 0.5262 |
| PCA 85% variance | 32 | 86.0% | 21.4919 | 28.0952 | 0.5146 |
| PCA 80% variance | 29 | 80.6% | 21.8570 | 28.6069 | 0.4968 |
| PCA 3 components | 3 | 20.0% | 28.3001 | 37.2407 | 0.1472 |
| PCA 2 components | 2 | 14.8% | 28.4763 | 37.7235 | 0.1249 |

**PCA takeaway:** Full original features perform best. Keeping 99% of the variance is nearly identical, but performance drops noticeably at 95% and below. The 2D projection is useful for visualization, not primary prediction.

### 2.3 Random Forest (Milestone 2 Data)

| Model | Stage | MAE ($) | RMSE ($) | R² |
|-|-|:-:|:-:|:-:|
| Untuned Random Forest | 5-fold CV (train) | 10.7620 | 17.3675 | 0.8060 |
| Untuned Random Forest | Validation | 10.4321 | 16.8952 | 0.8245 |
| Tuned Random Forest | 5-fold CV (train) | 10.6536 | 16.9417 | 0.8154 |
| Tuned Random Forest | Validation | **10.3282** | **16.6034** | **0.8305** |

Tuned parameters selected by 5-fold training cross-validation (`RandomizedSearchCV`, `n_iter=15`, metric: RMSE):

- `n_estimators = 157`
- `max_depth = 37`
- `max_features = 0.5`
- `min_samples_leaf = 2`
- `min_samples_split = 2`

Random Forest PCA comparison (validation R²):

| Representation | Components | Untuned R² | Tuned R² |
|-|:-:|:-:|:-:|
| Full original features | 51 | 0.8245 | **0.8305** |
| PCA 99% variance | 44 | 0.7424 | 0.7500 |
| PCA 95% variance | 39 | 0.7289 | 0.7363 |
| PCA 90% variance | 35 | 0.6965 | 0.7041 |
| PCA 80% variance | 29 | 0.6898 | 0.6983 |

Random Forest clearly outperforms Linear Regression, and the full 51-feature space remains stronger than orthogonal PCA components for axis-aligned tree splits.

### 2.4 Regularized Linear Regression (Ridge, Lasso, ElasticNet)

Grid search (`GridSearchCV`, 5-fold training CV, metric: RMSE) over penalty strength $\alpha$ (and $l_1$ ratio for ElasticNet):

| Model | Config | Best Params | CV RMSE ($) | Val MAE ($) | Val RMSE ($) | Val R² |
|-|-|-|:-:|:-:|:-:|:-:|
| OLS Baseline | Untuned | — | 25.1082 ± 0.4294 | 18.9400 | 25.2644 | 0.6075 |
| Ridge (L2) | Tuned | `alpha = 1.0` | 25.1022 ± 0.4200 | 18.9403 | 25.2639 | 0.6075 |
| Lasso (L1) | Tuned | `alpha = 0.01` | 25.1222 ± 0.4146 | 18.9317 | 25.2712 | 0.6073 |
| ElasticNet (L1+L2) | Tuned | `alpha = 0.01, l1_ratio = 0.9` | 25.1944 ± 0.3991 | 18.9290 | 25.2899 | 0.6067 |

Regularization confirms that linear models plateau around $R^2 \approx 0.6075$ because ADR depends strongly on non-linear interactions across season, room type, lead time, and booking channel.

### 2.5 XGBoost Regressor (Untuned Baseline vs. Optuna Bayesian Tuning)

Bayesian hyperparameter optimization (`Optuna TPESampler(seed=42)`, `n_trials = 25`, 5-fold training CV, metric: RMSE) in `src/regression/xgboost_tuning.py` over `n_estimators` (150–600), `max_depth` (3–10), `learning_rate` (0.01–0.25 log-scale), `subsample` (0.6–1.0), `colsample_bytree` (0.5–1.0), `min_child_weight` (1–10), and `reg_lambda` ($10^{-3}$–10 log-scale), compared against the untuned baseline in `src/regression/xgboost_regressor.py`:

| Model | Stage | MAE ($) | RMSE ($) | R² | Fit Time (s) |
|-|-|:-:|:-:|:-:|:-:|
| Untuned XGBoost (`baseline`) | 5-fold CV (train) | 11.5887 ± 0.1801 | 17.3863 ± 0.3079 | 0.8055 ± 0.0066 | 0.67 / fold |
| Untuned XGBoost (`baseline`) | Validation | 11.3287 | 16.7286 | 0.8279 | 0.81 |
| Optuna-Tuned XGBoost (`tuned`) | 5-fold CV (train) | 10.6671 ± 0.1577 | **16.4272 ± 0.3689** | **0.8264 ± 0.0067** | — |
| Optuna-Tuned XGBoost (`tuned`) | Validation | 10.4546 | **16.0348** | **0.8419** | 3.99 |

Best Optuna-tuned XGBoost hyperparameters: `n_estimators = 343`, `max_depth = 10`, `learning_rate = 0.0748`, `subsample = 0.6080`, `colsample_bytree = 0.6641`, `min_child_weight = 4`, `reg_lambda = 6.7406`.

### 2.6 Unified Model Family Comparison, Selection & Final Locked Test-Set Evaluation

**Selection rule (strictly CV + validation; test split untouched):**
1. Lowest mean 5-fold training CV RMSE.
2. Configurations within 1 CV fold standard deviation of the lowest CV RMSE are treated as tied; among tied configurations, lowest validation RMSE wins, followed by shorter fit time.

| CV Rank | Model | Family | Config | Tuning Technique | CV RMSE ($) | CV R² | Val MAE ($) | Val RMSE ($) | Val R² | Selected |
|:-:|:-|:-|:-:|:-|:-:|:-:|:-:|:-:|:-:|:-:|
| **1** | **`xgboost`** | **Gradient Boosting** | **tuned** | **Optuna (TPE)** | **16.4272 ± 0.3689** | **0.8264** | **10.4546** | **16.0348** | **0.8419** | **Yes** |
| 2 | `random_forest` | Bagging Ensemble | tuned | RandomizedSearchCV | 16.9417 ± 0.4004 | 0.8154 | 10.3282 | 16.6034 | 0.8305 | No |
| 3 | `random_forest` | Bagging Ensemble | baseline | None (untuned) | 17.3675 ± 0.3622 | 0.8060 | 10.4321 | 16.8952 | 0.8245 | No |
| 4 | `xgboost` | Gradient Boosting | baseline | None (untuned) | 17.3863 ± 0.3079 | 0.8055 | 11.3287 | 16.7286 | 0.8279 | No |
| 5 | `ridge` | Linear (L2) | tuned | GridSearchCV | 25.1022 ± 0.4200 | 0.5946 | 18.9403 | 25.2639 | 0.6075 | No |
| 6 | `linear_regression` | Linear | baseline | None (untuned) | 25.1082 ± 0.4294 | 0.5944 | 18.9400 | 25.2644 | 0.6075 | No |
| 7 | `lasso` | Linear (L1) | tuned | GridSearchCV | 25.1222 ± 0.4146 | 0.5940 | 18.9317 | 25.2712 | 0.6073 | No |
| 8 | `elasticnet` | Linear (L1+L2) | tuned | GridSearchCV | 25.1944 ± 0.3991 | 0.5917 | 18.9290 | 25.2899 | 0.6067 | No |

**Final Locked Test-Set Evaluation (`test_regression.csv`, $n = 7,585$, evaluated once after selection):**

| Deployed Model | Test MAE ($) | Test MSE | Test RMSE ($) | Test R² |
|:-|:-:|:-:|:-:|:-:|
| **Optuna-Tuned XGBoost Regressor** | **10.6177** | **304.9221** | **17.4620** | **0.8128** |

---

## 3. Data Correction and Split Integrity

Versions 1 and 2 removed duplicates before country grouping. Grouping countries afterward could create identical rows that were already split across train, validation, and test.

The Milestone 2 pipeline fixes the order:

1. Start from the shared cleaned input.
2. Strip padded text and rebuild `HasAgent` / `HasCompany`.
3. Remove `ADR <= 0` and the `ADR = 5400` outlier.
4. Remove exact duplicates.
5. Group countries outside the fixed top 10 into `Other`.
6. Remove duplicates again after grouping.
7. Split 70% / 15% / 15% with seed 42.
8. Verify zero duplicate rows within each split and zero overlap across splits.
9. Fit the encoder and scaler only on the training split.

Final Milestone 2 sizes:

| File | Rows | Columns |
|-|:-:|:-:|
| `regression_cleaned.csv` | 50,563 | 25 |
| `train_regression.csv` | 35,392 | 52 |
| `val_regression.csv` | 7,586 | 52 |
| `test_regression.csv` | 7,585 | 52 |

The split files contain 51 model features plus the `ADR` target. The test split remains unused by training, cross-validation, validation evaluation, and PCA.

`HasAgent` and `HasCompany` in the cleaned table:

- `HasAgent`: 45,802 ones, 4,761 zeros
- `HasCompany`: 2,314 ones, 48,249 zeros

---

## 4. How to Run and Check the Code

Run all commands from the repository root.

### Step 1: Rebuild Milestone 2 data

```bash
python src/Preprocessing/Regression/Regression_M2.py
```

This writes the cleaned table and splits to `src/data/regression_data/Milestone 2/`.

### Step 2: Run the regression tests

```bash
python -m pytest -q tests/test_regression_baseline.py tests/test_regression_pca.py tests/test_main.py
```

### Step 3: Linear Regression baseline and validation

```bash
python main.py baseline --task regression --model linear_regression
python main.py evaluate --task regression --model linear_regression
```

Outputs:

- `outputs/regression/Milestone 2/baseline_cv_metrics.csv`
- `outputs/regression/Milestone 2/baseline_validation_metrics.csv`
- `outputs/regression/Milestone 2/linear_regression_coefficients.csv`
- `outputs/regression/Milestone 2/linear_regression_predictions_val.csv`
- `outputs/regression/Milestone 2/linear_regression_residuals.png`

### Step 4: PCA experiments

```bash
python main.py pca --task regression
python main.py pca --task regression --model random_forest
```

Outputs:

- `outputs/regression/pca/pca_model_comparison.csv`
- `outputs/regression/pca/pca_scree.png`
- `outputs/regression/pca/pca_2d_adr.png`
- `outputs/regression/Milestone 2/random_forest_pca_comparison.csv`

### Step 5: Random Forest and XGBoost baseline, validation, and tuning

```bash
python main.py baseline --task regression --model random_forest
python main.py evaluate --task regression --model random_forest
python main.py tune --task regression --model random_forest
python main.py baseline --task regression --model xgboost
python main.py evaluate --task regression --model xgboost
python main.py tune --task regression --model xgboost
```

Outputs:

- `outputs/regression/Milestone 2/random_forest_baseline_cv_metrics.csv`
- `outputs/regression/Milestone 2/random_forest_baseline_validation_metrics.csv`
- `outputs/regression/Milestone 2/random_forest_tuning_cv_results.csv`
- `outputs/regression/Milestone 2/random_forest_baseline_vs_tuned.csv`
- `outputs/regression/Milestone 2/xgboost_baseline_cv_metrics.csv`
- `outputs/regression/Milestone 2/xgboost_baseline_validation_metrics.csv`
- `outputs/regression/Milestone 2/xgboost_tuning_cv_results.csv`
- `outputs/regression/Milestone 2/xgboost_baseline_vs_tuned.csv`

### Step 6: Unified model comparison, final test evaluation, and saved-artifact inference

```bash
python main.py compare --task regression
python main.py predict --task regression
```

Outputs:

- `outputs/regression/Milestone 2/comparison/model_comparison.csv`
- `outputs/regression/Milestone 2/comparison/model_comparison.png`
- `outputs/regression/Milestone 2/comparison/selection.json`
- `outputs/regression/Milestone 2/comparison/final_test_metrics.csv`
- `outputs/regression/Milestone 2/comparison/final_test_diagnostics.png`
- `artifacts/regression_preprocessor.joblib` & `artifacts/regression_selected_model.joblib` (local inference artifacts, git-ignored)

---

## 5. Notes

- The active baseline module is `src/regression/baseline_M2.py`; `pca_analysis.py` imports it directly.
- Only `src/data/regression_data/Milestone 2/` is active. The superseded Version 2 and Version 3 data folders were removed from the repository and archived locally for reference.
- Random Forest model files are produced by the existing RF modules; their source was rerun on the corrected Milestone 2 splits, not redesigned in this step.
