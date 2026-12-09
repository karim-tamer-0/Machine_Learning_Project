# Task A (Linear Regression / ADR Prediction) - Milestone 2 Documentation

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
| Tuned Random Forest | Validation | **10.3282** | **16.6034** | **0.8305** |

Tuned parameters selected by cross-validation:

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

Random Forest clearly outperforms Linear Regression, but the full feature set remains better than any compressed PCA representation.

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

### Step 5: Random Forest baseline, validation, and tuning

```bash
python main.py baseline --task regression --model random_forest
python main.py evaluate --task regression --model random_forest
python main.py tune --task regression --model random_forest
```

Outputs:

- `outputs/regression/Milestone 2/random_forest_baseline_cv_metrics.csv`
- `outputs/regression/Milestone 2/random_forest_baseline_validation_metrics.csv`
- `outputs/regression/Milestone 2/random_forest_tuning_cv_results.csv`
- `outputs/regression/Milestone 2/random_forest_baseline_vs_tuned.csv`

---

## 5. Notes

- The active baseline module is `src/regression/baseline_M2.py`; `pca_analysis.py` imports it directly.
- Only `src/data/regression_data/Milestone 2/` is active. The superseded Version 2 and Version 3 data folders were removed from the repository and archived locally for reference.
- Random Forest model files are produced by the existing RF modules; their source was rerun on the corrected Milestone 2 splits, not redesigned in this step.
