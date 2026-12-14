# ADR Outlier Handling for Milestone 2 Regression (City Hotel H2)

**Target:** `ADR`<br>
**Active pipeline:** `src/Preprocessing/Regression/Regression_M2.py`<br>
**Baseline:** `src/regression/baseline_M2.py`<br>
**Split:** 70% / 15% / 15%, `random_state=42`

## 1. IQR Diagnostics

The following statistics were computed on the cleaned full dataset before the low-ADR filter:

| Statistic | Value |
|-|:-:|
| Q1 | 85.50 |
| Median | 107.00 |
| Q3 | 135.00 |
| IQR | 49.50 |
| Lower fence = Q1 - 1.5 x IQR | 11.25 |
| Upper fence = Q3 + 1.5 x IQR | 209.25 |
| `ADR == 0` rows | 0 |
| `ADR < 11.25` rows | 90 |
| `ADR > 209.25` rows | 1,314 |
| `ADR > 300` rows | 42 |
| `ADR > 350` rows | 6 |
| `ADR > 400` rows | 2 |
| `ADR > 500` rows | 1 |

The 90 low-ADR rows have mean ADR approximately 5.32, maximum 10.0, and minimum 0.5. These are implausible room rates and are treated as label errors.

## 2. Outlier Rules and Justification

### Low-ADR removal (all splits)

`MIN_VALID_ADR = 11.25` is the IQR lower fence from the full-dataset EDA. Rows with `ADR < 11.25` are removed from the full dataset **before splitting**, so the same filter applies to train, validation, and test.

This is a one-time label-cleaning filter, not a fitted model parameter. The provenance is the full-dataset lower fence, which is a minor documented limitation, but the fixed cutoff is applied equally to every split and does not feed any model parameter or model-selection decision.

The removal count is guarded with an assertion of exactly 90 rows. The maximum removed ADR is printed and is expected to be 10.0.

### High-ADR handling

The 1,314 rows above the upper fence are **not removed** from the primary dataset. They are mostly genuine peak/premium rates, and dropping them would bias the model and shrink the target range. They remain in validation and test.

Three train-only cap variants are compared:

| Variant | Rule | Rows affected in full data | Rows dropped from train |
|-|-|:-:|:-:|
| No cap | Keep all training rows | 0 | 0 |
| Cap 350 | Drop train rows with `ADR > 350` | 6 | 3 |
| Cap 300 | Drop train rows with `ADR > 300` | 42 | 29 |

Rows are **dropped, not clipped**. Validation and test are never capped. The caps are applied to the training set only so every variant is scored on the same validation set.

## 3. Split Protocol

The split logic and ratios are unchanged from the previous Milestone 2 run:

- `test_size=0.15` for the test partition
- `test_size=0.1765` for validation within the remaining 85%
- `random_state=42`
- Encoder and scaler fitted on the training split only

Row-count trail:

| Stage | Rows |
|-|:-:|
| Cleaned full data before low-ADR removal | 50,563 |
| Low-ADR rows removed (`ADR < 11.25`) | 90 |
| Cleaned full data after removal | 50,473 |
| Training split | 35,329 |
| Validation split | 7,573 |
| Test split | 7,571 |

After the earlier low-ADR change the split had **52 features plus `ADR` (53 CSV columns)**, including `MarketSegment_Undefined`. The current split now has **57 features plus `ADR` (58 CSV columns)** after selecting engineered groups B+D; downstream models must be rerun.

## 4. Before/After Low-ADR Removal

### Data and split comparison

| Item | Before removal | After removal |
|-|:-:|:-:|
| Cleaned rows | 50,563 | 50,473 |
| Training rows | 35,392 | 35,329 |
| Validation rows | 7,586 | 7,573 |
| Test rows | 7,585 | 7,571 |
| Features plus `ADR` | 51 + `ADR` | 52 + `ADR` |

### Untuned OLS baseline comparison

The numbers in this subsection were computed on the earlier **52-feature** matrix. They are retained as historical results.

The "before" results are the committed baseline on the old split. The old CV MSE was recomputed from the committed old training split because the earlier saved CV table did not include MSE.

| Evaluation | Metric | Before removal | After removal (no cap) | Change |
|-|-|:-:|:-:|:-:|
| 5-fold CV | MAE | 18.9506 +/- 0.2428 | 18.9085 +/- 0.2294 | -0.0421 |
| 5-fold CV | MSE | 630.6082 +/- 21.5858 | 630.2059 +/- 26.0333 | -0.4023 |
| 5-fold CV | RMSE | 25.1082 +/- 0.4294 | 25.0987 +/- 0.5113 | -0.0095 |
| 5-fold CV | R2 | 0.5944 +/- 0.0122 | 0.5963 +/- 0.0100 | +0.0019 |
| Validation | MAE | 18.9400 | 18.6155 | -0.3245 |
| Validation | MSE | 638.2915 | 616.0955 | -22.1960 |
| Validation | RMSE | 25.2644 | 24.8213 | -0.4431 |
| Validation | R2 | 0.6075 | 0.6025 | -0.0050 |

### Untuned OLS on the current 57-feature B+D matrix

The current matrix includes the selected engineered groups B+D, with all engineered columns standardized by the train-fitted scaler. The test split was not evaluated. The 61-feature A+B+D column is retained as the prior candidate result.

| Evaluation | Metric | 52-feature result | 61-feature A+B+D (prior) | 57-feature B+D (current) |
|-|-|:-:|:-:|:-:|
| 5-fold CV | RMSE | 25.0987 +/- 0.5113 | 24.6894 +/- 0.5276 | 24.7131 +/- 0.5335 |
| Validation | MAE | 18.6155 | 18.1188 | 18.1256 |
| Validation | MSE | 616.0955 | 593.5993 | 594.5723 |
| Validation | RMSE | 24.8213 | 24.3639 | 24.3839 |
| Validation | R2 | 0.6025 | 0.6170 | 0.6164 |

B+D improves CV RMSE by `0.3856`, validation RMSE by `0.4375`, and validation R² by `0.0139` versus the 52-feature matrix. It is nearly identical to the prior A+B+D result, with a small expected loss because the cross-model selection chose the smaller B+D set.

Interpretation of the original 52-feature table:

- CV R2 increased slightly after removing the low-ADR rows.
- Validation R2 decreased slightly, even though validation MAE, MSE, and RMSE all improved.
- R2 is not directly comparable across the two datasets because removing the 90 very low ADR values reduces target variance, which changes the R2 denominator.
- The error metrics are the clearer comparison: the model predicts ordinary ADR bookings better after the implausible low labels are removed.

## 5. Cap Experiment Results

All models are the untuned OLS baseline. CV is 5-fold on the capped training split. Validation is always the full post-removal validation split.

| Variant | Train rows | Dropped | CV MAE | CV MSE | CV RMSE | CV R2 | Val MAE | Val MSE | Val RMSE | Val R2 |
|-|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| No cap | 35,329 | 0 | 18.9085 +/- 0.2294 | 630.2059 +/- 26.0333 | 25.0987 +/- 0.5113 | 0.5963 +/- 0.0100 | 18.6155 | 616.0955 | 24.8213 | 0.6025 |
| Cap 350 | 35,326 | 3 | 18.8905 +/- 0.1215 | 623.5295 +/- 10.7400 | 24.9696 +/- 0.2162 | 0.5984 +/- 0.0053 | 18.6130 | 616.0654 | 24.8207 | 0.6025 |
| Cap 300 | 35,300 | 29 | 18.8382 +/- 0.1474 | 617.6294 +/- 7.3012 | 24.8517 +/- 0.1469 | 0.5943 +/- 0.0100 | 18.6176 | 616.3251 | 24.8259 | 0.6023 |

### Selection

**Selected variant: no cap.**

The 350 cap changes validation RMSE by only about `$0.0006` and validation MAE by about `$0.0025`, with unchanged validation R2. That gap is far below the CV fold standard deviation and is not evidence of a real improvement beyond noise. The 300 cap slightly worsens validation RMSE and MAE and lowers CV R2. Therefore the primary model keeps all high-ADR training rows.

## 6. Final Locked Test Evaluation

The test set was evaluated **once**, after selecting the no-cap variant. No test result was used for removal, cap, or model selection.

| Metric | Test value |
|-|:-:|
| MAE | 18.8313 |
| MSE | 613.1626 |
| RMSE | 24.7621 |
| R2 | 0.6063 |
| Test rows | 7,571 |

**Historical note:** these test metrics are from the earlier **52-feature** matrix and are not B+D results. They were not rerun for the current 57-feature matrix; no B+D test evaluation has been performed.

Outputs:

- `outputs/regression/Milestone 2/adr_cap_experiment.csv`
- `outputs/regression/Milestone 2/adr_cap_final_test_metrics.csv`
- `outputs/regression/Milestone 2/adr_cap_final_test_predictions.csv`
- `outputs/regression/Milestone 2/baseline_cv_metrics.csv`
- `outputs/regression/Milestone 2/baseline_validation_metrics.csv`

## 7. Leakage Note

The low-ADR cutoff (the IQR lower fence) was computed on the full dataset during EDA. This is a minor documented limitation. It is applied as a fixed label-cleaning filter equally to train, validation, and test and does not feed any model parameter or model-selection decision.

The 350 and 300 caps are applied to the training set only and selected using validation and training CV. The test set is evaluated once after selection.

## 8. Downstream Impact

Because the split and feature count changed, the teammate's **Random Forest** and **Random Forest PCA** results, plus comparison outputs, must be rerun on the current 57-feature Milestone 2 data before being reported as current. The baseline Linear Regression, Linear Regression PCA, and XGBoost/tuning results have been rerun on the current B+D matrix; the ADR cap experiment above remains the earlier 52-feature comparison.

Reproduce the current baseline and experiment:

```powershell
.\.venv1\Scripts\python.exe src/Preprocessing/Regression/Regression_M2.py
.\.venv1\Scripts\python.exe -c "from src.regression.baseline_M2 import run_baseline_cv, run_validation_report; run_baseline_cv('all'); run_validation_report('all')"
.\.venv1\Scripts\python.exe -c "from src.regression.baseline_M2 import run_adr_cap_experiment; run_adr_cap_experiment()"
.\.venv1\Scripts\python.exe -c "from src.regression.baseline_M2 import run_final_test_evaluation; run_final_test_evaluation(adr_cap=None)"
```
