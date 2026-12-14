# Milestone 2 ADR feature engineering

## Scope

Additive row-wise feature engineering for the Milestone 2 ADR regression task. Existing preprocessing, splitting, one-hot encoding, country grouping, Agent/Company handling, and the low-ADR filter were left unchanged. No ADR cap was used.

- Cleaned rows: 50,473
- Split: 35,329 train / 7,573 validation / 7,571 test
- Base predictors: 52, including `MarketSegment_Undefined`, which appeared after the 90-row low-ADR removal changed the split
- Active engineered predictors: 5 (`arrival_dow`, `arrival_dayofyear`, `arrival_is_weekend`, `booking_month`, `booking_dow`)
- Active predictors: **57**
- Split CSV columns including `ADR`: **58**
- Cleaned CSV columns including `ADR`: **30**
- Active feature groups: **B+D**
- Feature groups are switchable with `M2_FEATURE_GROUPS` (comma-separated); the default is now B+D
- Test split was not read or evaluated during feature selection

## Feature groups

All formulas are row-wise and use no fitted statistics. Engineered columns are computed before the split and then standardized by the same train-fitted `StandardScaler` used for the existing numeric columns. The existing scaler applies to every numeric column, including binary flags such as `HasAgent` and `HasCompany`, so the active B+D columns are scaled. The previous post-scaling raw restoration was removed.

| Group | Columns | Definition | Active |
|---|---|---|---|
| A | `total_guests` | `Adults + Children + Babies` | No |
| A | `total_nights` | `StaysInWeekendNights + StaysInWeekNights` | No |
| A | `weekend_night_share` | `StaysInWeekendNights / total_nights`, set to `0` when `total_nights == 0` | No |
| A | `has_children` | `1` when `Children + Babies > 0`, otherwise `0` | No |
| B | `arrival_dow` | Arrival day of week, Monday=0 through Sunday=6 | Yes |
| B | `arrival_dayofyear` | Arrival day of year | Yes |
| B | `arrival_is_weekend` | `1` when arrival day is Saturday or Sunday | Yes |
| C | `departure_dow` | Departure day of week after adding `total_nights` | No |
| C | `departure_dayofyear` | Departure day of year | No |
| C | `stay_spans_weekend` | `1` when any stay night is Saturday or Sunday | No |
| D | `booking_month` | Month of `arrival_date - LeadTime` | Yes |
| D | `booking_dow` | Day of week of `arrival_date - LeadTime` | Yes |

Groups A and C remain available behind `M2_FEATURE_GROUPS`; they are not in the active matrix.

## Selection protocol

Selection used **validation and train CV only**. The test split was never loaded.

### Stage 1: single 5-fold ablation

- XGBoost: default untuned, `random_state=42`, `n_jobs=-1`, `tree_method="hist"`.
- Random Forest: default untuned, `random_state=42`, `n_jobs=-1`.
- CV: `KFold(n_splits=5, shuffle=True, random_state=42)` on train.
- Validation: fit once on train, score the fixed validation set.
- 7 variants across 2 models were compared.

### Stage 2: repeated-CV confirmation

`src/regression/feature_set_confirmation_M2.py` compared only baseline (52), B+D (57), and A+B+D (61).

- Train-only repeated CV: 5 folds x 3 repeats with seeds 42, 43, 44.
- The 15 fold assignments were identical across all variants and both models.
- Each variant/model was also fit once on train and scored on the fixed validation set.
- No test access.

## XGBoost 5-fold ablation

| Feature set | Features | CV RMSE mean | Validation MAE | Validation RMSE | Validation R² |
|---|---:|---:|---:|---:|---:|
| Baseline | 52 | 17.14135 | 10.86847 | 16.36626 | 0.82718 |
| A | 56 | 17.10358 | 10.88823 | 16.50802 | 0.82417 |
| A+B | 59 | 16.95424 | 10.77014 | 16.35485 | 0.82742 |
| A+B+C | 62 | 16.89177 | 10.91309 | 16.39450 | 0.82658 |
| A+B+C+D | 64 | 16.86186 | 10.67871 | 16.20606 | 0.83054 |
| A+B+D | 61 | 16.99892 | 10.72088 | 16.18819 | 0.83092 |
| B+D | 57 | 16.94636 | 10.75066 | 16.38864 | 0.82670 |

XGBoost favored A+B+D on validation RMSE, while A+B and B+D were more consistent on CV. Random Forest later rejected A+B+D.

## Random Forest 5-fold ablation

| Feature set | Features | CV RMSE mean | Validation RMSE |
|---|---:|---:|---:|
| Baseline | 52 | 17.0621 | 16.7721 |
| A | 56 | 17.2846 | 16.9281 |
| A+B | 59 | 17.1643 | 16.7574 |
| A+B+C | 62 | 17.1124 | 16.7336 |
| A+B+C+D | 64 | 17.1234 | 16.7991 |
| A+B+D | 61 | 17.1493 | 16.8208 |
| B+D | 57 | 16.9589 | 16.5982 |

Random Forest did **not** support A+B+D:

- A+B+D CV delta vs baseline: `-0.0872`, only `1/5` folds.
- B+D CV delta vs baseline: `+0.1033`, `5/5` folds.
- A+B CV delta vs baseline: `-0.1022`, only `1/5` folds; it was worse than baseline in `4/5` folds.
- B+D beat A+B on CV by `0.2054` RMSE, standard error `0.0594`, `5/5` folds.

## Repeated-CV confirmation

| Model | Feature set | Features | CV RMSE mean | CV RMSE std | Val MAE | Val MSE | Val RMSE | Val R² | Training time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | Baseline | 52 | 17.07943 | 0.51684 | 10.19707 | 281.30475 | 16.77214 | 0.81850 | 22.55 |
| Random Forest | B+D | 57 | 16.94351 | 0.53859 | 10.08383 | 275.50140 | 16.59823 | 0.82224 | 28.12 |
| Random Forest | A+B+D | 61 | 17.13317 | 0.49915 | 10.09225 | 282.93909 | 16.82079 | 0.81744 | 29.25 |
| XGBoost | Baseline | 52 | 17.16635 | 0.49938 | 10.86847 | 267.85453 | 16.36626 | 0.82718 | 2.43 |
| XGBoost | B+D | 57 | 16.94551 | 0.49353 | 10.75066 | 268.58757 | 16.38864 | 0.82670 | 2.38 |
| XGBoost | A+B+D | 61 | 16.97758 | 0.46826 | 10.72088 | 262.05750 | 16.18819 | 0.83092 | 2.58 |

### B+D paired CV RMSE deltas

Positive means B+D is better. Standard errors are over the 15 folds; repeats are correlated, so per-repeat means are also shown.

| Model | Comparison | Mean delta | SE | Folds won | Repeat 42 | Repeat 43 | Repeat 44 | Val RMSE minus baseline |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | B+D vs baseline | +0.13592 | 0.02388 | 15/15 | +0.10327 | +0.10957 | +0.19491 | -0.17391 |
| Random Forest | B+D vs A+B+D | +0.18966 | 0.03740 | 14/15 | +0.19043 | +0.19647 | +0.18207 |  |
| XGBoost | B+D vs baseline | +0.22085 | 0.02484 | 14/15 | +0.19498 | +0.22627 | +0.24129 | +0.02238 |
| XGBoost | B+D vs A+B+D | +0.03208 | 0.03298 | 9/15 | +0.05256 | -0.01474 | +0.05842 |  |

## Decision

The pre-declared rule required, for both models:

1. B+D CV delta vs baseline > 0.
2. B+D CV delta vs A+B+D > 0.
3. B+D validation RMSE no more than `0.10` worse than baseline.

All conditions passed:

- Random Forest: conditions 1, 2, and 3 passed.
- XGBoost: conditions 1, 2, and 3 passed.
- The worst validation penalty was XGBoost B+D at `+0.02238` RMSE, below `0.10`.

**Selected set: B+D.**

### Honest selection caveats

- **A+B was the pre-declared fallback.** The Random Forest check showed A+B was worse than baseline in 4/5 folds. The fallback was therefore not supported by the cross-model evidence.
- **B+D required a post-hoc deviation** from the pre-declared A+B fallback. This deviation is documented rather than hidden.
- **B+D is the only set consistent across both models.** It improves CV over baseline in both Random Forest and XGBoost and is smaller than A+B and A+B+D.
- **The gains are small.** Random Forest CV RMSE improves by about `0.6%` (`0.1033 / 17.0621`). XGBoost validation RMSE is essentially flat and slightly worse (`+0.02238`), while its CV improves.
- **Winner's-curse caveat:** 7 variants were compared across 2 models, so the best-looking result is partly selected on validation/CV noise. B+D is chosen for cross-model consistency, not because it dominates every metric.
- **A+B+D is not the selected set.** It had the best XGBoost validation RMSE but failed the Random Forest consistency check.

## Current XGBoost before/after (B+D)

Before = original 52-feature matrix. After = selected B+D matrix with 57 predictors. For error metrics, negative change is an improvement; for R², positive change is an improvement.

| Evaluation | Metric | Before (52) | After (B+D, 57) | Change |
|---|---|---:|---:|---:|
| 5-fold CV | MAE | 11.38302 | 11.22763 | -0.15539 |
| 5-fold CV | MSE | 294.34797 | 287.67131 | -6.67666 |
| 5-fold CV | RMSE | 17.14135 | 16.94636 | -0.19498 |
| 5-fold CV | R² | 0.81163 | 0.81590 | +0.00427 |
| Validation | MAE | 10.86847 | 10.75066 | -0.11781 |
| Validation | MSE | 267.85453 | 268.58757 | +0.73304 |
| Validation | RMSE | 16.36626 | 16.38864 | +0.02238 |
| Validation | R² | 0.82718 | 0.82670 | -0.00047 |

Validation-only sanity check on the regenerated B+D split: default XGBoost reproduced the confirmation-script validation RMSE of `16.38864` to within `0.000002`, far below the `0.01` stop threshold.

## Current Linear Regression baseline (57 features)

Untuned OLS, no ADR cap, validation and 5-fold CV only. No test evaluation.

| Feature matrix | Features | Val MAE | Val MSE | Val RMSE | Val R² | 5-fold CV RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Original | 52 | 18.6155 | 616.0955 | 24.8213 | 0.6025 | 25.0987 |
| Previous A+B+D | 61 | 18.1188 | 593.5993 | 24.3639 | 0.6170 | 24.6894 |
| **Current B+D** | **57** | **18.1256** | **594.5723** | **24.3839** | **0.6164** | **24.7131** |

B+D is close to the 61-feature A+B+D result and better than the 52-feature baseline. The small loss versus A+B+D on linear regression was accepted because B+D is the cross-model Random Forest/XGBoost choice.

## Current tuned models (B+D)

All tuning used 5-fold train CV and validation only; the test split was not evaluated. Full tables and PCA results are in `reports/regression_baselines_B+D_M2.md`.

| Model | Configuration | CV RMSE | Val MAE | Val RMSE | Val R2 |
|---|---|---:|---:|---:|---:|
| Linear Regression | OLS baseline | 24.7131 +/- 0.5335 | 18.1256 | 24.3839 | 0.6164 |
| Ridge | `alpha=0.001` | 24.7131 +/- 0.5334 | 18.1257 | 24.3839 | 0.6164 |
| Lasso | `alpha=0.01` | 25.0289 +/- 0.5164 | 18.5209 | 24.7164 | 0.6058 |
| ElasticNet | `alpha=0.01, l1_ratio=0.9` | 25.0993 +/- 0.5159 | 18.5859 | 24.8099 | 0.6029 |
| XGBoost | Untuned baseline | 16.9464 +/- 0.7015 | 10.7507 | 16.3886 | 0.8267 |
| XGBoost | Optuna tuned (60 trials) | 15.8439 +/- 0.6824 | 9.7782 | 15.5143 | 0.8447 |

Ridge is the best tuned linear model but is effectively identical to OLS. XGBoost tuning improves validation RMSE by `0.8743` and validation R2 by `0.0180`. PCA remains a Linear Regression baseline check only and is worse than no PCA at every variance target; Random Forest PCA is the teammate's work and was not run.

## Stale A+B+D locked-test checkpoint

The earlier XGBoost locked-test outputs were produced for A+B+D **before** the engineered-column scaling change. They are a historical checkpoint only. They were not rerun, not used for the B+D decision, and must not be deleted.

| Split | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| Train (A+B+D, pre-scaling) | 9.21660 | 178.28840 | 13.35247 | 0.88577 |
| Validation (A+B+D, pre-scaling) | 10.72191 | 262.10614 | 16.18969 | 0.83089 |
| Test (A+B+D, pre-scaling) | 10.99575 | 270.88925 | 16.45871 | 0.82607 |

Stale output files:

- `outputs/regression/Milestone 2/xgboost_feature_selected_test_metrics.csv`
- `outputs/regression/Milestone 2/xgboost_feature_selected_test_predictions.csv`
- `outputs/regression/Milestone 2/xgboost_feature_selected_test_importances.csv`

## Leakage note

- The test split was not read during feature selection or confirmation.
- The switch from A+B+D to B+D was driven by validation and train CV only, not by test.
- The earlier locked-test numbers are stale A+B+D checkpoints and are not evidence for B+D.
- The test split will be evaluated only after a separate explicit decision.

## Teammate note

The active matrix is now **57 predictors**: 52 base predictors (including `MarketSegment_Undefined`) + 5 engineered B+D columns. Split CSVs have **58 columns including `ADR`**; cleaned data has **30 columns**.

After pulling, rerun Random Forest and Random Forest PCA results. The baseline Linear Regression PCA is current. Preprocessor artifacts are Git-ignored. Regenerate them from the repository root with:

```powershell
python src/Preprocessing/Regression/Regression_M2.py
```

The current model results for 61 features are stale. Do not mix them with the 57-feature data.

## Outputs

- `outputs/regression/Milestone 2/xgboost_feature_group_ablation.csv`
- `outputs/regression/Milestone 2/xgboost_feature_group_ablation_folds.csv`
- `outputs/regression/Milestone 2/feature_set_confirmation.csv`
- `outputs/regression/Milestone 2/feature_set_confirmation_folds.csv`
- `outputs/regression/Milestone 2/baseline_cv_metrics.csv`
- `outputs/regression/Milestone 2/baseline_validation_metrics.csv`
- `outputs/regression/Milestone 2/linear_regression_predictions_val.csv`
- `outputs/regression/Milestone 2/linear_regression_coefficients.csv`
- `outputs/regression/Milestone 2/linear_regression_residuals.png`
- Stale A+B+D locked-test files listed above
