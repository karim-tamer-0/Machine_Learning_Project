# Regression Baselines and Tuned Models on the Final B+D Feature Set

Generated: 2026-12-14  
Scope: Milestone 2 regression, final B+D matrix  
Evaluation: 5-fold train CV and validation only. The test split was not evaluated.

## Data and Setup

- Final active feature set: B+D.
- Predictors: 57; split CSV columns: 58 including `ADR`.
- Rows: 35,329 train; 7,573 validation; 7,571 test (shape only).
- Active engineered columns: `arrival_dow`, `arrival_dayofyear`, `arrival_is_weekend`, `booking_month`, `booking_dow`.
- Preprocessor artifact stores the 57 feature names in the same order as the split files.
- Seed: 42. All CV uses 5 shuffled folds.
- Input matrix is already the train-fitted scaled B+D matrix; PCA is applied without a second scaling step.

## Linear Regression Baseline

| Representation | CV RMSE | CV R2 | Val MAE | Val MSE | Val RMSE | Val R2 |
|---|---:|---:|---:|---:|---:|---:|
| No PCA, 57 features | 24.7131 +/- 0.5335 | 0.6086 | 18.1256 | 594.5723 | 24.3839 | 0.6164 |

The existing B+D outputs matched the expected values, so Linear Regression was not rerun.

## Tuned Linear Models

Tuning used `GridSearchCV` with the same five shuffled train folds. The validation split was scored once after tuning, and the test split was never loaded. Ridge searched 13 alphas from `1e-3` to `1e3`; Lasso searched 9 alphas from `1e-2` to `1`; ElasticNet searched 5 alphas and `l1_ratio` in `{0.1, 0.5, 0.9}`.

| Configuration | Best parameters | CV RMSE | Val MAE | Val RMSE | Val R2 | Val RMSE vs OLS |
|---|---|---:|---:|---:|---:|---:|
| OLS baseline | none | 24.7131 +/- 0.5335 | 18.1256 | 24.3839 | 0.6164 | 0 |
| Ridge | `alpha=0.001` | 24.7131 +/- 0.5334 | 18.1257 | 24.3839 | 0.6164 | +0.000004 |
| Lasso | `alpha=0.01` | 25.0289 +/- 0.5164 | 18.5209 | 24.7164 | 0.6058 | +0.3325 |
| ElasticNet | `alpha=0.01, l1_ratio=0.9` | 25.0993 +/- 0.5159 | 18.5859 | 24.8099 | 0.6029 | +0.4260 |

Ridge is the best tuned linear configuration, but it is effectively identical to OLS: the selected penalty (`alpha=0.001`) is too small to change the fit. Lasso and ElasticNet both reduce training variance by zeroing 6 and 7 of the 57 features, respectively, but they lose validation accuracy. The Lasso grid also emitted `ConvergenceWarning` for some low-alpha candidates, and its best alpha sits at the lower search bound, so its result should be read as an upper bound rather than a stable improvement. No regularized linear model beats the OLS baseline on validation RMSE.

## PCA Experiments

PCA was fitted on the training split only inside a scikit-learn `Pipeline`, so each CV fold refits PCA on its own training portion. The explained-variance curve was fitted once on the full training split for the component-count decision.

| Cumulative variance target | Components | Actual cumulative variance |
|---|---:|---:|
| 90% | 18 | 0.9013 |
| 95% | 23 | 0.9512 |
| 99% | 33 | 0.9909 |

Chosen count: **23 components at the 95% target** (the smallest count reaching 95%). The 90% and 99% counts are retained as sensitivity checks.

| Representation | Components | CV RMSE | CV R2 | Val MAE | Val MSE | Val RMSE | Val R2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| No PCA (Linear Regression) | 57 | 24.7131 +/- 0.5335 | 0.6086 | 18.1256 | 594.5723 | 24.3839 | 0.6164 |
| PCA 90% variance | 18 | 30.5927 +/- 0.4158 | 0.4002 | 23.1020 | 913.9949 | 30.2323 | 0.4103 |
| PCA 95% variance | 23 | 30.1278 +/- 0.4021 | 0.4183 | 22.6362 | 886.6227 | 29.7762 | 0.4279 |
| PCA 99% variance | 33 | 27.7165 +/- 0.5303 | 0.5077 | 20.3956 | 761.1661 | 27.5892 | 0.5089 |

PCA is substantially worse than no PCA at every variance target. Retaining 23 components loses about 5.4 validation RMSE and 0.19 validation R2 versus the full feature set. PCA is not recommended as the primary representation for this milestone. PCA here covers the Linear Regression baseline only; Random Forest PCA is the teammate's work and was not run.

## XGBoost Baseline

The existing untuned XGBoost baseline script was run unmodified on the B+D splits.

| Representation | CV MAE | CV MSE | CV RMSE | CV R2 | Val MAE | Val MSE | Val RMSE | Val R2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Untuned XGBoost, 57 features | 11.2276 +/- 0.1796 | 287.6713 +/- 24.4600 | 16.9464 +/- 0.7015 | 0.8159 +/- 0.0114 | 10.7507 | 268.5876 | 16.3886 | 0.8267 |

Validation RMSE matches the repeated-CV confirmation value `16.388642` to within `0.000002`. XGBoost remains much stronger than Linear Regression on both CV and validation.

## Tuned XGBoost

Optuna used Tree-structured Parzen Estimation with seed 42, 5-fold train CV, and 60 trials. The untuned default parameters were enqueued as trial 0 before sampling; that trial reproduced the baseline CV RMSE exactly (`16.946362`) and ranked 54th of 60. The search covered `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_weight`, `reg_alpha`, `reg_lambda`, and `gamma`. Validation was scored once after the search, and the test split was never loaded.

| Configuration | CV RMSE | CV R2 | Val MAE | Val MSE | Val RMSE | Val R2 |
|---|---:|---:|---:|---:|---:|---:|
| Untuned baseline | 16.9464 +/- 0.7015 | 0.8159 | 10.7507 | 268.5876 | 16.3886 | 0.8267 |
| Optuna tuned | 15.8439 +/- 0.6824 | 0.8390 | 9.7782 | 240.6934 | 15.5143 | 0.8447 |

The tuned model improves CV RMSE by `1.1025`, validation RMSE by `0.8743`, validation MAE by `0.9724`, and validation R2 by `0.0180`. Training R2 rises from `0.8859` to `0.9480`, but validation still improves, so the extra capacity is not purely memorization.

Best parameters:

```json
{
  "n_estimators": 474,
  "max_depth": 10,
  "learning_rate": 0.06510136123979839,
  "subsample": 0.7799554447007739,
  "colsample_bytree": 0.5393850936085951,
  "min_child_weight": 8,
  "reg_alpha": 0.9226615671900764,
  "reg_lambda": 4.57736954541794,
  "gamma": 1.7263703739184417
}
```

## XGBoost Feature Importance

### Gain importance, top 15

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | ReservedRoomType_F | 0.217166 |
| 2 | ReservedRoomType_E | 0.103360 |
| 3 | ReservedRoomType_G | 0.076805 |
| 4 | ReservedRoomType_D | 0.068005 |
| 5 | Adults | 0.065175 |
| 6 | Children | 0.063275 |
| 7 | MarketSegment_Offline TA/TO | 0.039851 |
| 8 | Meal_HB | 0.039482 |
| 9 | ArrivalDateYear | 0.036070 |
| 10 | ArrivalDateMonth | 0.027994 |
| 11 | Meal_SC | 0.026742 |
| 12 | HasCompany | 0.022531 |
| 13 | MarketSegment_Online TA | 0.022418 |
| 14 | arrival_dayofyear | 0.019230 |
| 15 | MarketSegment_Direct | 0.018390 |

### Validation permutation importance, top 15

Scoring: negative RMSE, `n_repeats=5`, seed 42. Values are the mean increase in error when the feature is permuted.

| Rank | Feature | Mean importance | Std |
|---:|---|---:|---:|
| 1 | arrival_dayofyear | 10.151472 | 0.173955 |
| 2 | ArrivalDateYear | 9.145969 | 0.140009 |
| 3 | LeadTime | 6.004287 | 0.076604 |
| 4 | ReservedRoomType_F | 5.466684 | 0.132334 |
| 5 | Adults | 3.929789 | 0.114801 |
| 6 | ReservedRoomType_G | 3.097130 | 0.087815 |
| 7 | Meal_HB | 2.701594 | 0.064379 |
| 8 | Children | 2.351304 | 0.053975 |
| 9 | ArrivalDateWeekNumber | 2.311700 | 0.071873 |
| 10 | ReservedRoomType_D | 2.202564 | 0.062324 |
| 11 | MarketSegment_Offline TA/TO | 1.946666 | 0.103613 |
| 12 | ReservedRoomType_E | 1.734854 | 0.058757 |
| 13 | Meal_SC | 1.709484 | 0.063319 |
| 14 | MarketSegment_Online TA | 1.618115 | 0.012244 |
| 15 | ArrivalDateMonth | 0.994417 | 0.018743 |

Gain and permutation importance agree on room type, arrival timing, lead time, party size, meal, and market segment. The engineered `arrival_dayofyear` is the strongest permutation-importance feature, while `ArrivalDateYear` is second; both indicate strong temporal signal.

## Outputs

- `outputs/regression/Milestone 2/pca_bd_explained_variance.csv`
- `outputs/regression/Milestone 2/pca_bd_explained_variance.png`
- `outputs/regression/Milestone 2/pca_bd_linear_regression_metrics.csv`
- `outputs/regression/Milestone 2/{ridge,lasso,elasticnet}_baseline_vs_tuned.csv`
- `outputs/regression/Milestone 2/{ridge,lasso,elasticnet}_tuning_cv_results.csv`
- `outputs/regression/Milestone 2/{ridge,lasso,elasticnet}_tuning_best.json`
- `outputs/regression/Milestone 2/{ridge,lasso,elasticnet}_tuned_coefficients.csv`
- `outputs/regression/Milestone 2/xgboost_baseline_vs_tuned.csv`
- `outputs/regression/Milestone 2/xgboost_tuning_cv_results.csv`
- `outputs/regression/Milestone 2/xgboost_tuning_best.json`
- `outputs/regression/Milestone 2/xgboost_baseline_cv_metrics.csv`
- `outputs/regression/Milestone 2/xgboost_baseline_validation_metrics.csv`
- `outputs/regression/Milestone 2/xgboost_baseline_predictions_val.csv`
- `outputs/regression/Milestone 2/xgboost_baseline_feature_importances.csv`
- `outputs/regression/Milestone 2/xgboost_baseline_feature_importances_top15.csv`
- `outputs/regression/Milestone 2/xgboost_baseline_gain_importance.csv`
- `outputs/regression/Milestone 2/xgboost_baseline_gain_importance_top15.csv`
- `outputs/regression/Milestone 2/xgboost_baseline_permutation_importance.csv`
- `outputs/regression/Milestone 2/xgboost_baseline_permutation_importance_top15.csv`
- `artifacts/regression_{ridge,lasso,elasticnet,xgboost}_tuned.joblib` (Git-ignored; each stores the 57 feature names)

## Inference Check

The saved B+D preprocessor plus `regression_xgboost_tuned.joblib` produced a finite ADR prediction of `$134.98` on the built-in raw sample booking. No retraining occurred during inference.

## Notes

- No test metrics were produced.
- Existing locked-test outputs are from the earlier A+B+D run and were not rerun or deleted.
- The untuned XGBoost rerun overwrote the stale `xgboost_baseline_*` validation/CV outputs with B+D results.
- PCA remains Linear Regression baseline only. No XGBoost PCA results are produced or reported.
- Random Forest and Random Forest PCA remain Hamzah's ownership; their stale 51-feature artifacts/outputs were not rerun or modified.
- Comparison code, the locked-test path, preprocessing, split seed, and the no-cap rule were not modified.
