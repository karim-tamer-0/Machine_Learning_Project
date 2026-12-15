# Regression Baselines and Tuned Models on the Final B+D Feature Set

Generated: 2026-12-14; PCA section regenerated 2026-12-15; Random Forest & unified comparison/test updated 2026-12-16
Scope: Milestone 2 regression, final B+D matrix  
Evaluation: 5-fold train CV and validation for model selection, followed by one final evaluation of the selected model on the locked 7,571-row B+D test split.

## Data and Setup

- Final active feature set: B+D.
- Predictors: 57; split CSV columns: 58 including `ADR`.
- Rows: 35,329 train; 7,573 validation; 7,571 test (locked until final post-selection evaluation).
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

The baseline Linear Regression PCA is implemented in `src/regression/pca_regression.py` and fitted inside a scikit-learn `Pipeline`, so each CV fold refits PCA on its own training portion. The validation fit uses the training split only; the separate projection/loadings PCA is fitted after CV for reporting. There is no second `StandardScaler` and no `VarianceThreshold`, because the B+D matrix is already scaled. The test split was not loaded. This section covers Linear Regression only; Random Forest PCA is Hamzah's separate work. Full details are in `reports/regression_pca.md`.

| Cumulative variance target | Components | Actual cumulative variance |
|---|---:|---:|
| 80% | 14 | 0.8192 |
| 85% | 16 | 0.8666 |
| 90% | 18 | 0.9013 |
| 95% | 23 | 0.9512 |
| 99% | 33 | 0.9909 |

Chosen count: **23 components at the 95% target** (the smallest count reaching 95%). The other variance targets and the fixed 2/3-component runs are sensitivity and visualization checks.

| Representation | Components | CV RMSE | CV R2 | Val MAE | Val MSE | Val RMSE | Val R2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| No PCA (Linear Regression) | 57 | 24.7131 +/- 0.5335 | 0.6086 | 18.1256 | 594.5723 | 24.3839 | 0.6164 |
| PCA 80% variance | 14 | 32.3616 +/- 0.3833 | 0.3289 | 24.5314 | 1007.4453 | 31.7403 | 0.3500 |
| PCA 85% variance | 16 | 30.6761 +/- 0.4193 | 0.3969 | 23.2196 | 920.1433 | 30.3339 | 0.4063 |
| PCA 90% variance | 18 | 30.5927 +/- 0.4158 | 0.4002 | 23.1020 | 913.9949 | 30.2323 | 0.4103 |
| PCA 95% variance | 23 | 30.1278 +/- 0.4021 | 0.4183 | 22.6362 | 886.6227 | 29.7762 | 0.4279 |
| PCA 99% variance | 33 | 27.7165 +/- 0.5303 | 0.5077 | 20.3956 | 761.1661 | 27.5892 | 0.5089 |
| PCA 2 components | 2 | 38.6431 +/- 0.5263 | 0.0431 | 29.5202 | 1476.6989 | 38.4278 | 0.0472 |
| PCA 3 components | 3 | 38.5909 +/- 0.5266 | 0.0457 | 29.4674 | 1472.2236 | 38.3696 | 0.0501 |

PCA is substantially worse than no PCA at every variance target. The 99% representation loses `3.2053` validation RMSE and `0.1075` validation R2; the 95% reference loses `5.3923` RMSE and `0.1885` R2. PCA is not recommended as the primary representation for this milestone.

## Random Forest Baseline, Tuning, and Separate RF-PCA

Random Forest (`src/regression/random_forest.py`, `random_forest_tuning.py`, `random_forest_pca.py`) was refreshed on the 57-feature B+D splits using `RandomizedSearchCV` (`n_iter=15`, 5-fold train CV, seed 42, metric: RMSE).

| Configuration | Best parameters | CV MAE | CV RMSE | CV R2 | Val MAE | Val MSE | Val RMSE | Val R2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Untuned baseline | library defaults | 10.5428 +/- 0.2539 | 16.9590 +/- 0.7496 | 0.8156 +/- 0.0123 | 10.0838 | 275.5014 | 16.5982 | 0.8222 |
| RandomizedSearchCV tuned | `n_estimators=157, max_depth=37, max_features=0.5, min_samples_leaf=2, min_samples_split=2` | 10.4008 +/- 0.2544 | 16.5378 +/- 0.7700 | 0.8246 +/- 0.0128 | 9.9565 | 263.5299 | 16.2336 | 0.8300 |

Separate Random Forest PCA comparison (`random_forest_pca.py`, train-fitted `VarianceThreshold -> StandardScaler -> PCA -> RandomForestRegressor`):

| Representation | Components | Retained variance | Untuned Val RMSE | Untuned Val R2 | Tuned Val RMSE | Tuned Val R2 |
|---|---:|---:|---:|---:|---:|---:|
| Original features | 57 | 1.0000 | 16.5982 | 0.8222 | 16.2336 | 0.8300 |
| PCA 99% variance | 47 | 0.9904 | 20.2758 | 0.7347 | 20.0431 | 0.7408 |
| PCA 95% variance | 42 | 0.9581 | 20.7533 | 0.7221 | 20.4900 | 0.7291 |
| PCA 90% variance | 37 | 0.9076 | 21.8637 | 0.6916 | 21.7024 | 0.6961 |
| PCA 80% variance | 31 | 0.8157 | 22.2948 | 0.6793 | 22.0010 | 0.6877 |

Full 57-feature inputs strongly outperform rotated PCA axes for axis-aligned tree splits across both untuned and tuned Random Forests.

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

## Unified Model Comparison, Selection, and Locked Test Evaluation

`python main.py compare --task regression` (`src/regression/comparison.py`) ranked all 8 baseline and tuned configurations on the 57-feature B+D splits strictly by 5-fold training CV RMSE (with 1-SD tie-breaking on validation RMSE, then fit time):

| CV Rank | Model | Family | Config | CV RMSE | CV R2 | Val MAE | Val RMSE | Val R2 | Selected |
|---:|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | `xgboost` | Gradient Boosting | tuned | 15.8439 +/- 0.6824 | 0.8390 | 9.7782 | 15.5143 | 0.8447 | Yes |
| 2 | `random_forest` | Bagging Ensemble | tuned | 16.5378 +/- 0.7700 | 0.8246 | 9.9565 | 16.2336 | 0.8300 | No |
| 3 | `xgboost` | Gradient Boosting | baseline | 16.9464 +/- 0.7015 | 0.8159 | 10.7507 | 16.3886 | 0.8267 | No |
| 4 | `random_forest` | Bagging Ensemble | baseline | 16.9590 +/- 0.7496 | 0.8156 | 10.0838 | 16.5982 | 0.8222 | No |
| 5 | `linear_regression` | Linear | baseline | 24.7131 +/- 0.5335 | 0.6086 | 18.1256 | 24.3839 | 0.6164 | No |
| 6 | `ridge` | Linear (L2) | tuned | 24.7131 +/- 0.5334 | 0.6086 | 18.1257 | 24.3839 | 0.6164 | No |
| 7 | `lasso` | Linear (L1) | tuned | 25.0289 +/- 0.5164 | 0.5985 | 18.5209 | 24.7164 | 0.6058 | No |
| 8 | `elasticnet` | Linear (L1+L2) | tuned | 25.0993 +/- 0.5159 | 0.5963 | 18.5859 | 24.8099 | 0.6029 | No |

No other configuration falls within 1 CV standard deviation (`15.8439 + 0.6824 = 16.5263`) of Optuna-tuned XGBoost (`random_forest (tuned)` is `16.5378`), so **Optuna-tuned XGBoost** wins outright. Evaluated once on the locked 7,571-row B+D test split (`test_regression.csv`):

| Deployed Model | Test Rows | Features | Test MAE | Test MSE | Test RMSE | Test R2 |
|---|---:|---:|---:|---:|---:|---:|
| Optuna-tuned XGBoost | 7,571 | 57 | 10.0965 | 240.4545 | 15.5066 | 0.8456 |

## Outputs

- `outputs/regression/pca/linear_regression_pca_explained_variance.csv`
- `outputs/regression/pca/linear_regression_pca_explained_variance.png`
- `outputs/regression/pca/linear_regression_pca_model_comparison.csv`
- `outputs/regression/pca/linear_regression_pca_top_loadings.csv`
- `outputs/regression/pca/linear_regression_pca_2d_adr.png`
- `outputs/regression/Milestone 2/random_forest_baseline_{cv_metrics,validation_metrics,predictions_val,feature_importances}.csv` and `random_forest_baseline_diagnostics.png`
- `outputs/regression/Milestone 2/random_forest_{baseline_vs_tuned,tuning_cv_results}.csv` and `random_forest_tuning_best.json`
- `outputs/regression/Milestone 2/random_forest_pca_comparison.{csv,png}`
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
- `outputs/regression/Milestone 2/comparison/{model_comparison.csv,model_comparison.png,selection.json,final_test_metrics.csv,final_test_predictions.csv,final_test_diagnostics.png}`
- `artifacts/regression_{ridge,lasso,elasticnet,random_forest,xgboost}_tuned.joblib` and `artifacts/regression_selected_model.joblib` (Git-ignored; each trained on the 57 B+D features)

## Inference Check

`python main.py predict --task regression` loads the saved 57-feature B+D preprocessor (`artifacts/regression_preprocessor.joblib`) and deployed model (`artifacts/regression_selected_model.joblib`) and produces a finite ADR prediction (`~$134.21–$134.98` across minor CPU/XGBoost hist builds) on the built-in raw sample booking without retraining.

## Notes

- All baseline, tuned, PCA, comparison, and locked-test outputs under `outputs/regression/Milestone 2/` and `outputs/regression/pca/` now reflect the final 57-feature B+D split (50,473 cleaned rows: 35,329 train / 7,573 validation / 7,571 test).
- The baseline Linear Regression PCA is implemented in `src/regression/pca_regression.py` (PCA applied directly to the pre-scaled B+D matrix); Random Forest PCA is implemented separately in `src/regression/random_forest_pca.py`. No XGBoost PCA results are produced or reported.
