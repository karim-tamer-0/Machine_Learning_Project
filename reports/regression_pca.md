# Regression PCA on the Final B+D Feature Set

Generated: 2026-12-15  
Scope: Milestone 2 regression, final B+D matrix  
Evaluation: 5-fold train CV and validation only. The test split was not loaded.

## Data and Method

- Active feature set: B+D, 57 predictors, 35,329 train rows and 7,573 validation rows.
- Model: `LinearRegression` by default. The module also accepts any scikit-learn regressor.
- Seed: `42` from `config.yaml`.
- The B+D matrix is already fitted/standardised by the regression preprocessing, so PCA is applied directly to it. There is no second `StandardScaler` and no `VarianceThreshold`.
- PCA is fitted inside a scikit-learn `Pipeline`: every CV fold fits PCA on its own training portion only, and the validation comparison fits PCA on the full training split only. The projection/loadings PCA used for reporting is fitted after the CV loop, also on the training split.
- The test split is never read.

## Explained Variance and Component Counts

| Cumulative variance target | Components | Actual cumulative variance |
|---|---:|---:|
| 80% | 14 | 0.8192 |
| 85% | 16 | 0.8666 |
| 90% | 18 | 0.9013 |
| 95% | 23 | 0.9512 |
| 99% | 33 | 0.9909 |

The 95% target is used as the reference PCA representation because it is the smallest count that retains at least 95% of training variance. The 80/85/90/99% targets are sensitivity checks. Fixed 2- and 3-component runs are included as low-dimensional visualization baselines.

## PCA vs. No-PCA Performance

| Representation | Components | CV RMSE | CV R2 | Val MAE | Val MSE | Val RMSE | Val R2 | Delta Val RMSE | Delta Val R2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No PCA | 57 | 24.7131 +/- 0.5335 | 0.6086 | 18.1256 | 594.5723 | 24.3839 | 0.6164 | 0.0000 | 0.0000 |
| PCA 80% variance | 14 | 32.3616 +/- 0.3833 | 0.3289 | 24.5314 | 1007.4453 | 31.7403 | 0.3500 | +7.3564 | -0.2664 |
| PCA 85% variance | 16 | 30.6761 +/- 0.4193 | 0.3969 | 23.2196 | 920.1433 | 30.3339 | 0.4063 | +5.9500 | -0.2101 |
| PCA 90% variance | 18 | 30.5927 +/- 0.4158 | 0.4002 | 23.1020 | 913.9949 | 30.2323 | 0.4103 | +5.8484 | -0.2061 |
| PCA 95% variance | 23 | 30.1278 +/- 0.4021 | 0.4183 | 22.6362 | 886.6227 | 29.7762 | 0.4279 | +5.3923 | -0.1885 |
| PCA 99% variance | 33 | 27.7165 +/- 0.5303 | 0.5077 | 20.3956 | 761.1661 | 27.5892 | 0.5089 | +3.2053 | -0.1075 |
| PCA 2 components | 2 | 38.6431 +/- 0.5263 | 0.0431 | 29.5202 | 1476.6989 | 38.4278 | 0.0472 | +14.0439 | -0.5692 |
| PCA 3 components | 3 | 38.5909 +/- 0.5266 | 0.0457 | 29.4674 | 1472.2236 | 38.3696 | 0.0501 | +13.9857 | -0.5663 |

No PCA is best on both CV and validation. The 99% representation is the least damaging PCA variant, but it still loses `3.2053` validation RMSE and `0.1075` validation R2. The 95% reference loses `5.3923` RMSE and `0.1885` R2. PCA is not recommended as the primary representation for this milestone; the projections are useful for visualization and structure checks.

## Loading Interpretation

| Component | Variance explained | Dominant features | Reading |
|---|---:|---|---|
| PC1 | 14.69% | `ArrivalDateWeekNumber` +0.515, `arrival_dayofyear` +0.514, `ArrivalDateMonth` +0.512, `ArrivalDateYear` -0.332, `booking_month` +0.285 | Calendar/seasonality axis. Bookings at similar points of the year project together; the year contrast separates earlier and later data. |
| PC2 | 12.27% | `HasCompany` +0.447, `HasAgent` -0.416, `IsRepeatedGuest` +0.413, `PreviousBookingsNotCanceled` +0.341, `Adults` -0.258, `PreviousCancellations` +0.227 | Agent/company and repeat-guest axis. It contrasts company/agent bookings and prior-booking history against larger party size. |
| PC3 | 8.66% | `arrival_is_weekend` +0.615, `arrival_dow` +0.578, `StaysInWeekendNights` +0.398 | Weekend/arrival-timing axis. It separates weekend arrivals and weekend-heavy stays from weekday stays. |

The ADR-quartile summary shows the same pattern in PC2: Q1 has mean PC2 `+0.756`, Q2 `+0.018`, Q3 `-0.233`, and Q4 `-0.421`. Higher-ADR bookings therefore sit toward the agent/company/history end of PC2, while lower-ADR bookings sit toward the larger-party end.

## Leakage Note

The PCA transformer is a pipeline step, not a precomputed train matrix. During cross-validation, scikit-learn clones the pipeline and fits PCA on each fold’s training rows before transforming that fold’s validation rows. The final validation score refits PCA on the full training split only. The projection/loadings PCA is fitted after cross-validation and is used for reporting only. The test split is never opened.

## Outputs

All PCA outputs now live in one location, `outputs/regression/pca/`, and include the model name:

- `linear_regression_pca_explained_variance.csv`
- `linear_regression_pca_explained_variance.png`
- `linear_regression_pca_component_loadings.csv`
- `linear_regression_pca_top_loadings.csv`
- `linear_regression_pca_validation_projections.csv`
- `linear_regression_pca_adr_quartile_summary.csv`
- `linear_regression_pca_model_comparison.csv`
- `linear_regression_pca_loadings_pc1_pc2.png`
- `linear_regression_pca_2d_adr.png`
- `linear_regression_pca_3d_adr.png`
- `linear_regression_pca_2d_adr_quartiles.png`
