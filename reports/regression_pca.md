# Regression PCA Baseline: Linear Regression

Generated: 2026-12-15  
Scope: Milestone 2 regression, final B+D matrix  
Evaluation: 5-fold training CV and validation only. The test split was not loaded.

## Data and Method

- Feature set: B+D, 57 predictors, 35,329 training rows and 7,573 validation rows.
- Model: `LinearRegression` only.
- Seed: `42` from `config.yaml`.
- The B+D matrix is already train-fitted and scaled, so PCA is applied directly to it. There is no second `StandardScaler` and no `VarianceThreshold`.
- PCA is a `Pipeline` step: each CV fold fits PCA on its own training rows, and the validation comparison fits PCA on the full training split only.
- The separate projection PCA used for loadings is fitted after CV, also on the training split only.

## Explained Variance

| Cumulative variance target | Components | Actual cumulative variance |
|---|---:|---:|
| 80% | 14 | 0.8192 |
| 85% | 16 | 0.8666 |
| 90% | 18 | 0.9013 |
| 95% | 23 | 0.9512 |
| 99% | 33 | 0.9909 |

The reference PCA representation uses **23 components at the 95% target**, the smallest count that reaches 95% of training variance. The 80/85/90/99% runs are sensitivity checks. Fixed 2- and 3-component runs are low-dimensional checks.

## CV and Validation Metrics

| Representation | Components | CV RMSE | CV R2 | Val MAE | Val MSE | Val RMSE | Val R2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| No PCA | 57 | 24.7131 +/- 0.5335 | 0.6086 | 18.1256 | 594.5723 | 24.3839 | 0.6164 |
| PCA 80% variance | 14 | 32.3616 +/- 0.3833 | 0.3289 | 24.5314 | 1007.4453 | 31.7403 | 0.3500 |
| PCA 85% variance | 16 | 30.6761 +/- 0.4193 | 0.3969 | 23.2196 | 920.1433 | 30.3339 | 0.4063 |
| PCA 90% variance | 18 | 30.5927 +/- 0.4158 | 0.4002 | 23.1020 | 913.9949 | 30.2323 | 0.4103 |
| PCA 95% variance | 23 | 30.1278 +/- 0.4021 | 0.4183 | 22.6362 | 886.6227 | 29.7762 | 0.4279 |
| PCA 99% variance | 33 | 27.7165 +/- 0.5303 | 0.5077 | 20.3956 | 761.1661 | 27.5892 | 0.5089 |
| PCA 2 components | 2 | 38.6431 +/- 0.5263 | 0.0431 | 29.5202 | 1476.6989 | 38.4278 | 0.0472 |
| PCA 3 components | 3 | 38.5909 +/- 0.5266 | 0.0457 | 29.4674 | 1472.2236 | 38.3696 | 0.0501 |

No PCA is best on both CV and validation. The 99% representation is the least damaging PCA variant, but it still loses `3.2053` validation RMSE and `0.1075` validation R2. The 95% reference loses `5.3923` validation RMSE and `0.1885` validation R2. PCA is not recommended as the primary representation for this milestone; the projections are useful for visualization and structure checks.

## Loadings

| Component | Variance explained | Dominant features | Reading |
|---|---:|---|---|
| PC1 | 14.69% | `ArrivalDateWeekNumber` +0.515, `arrival_dayofyear` +0.514, `ArrivalDateMonth` +0.512, `ArrivalDateYear` -0.332, `booking_month` +0.285 | Calendar/seasonality axis. Bookings at similar points of the year project together; the year contrast separates earlier and later data. |
| PC2 | 12.27% | `HasCompany` +0.447, `HasAgent` -0.416, `IsRepeatedGuest` +0.413, `PreviousBookingsNotCanceled` +0.341 | Agent/company and repeat-guest axis. It contrasts company/agent bookings and prior-booking history. |
| PC3 | 8.66% | `arrival_is_weekend` +0.615, `arrival_dow` +0.578, `StaysInWeekendNights` +0.398 | Weekend/arrival-timing axis. It separates weekend arrivals and weekend-heavy stays from weekday stays. |

## Leakage Note

PCA is a pipeline step, not a precomputed matrix. During cross-validation, scikit-learn clones the pipeline and fits PCA on each fold's training rows before transforming that fold's validation rows. The final validation score refits PCA on the full training split only. The projection/loadings PCA is fitted after cross-validation and used for reporting only. The test split is never opened.

## Outputs

All baseline PCA outputs are in `outputs/regression/pca/`:

- `linear_regression_pca_explained_variance.csv`
- `linear_regression_pca_explained_variance.png`
- `linear_regression_pca_model_comparison.csv`
- `linear_regression_pca_top_loadings.csv`
- `linear_regression_pca_2d_adr.png`

Random Forest PCA is separate work by Hamzah; its comparison output is not part of this report.
