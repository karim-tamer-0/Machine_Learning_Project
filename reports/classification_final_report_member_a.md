# Classification Final Report: Milestone 2 (Member A)

Task B: predict `IsCanceled` for City Hotel (H2) bookings.

This part of the report covers Member A's work:
- the data and preprocessing recap
- Logistic Regression, Gaussian Naive Bayes and XGBoost, untuned and tuned
- strict vs relaxed features (T7) and PCA (T5)
- the final comparison and model selection (T8)
- the final test results, feature importance and error analysis (T9)
- the leakage audit summary (T14)

Member B's part covers the tuning framework, Random Forest, Decision Tree, MLP, the threshold and class-weight experiments, LDA, and the saved final model and inference.

Every number below comes from a file in `outputs/classification/`, and the commands to regenerate them are in Section 10.

## 1. Prediction point and main metric

- **Prediction point:** when the booking is created. A feature is used only if its value is known at that moment.
- **Main metric: PR-AUC** (average precision), on 5-fold cross-validation of the training set. Only 30.3% of bookings cancel, so accuracy can look good while most cancellations are missed. PR-AUC measures how well the model ranks cancellations without depending on any threshold.
- **Also reported:** accuracy, precision, recall, F1, ROC-AUC and the confusion matrix.

## 2. Data and preprocessing recap

### 2.1 Cleaning (before the split)

`src/data/cleaning.py` removes rows with fixed rules. The limits are numbers we chose, not learned from the data, so cleaning before the split causes no leakage.

| Rule | Rows removed | Rows left |
|---|---|---|
| Start (`All_models_data.csv`) | 0 | 78,092 |
| Exact duplicate rows | 25,771 | 52,321 |
| No adult on the booking | 213 | 52,108 |
| ADR > 500 | 2 | 52,106 |
| LeadTime > 500 | 54 | 52,052 |
| Total nights > 21 | 45 | 52,007 |
| Babies > 2 | 2 | 52,005 |

Text values are stripped of padding. `NULL` in Agent and Company means "no agent / no company", so it becomes its own category (`NoAgent`, `NoCompany`) and is not treated as missing.

### 2.2 Split

| Part | Share | Rows | Cancel rate | Used for |
|---|---|---|---|---|
| Train | 70% | 36,403 | 30.3% | Fitting; 5-fold CV for tuning and model selection |
| Validation | 20% | 10,401 | 30.3% | Checking the chosen models, breaking ties, choosing the threshold |
| Test | 10% | 5,201 | 30.3% | Used once, for the final results in Section 7 |

The split is random, stratified on `IsCanceled`, with seed 42. CV is `StratifiedKFold(5, shuffle=True, seed 42)` on the training part only.

### 2.3 Features

The **strict** feature set (20 columns, all known at booking time):
- **Numeric:** LeadTime, ArrivalDateWeekNumber, ArrivalDateDayOfMonth, StaysInWeekendNights, StaysInWeekNights, Adults, Children, Babies, IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled, ADR
- **Categorical:** ArrivalDateMonth, Meal, MarketSegment, DistributionChannel, ReservedRoomType, CustomerType, Agent, Company

**Dropped columns:**
- ReservationStatus and ReservationStatusDate record the outcome.
- AssignedRoomType, BookingChanges, DaysInWaitingList and RequiredCarParkingSpaces are filled in or changed after the booking is made.

The **relaxed** set adds ArrivalDateYear, TotalOfSpecialRequests, Country and DepositType. It is used only to measure their effect (Section 4).

### 2.4 Pipeline

Everything after the split is one scikit-learn `Pipeline`. In CV, every fitted step is refitted on the training part of each fold only.

```text
BookingFeatures  ->  preprocessing (ColumnTransformer)  ->  [PCA or LDA]  ->  model
```

| Step | What it does | Learns from data? |
|---|---|---|
| BookingFeatures | Adds `total_nights` and `total_guests`, and replaces the Company ID with `has_company` (1/0) | No |
| Imputation | Median for numbers, most frequent category for text. No values are missing after cleaning, so this protects new bookings at prediction time. | Yes, train only |
| log1p | Only on PreviousCancellations and PreviousBookingsNotCanceled (training skew 26.3 and 20.8, about 98% zeros, max 21 and 72). Scaled variant only. | No |
| StandardScaler | Mean 0, std 1. Scaled variant only. | Yes, train only |
| One-hot encoding | One 0/1 column per category. Categories under 1% of training rows share one "infrequent" column (Agent: 204 values become 11 columns). Unseen categories become all zeros. | Yes, train only |

- **Scaled variant:** Logistic Regression, Naive Bayes, PCA.
- **Unscaled variant:** XGBoost. Trees split on the order of values, so log1p and scaling change nothing for them.
- The strict set becomes **62 columns**: 15 numeric and 47 one-hot.

## 3. Member A's models: untuned vs tuned

### 3.1 Search spaces and method

Both searches optimise mean 5-fold CV PR-AUC on the training set. The test set is never used.

| Model | Setting | Search range |
|---|---|---|
| Logistic Regression | C | 0.001 to 100 (log scale) |
| Gaussian Naive Bayes | var_smoothing | 1e-12 to 1 (log scale) |
| XGBoost | n_estimators | 100 to 600 (random search); 100 to 1000 (Optuna) |
| | max_depth | 3 to 10 (random search); 3 to 14 (Optuna) |
| | learning_rate | 0.01 to 0.3 (log scale) |
| | subsample | 0.6 to 1.0 |
| | colsample_bytree | 0.5 to 1.0 |
| | min_child_weight | 1 to 10 |
| | reg_lambda | 0.001 to 10 (log scale) |

- **Random search:** 25 trials per model.
- **Optuna (TPE sampler, seed 42):** 15 trials for Logistic Regression (one setting, flat curve), 50 for Naive Bayes and XGBoost.
- **Why the XGBoost range was widened for Optuna:** the random search's best max_depth was at the top of its range (10). When the best value sits on the edge, a better one may lie outside, so max_depth was widened to 14 and n_estimators to 1000. Optuna's best depth, 13, is inside the new range.

### 3.2 Results

| Model | Untuned CV PR-AUC | Random search | Optuna | Optuna validation PR-AUC | Best settings (Optuna) |
|---|---|---|---|---|---|
| Logistic Regression | 0.555 ± 0.006 | 0.555 | 0.555 ± 0.006 | 0.574 | C = 56.7 |
| Gaussian Naive Bayes | 0.486 ± 0.013 | 0.500 | 0.503 ± 0.009 | 0.521 | var_smoothing = 0.068 |
| XGBoost | 0.601 ± 0.007 | 0.612 | **0.620 ± 0.008** | **0.648** | 687 trees, max_depth 13, learning_rate 0.0104, subsample 0.82, colsample_bytree 0.57, min_child_weight 1, reg_lambda 0.0053 |

Optuna took 57 s for Logistic Regression, 114 s for Naive Bayes and 1,108 s for XGBoost.

**Interpretation:**
- **Logistic Regression does not change with tuning.** CV PR-AUC drops only when C is very small (below about 0.01, so the weights are pushed toward zero and the model underfits). From C ≈ 0.1 upward the score is flat. Training F1 (0.343) equals CV F1 (0.341), so there is no overfitting for the penalty to fix.
- **Naive Bayes gains about 0.017.** var_smoothing adds variance to every feature, so near-constant one-hot columns (rare agents) no longer give extreme likelihoods. It stays the weakest model, because its independence and bell-curve assumptions do not hold for this data.
- **XGBoost gains about 0.019, the largest gain.** The tuned model uses many deep trees with a small learning rate and random rows and columns per tree. Optuna beat random search by 0.007 for XGBoost, the only model with many settings to search; for Logistic Regression and Naive Bayes the two methods are within noise.

## 4. Strict vs relaxed features (T7)

The same untuned models were run on both feature sets (`outputs/classification/feature_sets/`).

| Model | Strict CV PR-AUC | Relaxed CV PR-AUC | Gain |
|---|---|---|---|
| Logistic Regression | 0.555 | 0.663 | +0.108 |
| Gaussian Naive Bayes | 0.486 | 0.547 | +0.061 |
| XGBoost | 0.601 | 0.764 | +0.163 |

Gain from adding each borderline column alone to the strict set (XGBoost, CV PR-AUC):

| Column | Gain | Why it is not in the strict set |
|---|---|---|
| TotalOfSpecialRequests | +0.092 | Requests can be added after the booking is made, so bookings that stay longer collect more |
| Country | +0.077 | Possibly confirmed or corrected at check-in (our assumption) |
| DepositType | +0.012 | The source derives it from payments made before arrival or cancellation |
| ArrivalDateYear | +0.003 | Not a leak, but a future booking has a year the model has never seen |

**Decision: strict.** The relaxed gain is large, but most of it comes from columns whose values may be filled in after the prediction point. It would not hold for a booking scored at creation. The size of the gap is itself the warning sign.

## 5. PCA (T5)

PCA is fitted inside the pipeline, after scaling, on the training part of each fold only (`outputs/classification/pca/`).

- **Explained variance:** 23 components keep 95.2% of the variance of the 62 columns. The first component explains 18.4%, and the first 10 explain 77.0%.
- **Why 95%:** it is the usual rule for keeping most of the information while reducing dimensions, and the component sweep below shows the trade-off.

Component sweep (Logistic Regression, CV PR-AUC):

| Components | 11 | 16 | 23 | 36 | 62 (all) |
|---|---|---|---|---|---|
| CV PR-AUC | 0.487 | 0.519 | 0.535 | 0.550 | 0.555 |

Original features vs PCA with 23 components (untuned models):

| Model | Original CV | PCA CV | Original validation | PCA validation |
|---|---|---|---|---|
| Logistic Regression | 0.555 | 0.535 | 0.574 | 0.556 |
| Gaussian Naive Bayes | 0.486 | 0.500 | 0.502 | 0.524 |
| XGBoost | 0.601 | 0.567 | 0.628 | 0.590 |

**Interpretation:**
- **PCA lowers Logistic Regression and XGBoost.** The discarded 5% of variance still holds signal, and PCA chooses directions by variance, not by how well they separate cancellations.
- **For XGBoost**, PCA also mixes the columns into rotated combinations, so the trees can no longer split on a single meaningful feature such as LeadTime.
- **PCA helps Naive Bayes a little.** Its components are uncorrelated, which suits Naive Bayes' independence assumption better than the original related columns.
- **Decision:** the final model does not use PCA.

## 6. Final comparison and model selection (T8)

All six classification models, untuned and tuned, on the strict features (`outputs/classification/comparison_optuna/`).
- Member A's three models use the Optuna results.
- Member B's three models use random search.

| Rank | Model | Config | Tuning | CV PR-AUC | Validation PR-AUC | Fit time per fold (s) |
|---|---|---|---|---|---|---|
| 1 | **XGBoost** | tuned | Optuna | **0.620 ± 0.008** | **0.648** | 4.79 |
| 2 | Random Forest | tuned | random search | 0.605 ± 0.005 | 0.632 | 1.51 |
| 3 | XGBoost | untuned | none | 0.601 ± 0.007 | 0.628 | 0.47 |
| 4 | MLP | tuned | random search | 0.591 ± 0.006 | 0.609 | 3.96 |
| 5 | MLP | untuned | none | 0.586 ± 0.007 | 0.606 | 4.21 |
| 6 | Random Forest | untuned | none | 0.571 ± 0.008 | 0.594 | 0.78 |
| 7 | Decision Tree | tuned | random search | 0.562 ± 0.006 | 0.583 | 0.50 |
| 8 | Logistic Regression | tuned | Optuna | 0.555 ± 0.006 | 0.574 | 0.46 |
| 9 | Logistic Regression | untuned | none | 0.555 ± 0.006 | 0.574 | 0.45 |
| 10 | Gaussian Naive Bayes | tuned | Optuna | 0.503 ± 0.009 | 0.521 | 0.29 |
| 11 | Gaussian Naive Bayes | untuned | none | 0.486 ± 0.013 | 0.502 | 0.30 |
| 12 | Decision Tree | untuned | none | 0.387 ± 0.004 | 0.396 | 0.67 |

**Selection rule** (stated before looking at the test set):
1. Rank every configuration by mean CV PR-AUC.
2. Any configuration within one CV standard deviation of the best counts as tied: 0.620 − 0.008 = 0.612.
3. Among tied configurations, the highest validation PR-AUC wins, then the faster fit.

**Result:** only tuned XGBoost is above 0.612, so it is selected. Random Forest (0.605) is below the tie line.

**Fairness note:** two tuning methods are mixed. This does not change the winner, because Random Forest's random-search score is 0.015 behind and the XGBoost random-search result (0.612) was already the best before Optuna.

**Threshold:** chosen on the validation set as the value with the highest F1, which gave **0.307**. It is below 0.5 because only 30% of bookings cancel, so the model rarely gives a probability above 0.5.

| Validation | Threshold 0.5 | Threshold 0.307 |
|---|---|---|
| Precision | 0.655 | 0.507 |
| Recall | 0.400 | 0.776 |
| F1 | 0.497 | 0.613 |
| Accuracy | 0.754 | 0.703 |

## 7. Final test results (T9)

The test set was used **once**, after the model, settings and threshold were fixed (`outputs/classification/final_optuna/`). Each model was refitted on the full training set with its settings.

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| **XGBoost (selected)** | 0.307 | 0.709 | 0.514 | 0.770 | **0.617** | **0.793** | **0.642** |
| Logistic Regression | 0.332 | 0.688 | 0.490 | 0.706 | 0.578 | 0.750 | 0.573 |
| Gaussian Naive Bayes | 0.933 | 0.645 | 0.449 | 0.748 | 0.561 | 0.719 | 0.527 |

Untuned vs tuned on the test set. ROC-AUC and PR-AUC do not depend on the threshold, so they compare the models fairly. The untuned rows use threshold 0.5.

| Model | Untuned ROC-AUC | Tuned ROC-AUC | Untuned PR-AUC | Tuned PR-AUC | Untuned F1 (0.5) | Tuned F1 (chosen threshold) |
|---|---|---|---|---|---|---|
| XGBoost | 0.786 | 0.793 | 0.629 | 0.642 | 0.486 | 0.617 |
| Logistic Regression | 0.750 | 0.750 | 0.573 | 0.573 | 0.356 | 0.578 |
| Gaussian Naive Bayes | 0.718 | 0.719 | 0.515 | 0.527 | 0.541 | 0.561 |

Most of the F1 gain comes from the threshold, not from tuning. Tuning changes the ranking quality (PR-AUC) only for XGBoost and Naive Bayes.

**Selected model, test confusion matrix** (5,201 bookings, 1,577 of them canceled):

| | Predicted not canceled | Predicted canceled |
|---|---|---|
| **Not canceled** | TN 2,475 | FP 1,149 |
| **Canceled** | FN 362 | TP 1,215 |

The model catches 1,215 of the 1,577 cancellations (77%). About half of its "canceled" flags are correct (precision 0.51).

**Consistency check:** XGBoost scores CV 0.620, validation 0.648 and test 0.642 (PR-AUC). The three numbers are close, so the model is neither memorising the training data nor fitted to the validation set.

## 8. Feature importance and error analysis (T9)

The selected model was fitted on train; importance was measured on validation and errors on test (`outputs/classification/error_analysis/`).

**Most important fields** (drop in validation PR-AUC when the field is shuffled, and the share of XGBoost's split gain):

| Field | PR-AUC drop | Gain share |
|---|---|---|
| LeadTime | 0.120 | 0.185 |
| PreviousCancellations | 0.107 | 0.035 |
| CustomerType | 0.090 | 0.040 |
| Agent | 0.078 | 0.096 |
| MarketSegment | 0.038 | 0.035 |
| ADR | 0.030 | 0.133 |

- **LeadTime is the strongest signal** by both measures.
- **PreviousCancellations** is used in few splits, because few guests have earlier cancellations, but when it is used it is decisive. That is why its gain share is low and its PR-AUC drop is high.
- **ADR** is split on often, but much of its information is also in other columns, so shuffling it costs less.

**Where the model makes mistakes (test):**

| Missed cancellations (highest FN rate) | Rows | Cancel rate | FN rate |
|---|---|---|---|
| MarketSegment = Corporate | 213 | 0.10 | 0.86 |
| Lead time 0–7 days | 955 | 0.10 | 0.84 |
| MarketSegment = Direct | 598 | 0.14 | 0.63 |

| False alarms (highest FP rate) | Rows | Cancel rate | FP rate |
|---|---|---|---|
| MarketSegment = Online TA | 3,373 | 0.37 | 0.50 |
| Lead time 91–180 days | 1,077 | 0.38 | 0.47 |
| Lead time 181–365 days | 587 | 0.46 | 0.44 |

- **Missed cancellations** are last-minute, corporate and direct bookings. These groups rarely cancel (10–14%), so the model treats them as safe and misses the few that do cancel.
- **False alarms** are Online TA bookings with long lead times. These groups cancel often (37–46%), so the model flags the whole group, including the guests who do arrive.
- **The model largely judges by lead time.** Median lead time: 86 days for caught cancellations, 45 days for missed ones, 70 days for false alarms, and 23 days for correct "not canceled".

## 9. Leakage audit summary (T14)

The full audit is in `reports/classification_leakage_audit.md`. It uses the training and validation sets only.

1. **Direct leak found and excluded.** ReservationStatus alone gives validation ROC-AUC and PR-AUC of 1.000.
2. **Indirect leak found and excluded.** ReservationStatusDate minus the arrival date also gives 1.000: for a cancellation the status date comes before arrival, and for a completed stay it comes after.
3. **Injection check** (untuned XGBoost, validation PR-AUC). Adding one dropped column to the strict set: ReservationStatus 0.628 → 1.000, AssignedRoomType → 0.648, BookingChanges → 0.636, DaysInWaitingList → 0.627. These columns are dropped because of *when* their values are recorded, not because of how much they help: DaysInWaitingList adds nothing and is still dropped.
4. **Process checks: 13 of 13 pass.** These include:
   - the three parts share no rows
   - the outlier limits are fixed
   - BookingFeatures learns nothing
   - the scaler's means come from training rows only
   - PCA and LDA are pipeline steps
   - the tuning outputs hold no test scores
   - the threshold is chosen on validation
5. **Remaining risk:** about 10% of validation and test rows have exactly the same strict features as a training row, probably bookings made together, such as groups. Scores may be slightly optimistic, and the data has no group ID to split by.

## 10. Reproduction commands

Run from the repository root, after `pip install -r requirements.txt`:

```bash
python -m src.classification.pca                                  # T5: PCA explained variance and comparison
python -m src.classification.feature_sets                         # T7: strict vs relaxed
python -m src.classification.tuning --model all                   # random search (25 trials per model)
python -m src.classification.optuna_tuning                        # Optuna: LR, Gaussian NB, XGBoost
python -m src.classification.comparison --tuning optuna           # T8: compare all six models, select one
python -m src.classification.final_evaluation --tuning optuna     # T9: CV, validation and final test results
python -m src.classification.error_analysis                       # T9: feature importance and error analysis
python -m src.classification.leakage_audit                        # T14: leakage evidence and process checks
streamlit run app/classification.py                               # T13: classification page
```

`comparison` and `final_evaluation` use random-search results unless `--tuning optuna` is given. The reported results use Optuna.

## 11. Member A's contributions

| Task | Work | Main files |
|---|---|---|
| T1 | Setup: dependencies and the `artifacts/` folder | `requirements.txt`, `.gitignore` |
| T3a | Logistic Regression, Gaussian Naive Bayes, XGBoost: untuned and tuned, random search and Optuna | `src/classification/optuna_tuning.py` |
| T5 | PCA: explained variance, component sweep, comparison on three models | `src/classification/pca.py` |
| T7 | Strict vs relaxed features, gain per borderline column | `src/classification/feature_sets.py` |
| T8 | Final comparison table and selection rule | `src/classification/comparison.py` |
| T9 | Final test evaluation, feature importance, error analysis | `src/classification/final_evaluation.py`, `src/classification/error_analysis.py` |
| T13 | Streamlit classification page | `app/classification.py`, `src/app/classification_page.py` |
| T14 | Final leakage audit | `src/classification/leakage_audit.py`, `reports/classification_leakage_audit.md` |
| T15a | This report | `reports/classification_final_report_member_a.md` |
