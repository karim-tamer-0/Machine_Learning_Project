# Final Consolidated Report — Task B: Hotel Booking Cancellation Classification

**Course:** CSE 382 — Introduction to Machine Learning
**Team:** Team 28 (Task B, classification subteam: Member A and Member B)
**Target Variable:** `IsCanceled` (1 = cancelled, 0 = kept)
**Dataset:** City Hotel (`H2.csv` — 79,330 raw records; `All_models_data.csv` — 78,092 shared base records; `52,005` cleaned records)
**Prediction Point:** Booking creation time (only fields known when the booking is made)
**Feature Matrix:** `20` strict booking-time columns → `22` model inputs → `62` encoded columns
**Split:** stratified `70% / 20% / 10%`, seed `42` (`36,403` train / `10,401` validation / `5,201` test)
**Selected Model:** Optuna-tuned `XGBClassifier`, threshold `0.307` (`Test PR-AUC = 0.642`, `ROC-AUC = 0.793`, `F1 = 0.617` on `n = 5,201` test bookings)

## Executive Summary & Report Map

### Executive Summary

The task is to predict, **when a booking is created**, whether a City Hotel booking will be cancelled. Only 30.3% of bookings cancel, so the main metric is **PR-AUC**, and F1 is reported at a threshold chosen on the validation set.

- **Data:** 78,092 shared rows were cleaned to 52,005 bookings (25,771 exact duplicates and a few impossible or extreme rows removed with fixed limits), then split once, stratified, into train, validation and test.
- **Features:** 20 columns known at booking time (strict set). Columns recorded after the booking, such as ReservationStatus, are excluded; the leakage audit shows ReservationStatus alone gives PR-AUC 1.000. Four borderline columns raise XGBoost's CV PR-AUC from 0.601 to 0.764 but are kept out, because their values may be filled in later.
- **Pipeline:** feature builder, preprocessing, optional PCA or LDA, and the model in one scikit-learn pipeline, so every learned step is fitted on training data only.
- **Models:** six families (Logistic Regression, Gaussian Naive Bayes, XGBoost, Random Forest, Decision Tree, MLP), each untuned and tuned with 5-fold CV on the training set. All six were tuned with random search; Member A's three were also tuned with Optuna.
- **Dimensionality reduction:** neither PCA (23 components, 95% of the variance) nor LDA (1 component) beats the original features, so the final model uses neither.
- **Selection (T8):** the Optuna-tuned XGBoost has the best CV PR-AUC (0.620 ± 0.008) and validation PR-AUC (0.648); no other model is within one standard deviation. Its threshold, chosen on validation for the best F1, is 0.307.
- **Final test (T9), used once:** accuracy 0.709, precision 0.514, recall 0.770, F1 0.617, ROC-AUC 0.793, PR-AUC 0.642. CV, validation and test PR-AUC agree (0.620, 0.648, 0.642).
- **Delivery:** saved pipelines predict one booking or a whole CSV or Excel file without retraining, through the command line and the Streamlit page.

### Report Map

| Part | Content | Author |
| --- | --- | --- |
| Part A | Prediction point, data and preprocessing, Logistic Regression, Gaussian NB and XGBoost, strict vs relaxed features, PCA, final comparison and selection, final test of all six models, feature importance and error analysis, leakage audit | Member A |
| Part B | Experimental protocol, baselines, the tuning framework, Random Forest, Decision Tree and MLP, decision threshold and class weights, LDA, improvement experiments, final model, saved artifacts and the command-line application | Member B |

> **Two tuning runs.** Part B, sections 3, 4 and 7, describes the random-search run, in which XGBoost reached CV PR-AUC 0.612, validation PR-AUC 0.639 and a threshold of 0.322. The final selection (Part A, section A6) uses Member A's Optuna run, which raised XGBoost to CV PR-AUC 0.620 and validation PR-AUC 0.648, with a threshold of 0.307. Both runs select XGBoost. The test results in Part A, section A7, and Part B, section 9, refer to the Optuna-tuned model.

# Part A — Data, Features, Model Selection & Final Evaluation (Member A)

## A1. Prediction point and main metric

- **Prediction point:** when the booking is created. A feature is used only if its value is known at that moment.
- **Main metric: PR-AUC** (average precision), on 5-fold cross-validation of the training set. Only 30.3% of bookings cancel, so accuracy can look good while most cancellations are missed. PR-AUC measures how well the model ranks cancellations without depending on any threshold.
- **Also reported:** accuracy, precision, recall, F1, ROC-AUC and the confusion matrix.

## A2. Data and preprocessing recap

### A2.1 Cleaning (before the split)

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

### A2.2 Split

| Part | Share | Rows | Cancel rate | Used for |
|---|---|---|---|---|
| Train | 70% | 36,403 | 30.3% | Fitting; 5-fold CV for tuning and model selection |
| Validation | 20% | 10,401 | 30.3% | Checking the chosen models, breaking ties, choosing the threshold |
| Test | 10% | 5,201 | 30.3% | Used once, for the final results in Section 7 |

The split is random, stratified on `IsCanceled`, with seed 42. CV is `StratifiedKFold(5, shuffle=True, seed 42)` on the training part only.

### A2.3 Features

The **strict** feature set (20 columns, all known at booking time):
- **Numeric:** LeadTime, ArrivalDateWeekNumber, ArrivalDateDayOfMonth, StaysInWeekendNights, StaysInWeekNights, Adults, Children, Babies, IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled, ADR
- **Categorical:** ArrivalDateMonth, Meal, MarketSegment, DistributionChannel, ReservedRoomType, CustomerType, Agent, Company

**Dropped columns:**
- ReservationStatus and ReservationStatusDate record the outcome.
- AssignedRoomType, BookingChanges, DaysInWaitingList and RequiredCarParkingSpaces are filled in or changed after the booking is made.

The **relaxed** set adds ArrivalDateYear, TotalOfSpecialRequests, Country and DepositType. It is used only to measure their effect (Section 4).

### A2.4 Pipeline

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

## A3. Member A's models: untuned vs tuned

### A3.1 Search spaces and method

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

### A3.2 Results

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

## A4. Strict vs relaxed features (T7)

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

## A5. PCA (T5)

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

## A6. Final comparison and model selection (T8)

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

## A7. Final test results (T9)

The test set was used **once**, after the model, settings and threshold were fixed (`outputs/classification/final_optuna/`, all six models). Each model was refitted on the full training set with its settings.

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| **XGBoost (selected)** | 0.307 | 0.709 | 0.514 | 0.770 | **0.617** | **0.793** | **0.642** |
| Logistic Regression | 0.332 | 0.688 | 0.490 | 0.706 | 0.578 | 0.750 | 0.573 |
| Gaussian Naive Bayes | 0.933 | 0.645 | 0.449 | 0.748 | 0.561 | 0.719 | 0.527 |
| Random Forest | 0.296 | 0.699 | 0.502 | 0.781 | 0.611 | 0.789 | 0.631 |
| MLP | 0.265 | 0.694 | 0.497 | 0.773 | 0.605 | 0.773 | 0.609 |
| Decision Tree | 0.288 | 0.669 | 0.472 | 0.776 | 0.587 | 0.758 | 0.580 |

Member A's three models use their Optuna settings, Member B's three their random-search settings. XGBoost is also the best model on the test set, which agrees with the T8 selection.

Untuned vs tuned on the test set. ROC-AUC and PR-AUC do not depend on the threshold, so they compare the models fairly. The untuned rows use threshold 0.5.

| Model | Untuned ROC-AUC | Tuned ROC-AUC | Untuned PR-AUC | Tuned PR-AUC | Untuned F1 (0.5) | Tuned F1 (chosen threshold) |
|---|---|---|---|---|---|---|
| XGBoost | 0.786 | 0.793 | 0.629 | 0.642 | 0.486 | 0.617 |
| Logistic Regression | 0.750 | 0.750 | 0.573 | 0.573 | 0.356 | 0.578 |
| Gaussian Naive Bayes | 0.718 | 0.719 | 0.515 | 0.527 | 0.541 | 0.561 |
| Random Forest | 0.761 | 0.789 | 0.590 | 0.631 | 0.509 | 0.611 |
| MLP | 0.777 | 0.773 | 0.618 | 0.609 | 0.479 | 0.605 |
| Decision Tree | 0.640 | 0.758 | 0.403 | 0.580 | 0.499 | 0.587 |

Most of the F1 gain comes from the threshold, not from tuning. Tuning changes the ranking quality (PR-AUC) clearly for the Decision Tree (+0.177) and Random Forest (+0.041), a little for XGBoost and Naive Bayes, and not at all for Logistic Regression and the MLP.

**Selected model, test confusion matrix** (5,201 bookings, 1,577 of them canceled):

| | Predicted not canceled | Predicted canceled |
|---|---|---|
| **Not canceled** | TN 2,475 | FP 1,149 |
| **Canceled** | FN 362 | TP 1,215 |

The model catches 1,215 of the 1,577 cancellations (77%). About half of its "canceled" flags are correct (precision 0.51).

**Consistency check:** XGBoost scores CV 0.620, validation 0.648 and test 0.642 (PR-AUC). The three numbers are close, so the model is neither memorising the training data nor fitted to the validation set.

## A8. Feature importance and error analysis (T9)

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

## A9. Leakage audit summary (T14)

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

## A10. Reproduction commands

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
python -m src.classification.live_predict save                    # save the six models (.pkl, not in the ZIP)
python -m src.classification.live_predict predict --input f.csv   # predict a new CSV or Excel file
streamlit run app/classification.py                               # T13: classification page
```

`comparison` and `final_evaluation` use random-search results unless `--tuning optuna` is given. The reported results use Optuna.

## A11. Member A's contributions

| Task | Work | Main files |
|---|---|---|
| T1 | Setup: dependencies and the `artifacts/` folder | `requirements.txt`, `.gitignore` |
| T3a | Logistic Regression, Gaussian Naive Bayes, XGBoost: untuned and tuned, random search and Optuna | `src/classification/optuna_tuning.py` |
| T5 | PCA: explained variance, component sweep, comparison on three models | `src/classification/pca.py` |
| T7 | Strict vs relaxed features, gain per borderline column | `src/classification/feature_sets.py` |
| T8 | Final comparison table and selection rule | `src/classification/comparison.py` |
| T9 | Final test evaluation, feature importance, error analysis | `src/classification/final_evaluation.py`, `src/classification/error_analysis.py` |
| T13 | Streamlit classification page, live prediction of one booking or a whole file with all six models | `app/classification.py`, `src/app/classification_page.py`, `src/classification/live_predict.py` |
| T14 | Final leakage audit | `src/classification/leakage_audit.py`, `reports/classification_leakage_audit.md` |
| T15a | Part A of this report, and the combined report | `reports/classification_final_report.md` |

# Part B — Models, Tuning & Deployment (Member B)

Task: predict whether a City Hotel (H2) booking will be cancelled (IsCanceled) | Course: CSE382 | Milestone 2

This part of the report covers the modeling work of the classification subteam: protocol, baselines, hyperparameter optimization, the decision threshold, LDA, the improvement experiments, the final model and its deployment. Member A’s parts (data understanding, the leakage audit, PCA, the strict-versus-relaxed comparison, model selection and the final test evaluation) are referred to where needed. Items in **\[brackets\]** must be filled by member A.

## 1. Experimental protocol

### 1.1 Prediction point and features

The prediction is made when the booking is created, the earliest moment a hotel could act. Only columns known at that moment are used (Member A’s strict list, 20 columns): LeadTime, ArrivalDateMonth, ArrivalDateWeekNumber, ArrivalDateDayOfMonth, StaysInWeekendNights, StaysInWeekNights, Adults, Children, Babies, IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled, ADR, Meal, MarketSegment, DistributionChannel, ReservedRoomType, CustomerType, Agent and Company. Columns that exist only after the outcome (ReservationStatus, ReservationStatusDate, AssignedRoomType, BookingChanges, DaysInWaitingList, RequiredCarParkingSpaces) are excluded, and four borderline columns (DepositType, TotalOfSpecialRequests, Country, ArrivalDateYear) are used only to measure their influence (section 6.3).

### 1.2 Data and split

After cleaning (duplicates, impossible rows and extreme values removed with fixed limits) the data has 52,005 bookings with a 30.3% cancel rate. The split is made once, after cleaning and before any fitting, stratified on IsCanceled, with seed 42:

| Part | Share | Rows | Role |
| --- | --- | --- | --- |
| Train | 70% | 36,403 | Fitting models; 5-fold cross-validation and tuning |
| Validation | 20% | 10,401 | Comparing models, choosing the threshold, selecting the model |
| Test | 10% | 5,201 | One final evaluation |

Cross-validation is 5-fold stratified (shuffled, seed 42) on the training part only. The row ids of each part are saved so the split can be reproduced exactly.

### 1.3 Pipeline

Every model is wrapped in one scikit-learn Pipeline: a stateless feature builder (the Company ID becomes a has\_company flag; total\_nights and total\_guests are added), then preprocessing, then an optional PCA or LDA step, then the classifier. Because everything that learns from data sits inside the pipeline, cross-validation refits the imputer, scaler, encoder and any PCA or LDA on the training part of each fold only, which prevents indirect leakage.

Preprocessing has two variants. The scaled variant (Logistic Regression, MLP, Naive Bayes, PCA, LDA) fills missing numbers with the median, applies log1p to the two heavily skewed history counts (skew 24.4), standardizes numbers and one-hot encodes categories. The unscaled variant (Decision Tree, Random Forest, XGBoost) skips log1p and scaling because trees are insensitive to number size. One-hot encoding groups categories present in fewer than 1% of rows, which turns Agent (223 values) into a small number of columns; the encoded matrix has 62 columns. The has\_company flag keeps the useful signal of the 200-value Company column (12.3% cancel rate with a company against 31.2% without) without the overfitting risk of the ID itself. PreviousCancellations and PreviousBookingsNotCanceled are kept because they describe history before the booking and separate classes strongly (71.2% against 29.5%, and 6.6% against 30.9%).

### 1.4 Metrics

Accuracy, precision, recall, F1, ROC-AUC, PR-AUC and the confusion matrix are reported. Because only 30.3% of bookings cancel, always predicting not cancelled already gives 69.7% accuracy, so accuracy alone is not informative; random guessing gives a PR-AUC of 0.303. ROC-AUC and PR-AUC measure the ranking of bookings and do not depend on the decision threshold; precision, recall and F1 do. Model comparison therefore uses PR-AUC, and F1 is reported at a threshold chosen on validation.

## 2. Models and untuned baselines

Six model families were evaluated, each in an untuned and a tuned configuration (the spec requires at least three, including an ensemble or boosting model).

| Model | Family | Preprocessing | Untuned settings |
| --- | --- | --- | --- |
| Logistic Regression | linear | scaled | max\_iter 1000 |
| Gaussian Naive Bayes | probabilistic | scaled | defaults |
| Decision Tree | single tree | unscaled | defaults |
| Random Forest | bagging ensemble | unscaled | defaults |
| MLP | neural network | scaled | max\_iter 300, early stopping |
| XGBoost | boosting ensemble | unscaled | defaults |

**Cross-validation on the training set (5 folds, mean):**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Train F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.726 | 0.634 | 0.232 | 0.340 | 0.734 | 0.555 | 0.342 |
| Gaussian NB | 0.543 | 0.383 | 0.822 | 0.522 | 0.693 | 0.486 | 0.524 |
| Decision Tree | 0.680 | 0.474 | 0.481 | 0.477 | 0.625 | 0.387 | 0.986 |
| Random Forest | 0.730 | 0.575 | 0.422 | 0.487 | 0.752 | 0.571 | 0.986 |
| MLP | 0.733 | 0.632 | 0.288 | 0.396 | 0.755 | 0.586 | 0.430 |
| XGBoost | 0.733 | 0.596 | 0.367 | 0.455 | 0.767 | 0.597 | 0.622 |

**Validation set (fitted on train, default threshold 0.5):**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.733 | 0.651 | 0.256 | 0.367 | 0.747 | 0.574 |
| Gaussian NB | 0.565 | 0.396 | 0.826 | 0.536 | 0.709 | 0.503 |
| Decision Tree | 0.689 | 0.488 | 0.492 | 0.490 | 0.632 | 0.396 |
| Random Forest | 0.734 | 0.581 | 0.443 | 0.503 | 0.762 | 0.594 |
| MLP | 0.741 | 0.619 | 0.378 | 0.469 | 0.769 | 0.607 |
| XGBoost | 0.748 | 0.637 | 0.391 | 0.485 | 0.782 | 0.628 |

Figures: confusion matrices per model (outputs/classification/confusion\_matrix\_baseline\_\<model>.png). On validation, Logistic Regression caught 807 of the 3,155 real cancellations with 433 false alarms; Random Forest caught 1,399 with 1,008 false alarms.

**Interpretation.**

- Logistic Regression underfits: training and CV F1 are equal (0.342 and 0.340) and low, so a linear boundary is too simple.
- The Decision Tree and the Random Forest overfit: training F1 0.986 against CV F1 about 0.48. The untuned tree is the weakest model (accuracy below the 69.7% majority baseline, PR-AUC 0.387) because a fully grown tree gives almost only 0 or 1 as probabilities and ranks bookings poorly.
- Gaussian Naive Bayes has very high recall and low precision: its independence and bell-shape assumptions do not fit one-hot and related columns, so its probabilities are extreme.
- XGBoost and the MLP are the best untuned rankers.
- Validation and CV agree for every model, so the results are stable. ROC-AUC stays near 0.75 for the good models, with no sign of leakage.

## 3. Hyperparameter optimization

### 3.1 Method

We used scikit-learn RandomizedSearchCV on the full pipeline. Each model got 25 random parameter combinations, each scored with 5-fold stratified cross-validation on the training set (about 125 fits per model). All six metrics were recorded for every combination, the search was optimized and refitted on PR-AUC, and the best configuration and the full list of trials were saved (tuning/\<model>\_best.json and \_cv\_results.csv). The validation and test sets were never used for tuning. Random search was preferred over a grid because, for the same number of fits, it tries many more distinct values of each important parameter. PR-AUC was chosen because it does not depend on the decision threshold, suits the 30% positive class, and is smoother than F1 during a search; the threshold is chosen afterwards (section 4). Parameter names carry the prefix model\_\_ because the classifier is the pipeline step called model.

### 3.2 Search spaces (config.yaml)

| Model | Parameter | Range |
| --- | --- | --- |
| Random Forest | n\_estimators | integer 100 to 300 |
|  | max\_depth | integer 5 to 40 |
|  | min\_samples\_leaf | integer 1 to 30 |
|  | max\_features | sqrt, log2, 0.3, 0.5 |
| Decision Tree | max\_depth | integer 3 to 30 |
|  | min\_samples\_leaf | integer 1 to 100 |
|  | min\_samples\_split | integer 2 to 50 |
|  | criterion | gini, entropy |
| MLP | hidden\_layer\_sizes | \[64\], \[128\], \[64,32\], \[128,64\] |
|  | alpha | log scale 0.00001 to 0.1 |
|  | learning\_rate\_init | log scale 0.0001 to 0.01 |

The search spaces of Logistic Regression, Gaussian Naive Bayes and XGBoost are defined in the same file in the same format Logistic Regression: C, log scale 0.001 to 100. Gaussian Naive Bayes: var\_smoothing, log scale 1e-12 to 1. XGBoost: n\_estimators 100 to 600, max\_depth 3 to 10, learning\_rate log scale 0.01 to 0.3, subsample 0.6 to 1.0, colsample\_bytree 0.5 to 1.0, min\_child\_weight 1 to 10, reg\_lambda log scale 0.001 to 10 (Member A's Optuna run widened max\_depth to 3 to 14 and n\_estimators to 100 to 1000; Part A, section 3.1).

### 3.3 Best configurations

| Model | Best parameters | Search time |
| --- | --- | --- |
| Random Forest | max\_depth 33, max\_features 0.3, min\_samples\_leaf 11, n\_estimators 171 | about 531 s |
| Decision Tree | criterion gini, max\_depth 14, min\_samples\_leaf 58, min\_samples\_split 23 | about 36 s |
| MLP | hidden\_layer\_sizes \[128, 64\], alpha 0.000216, learning\_rate\_init 0.0026 | about 345 s |
| XGBoost | learning\_rate 0.035, max\_depth 8, n\_estimators 463, subsample 0.84, colsample\_bytree 0.65, min\_child\_weight 3, reg\_lambda 0.11 | about 154 s (fit and score time summed over the 125 fits) |
| Logistic Regression, Gaussian NB | Logistic Regression: C 14.53; Gaussian NB: var\_smoothing 0.0248 | about 60 s and 44 s |

None of the best values lies at the edge of its range, except the MLP’s layer size, which is the largest option offered. A second, wider XGBoost search with 60 trials reached a CV PR-AUC of 0.609 against 0.612 for the first search, which indicates a plateau.

### 3.4 Baseline versus tuned (CV on the training set)

| Model | PR-AUC untuned | PR-AUC tuned | Training F1 untuned | Training F1 tuned | Outcome |
| --- | --- | --- | --- | --- | --- |
| Decision Tree | 0.387 | 0.562 | 0.986 | 0.446 | Large gain; overfitting removed |
| Random Forest | 0.571 | 0.605 | 0.986 | 0.617 | Clear gain; overfitting mostly removed |
| MLP | 0.586 | 0.591 | 0.430 | 0.444 | Almost no change |
| XGBoost | 0.597 | 0.612 | 0.622 | 0.643 | Small gain; plateau |
| Logistic Regression | 0.555 | 0.555 | 0.342 | 0.343 | No gain; best settings close to the defaults |
| Gaussian NB | 0.486 | 0.500 | 0.524 | 0.526 | Small gain |

Tuned cross-validation results of our three models (mean, standard deviation in brackets):

| Model | Accuracy | Precision | Recall | F1 at 0.5 | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Random Forest | 0.739 (0.003) | 0.625 (0.009) | 0.347 (0.009) | 0.446 (0.008) | 0.773 (0.007) | 0.605 (0.006) |
| Decision Tree | 0.727 (0.001) | 0.597 (0.005) | 0.309 (0.024) | 0.407 (0.020) | 0.744 (0.006) | 0.562 (0.006) |
| MLP | 0.737 (0.002) | 0.645 (0.011) | 0.295 (0.031) | 0.403 (0.027) | 0.758 (0.006) | 0.591 (0.006) |

On the validation set the tuned PR-AUC values are: XGBoost 0.639 (untuned 0.628), Random Forest 0.632 (0.594), MLP 0.609 (0.607), Decision Tree 0.583 (0.396), Logistic Regression 0.574 (0.574), Gaussian NB 0.517 (0.503).

**Interpretation.** Tuning mainly cured overfitting: the Decision Tree and Random Forest lost their training advantage (training F1 from 0.986 to 0.446 and 0.617) while their ranking quality on unseen data improved. F1 and recall at the fixed 0.5 cutoff fell for these two models, because a smoother model gives less extreme probabilities, so fewer bookings reach 0.5 (precision rises, recall falls); the ranking metrics improved, and the next section shows that the threshold recovers F1. The MLP and Logistic Regression gained almost nothing, meaning their default settings were already close to what these features allow. The MLP’s recall varies noticeably across folds (standard deviation 0.031), as is typical for a neural network with early stopping.

## 4. Decision threshold and class weights

A classifier outputs a probability and a threshold turns it into a decision. At the default 0.5 the tuned models catch only about a third of the cancellations, because a model rarely reaches 50% certainty for a single booking when only 30% of bookings cancel. We compared three rules on the validation set (models fitted on the training set): the default 0.5, the threshold that maximizes F1, and the highest threshold that still reaches a recall of at least 0.60. The same was repeated with balanced class weights for the models that support them.

| Model (tuned) | Rule | Threshold | Precision | Recall | F1 | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Random Forest | default | 0.500 | 0.650 | 0.375 | 0.476 | 0.632 |
|  | max F1 | 0.296 | 0.495 | 0.793 | 0.609 |  |
|  | recall at least 0.60 | 0.408 | 0.559 | 0.600 | 0.579 |  |
| Decision Tree | default | 0.500 | 0.611 | 0.336 | 0.433 | 0.583 |
|  | max F1 | 0.288 | 0.467 | 0.784 | 0.585 |  |
|  | recall at least 0.60 | 0.375 | 0.522 | 0.602 | 0.559 |  |
| MLP | default | 0.500 | 0.631 | 0.338 | 0.440 | 0.609 |
|  | max F1 | 0.265 | 0.484 | 0.770 | 0.594 |  |
|  | recall at least 0.60 | 0.378 | 0.539 | 0.600 | 0.568 |  |
| XGBoost | default | 0.500 | 0.652 | 0.382 | 0.482 | 0.639 |
|  | max F1 | 0.322 | 0.509 | 0.769 | 0.612 |  |
|  | recall at least 0.60 | 0.410 | 0.556 | 0.600 | 0.577 |  |
| Logistic Regression | default | 0.500 | 0.651 | 0.256 | 0.368 | 0.574 |
|  | max F1 | 0.331 | 0.478 | 0.719 | 0.574 |  |
|  | recall at least 0.60 | 0.374 | 0.516 | 0.600 | 0.555 |  |
| Gaussian NB | default | 0.500 | 0.391 | 0.840 | 0.534 | 0.517 |
|  | max F1 | 0.923 | 0.427 | 0.791 | 0.555 |  |
|  | recall at least 0.60 | 0.994 | 0.480 | 0.600 | 0.534 |  |

Figures: threshold\_curve\_\<model>\_tuned.png (precision, recall and F1 against the threshold).

**Findings.**

- Lowering the threshold roughly doubled recall (from about 0.34 to about 0.78) and raised F1 by 0.13 to 0.16 for the tree models and the MLP. The best thresholds (0.27 to 0.33) are close to the cancel rate of 30.3%.
- The price is precision: at the max-F1 threshold about half of the flagged bookings are false alarms. The recall-at-least-0.60 rule is a gentler alternative (for Random Forest precision stays at 0.56).
- ROC-AUC and PR-AUC are identical across the rules of one model, since moving the threshold does not change the ranking.
- Gaussian Naive Bayes needs a threshold of 0.92 because its probabilities are overconfident.
- Balanced class weights gave no real benefit: best F1 0.6116 against 0.6094 (Random Forest), 0.5903 against 0.5853 (Decision Tree), 0.5749 against 0.5742 (Logistic Regression). They mainly shift the default cutoff to a good place, which the threshold does anyway, so the final model does not use class weights.
- Because the threshold is chosen on the validation set, the validation F1 at that threshold is slightly optimistic; the unbiased value comes from the final test evaluation.

## 5. Dimensionality reduction: LDA compared with PCA

PCA (Member A) was applied to the encoded and scaled matrix and kept 23 of the 62 components (95% of the variance). It lowered the CV PR-AUC of Logistic Regression (0.555 to 0.535) and XGBoost (0.601 to 0.567) and slightly raised that of Gaussian Naive Bayes (0.486 to 0.500).

For LDA we compared four representations with one classifier (Logistic Regression), all fitted inside the pipeline on training data only: the original 62 columns, PCA with 23 components, LDA, and PCA followed by LDA. With two classes, LDA can produce at most one component (number of classes minus one).

| Representation | Features into the model | CV PR-AUC (std) | CV ROC-AUC | Validation PR-AUC | Validation F1 at best threshold |
| --- | --- | --- | --- | --- | --- |
| Original | 62 | 0.555 (0.006) | 0.734 | 0.574 | 0.575 |
| LDA | 1 | 0.546 (0.007) | 0.731 | 0.568 | 0.571 |
| PCA (23) | 23 | 0.535 (0.004) | 0.719 | 0.556 | 0.566 |
| PCA (23) then LDA | 1 | 0.526 (0.006) | 0.715 | 0.549 | 0.563 |

Figures: lda/representation\_comparison.png and lda/lda\_score\_by\_class.png.

**Findings.** No representation improved on the original features, so neither PCA nor LDA is part of the final pipeline. LDA compresses 62 columns into a single one at a cost of about 0.01 PR-AUC: it is supervised, so one direction chosen to separate the classes carries almost everything a linear classifier can use. PCA is unsupervised and keeps directions of large variance whether or not they relate to cancellation, so the 5% of variance it discards still contains useful signal. PCA followed by LDA loses information twice and ranks last. The F1 at the default 0.5 cutoff is not a fair comparison here (a classifier on one score recalibrates the probabilities), so representations are compared by PR-AUC or by F1 at the best threshold. The distribution of the single LDA score shows cancelled and kept bookings shifted apart but strongly overlapping, which explains the modest scores.

## 6. Improvement experiments and the limit of the data

### 6.1 Features and encodings

We tested whether richer preprocessing improves the tuned Random Forest, using the same 5-fold CV on the training set. Fold-to-fold noise is about 0.006 PR-AUC.

| Experiment | Change | CV PR-AUC | Gain |
| --- | --- | --- | --- |
| E0 | Current preprocessing | 0.6051 |  |
| E1 | Keep more rare agents (minimum frequency 0.002) | 0.6054 | +0.0003 |
| E2 | Five added booking-time features (ADR per guest, booking value, weekend share, has children, previous cancel ratio) | 0.6057 | +0.0007 |
| E3 | Agent encoded by its cancel rate (cross-fitted target encoding) | 0.6054 | +0.0004 |
| E4 | All three | 0.6078 | +0.0027 |

None of the gains exceeds the noise. A gradient-boosting model gave the same picture (0.6025 to at most 0.6049).&#32;

We did the same for the tuned XGBoost and got the following results:

| Experiment | Change | CV PR-AUC | Gain |
| --- | --- | --- | --- |
| E0 | Current preprocessing | 0.6119 |  |
| E1 | Keep more rare agents (minimum frequency 0.002) | 0.6131 | +0.0012 |
| E2 | Five added booking-time features (ADR per guest, booking value, weekend share, has children, previous cancel ratio) | 0.6108 | -0.0011 |
| E3 | Agent encoded by its cancel rate (cross-fitted target encoding) | 0.6116 | -0.0003 |
| E4 | All three | 0.6117 | -0.0001 |

### 6.2 Blending models

Out-of-fold PR-AUC on the training set: Random Forest 0.6048, gradient boosting 0.6019, MLP 0.5789; Random Forest with the MLP 0.6027 (worse than the forest alone), Random Forest with gradient boosting 0.6078 (+0.003, within noise), all three 0.6067. Blending does not help.

### 6.3 Where the large gains are, and why they are not used

Member A measured the borderline columns: adding TotalOfSpecialRequests raises the CV PR-AUC by 0.092, Country by 0.078, DepositType by 0.012 and ArrivalDateYear by 0.003. With all four, XGBoost reaches about 0.76 CV PR-AUC (strict list: 0.60). These columns were excluded because their values can be created or confirmed after the booking (for example, special requests can be added later), so using them would let the model rely on information the hotel does not have at the prediction point. We therefore keep the honest model.

### 6.4 Conclusion

Four very different model families end at about 0.58 to 0.61 PR-AUC, and feature engineering and blending add nothing beyond noise. The limit lies in the information available at booking time, not in the algorithm, so the models were frozen. A possible extension is a second prediction point (for example 7 days before arrival), which would allow more features but requires removing bookings cancelled earlier and a new leakage audit.

## 7. Final model and saved artifacts

**Selection rule (fixed in advance).** Highest validation PR-AUC of the tuned model; ties are broken by F1 at the threshold chosen on validation; training time and simplicity come next. The test set plays no part in selection.

| Rank | Model | CV PR-AUC tuned | Validation PR-AUC tuned | Validation F1 at best threshold |
| --- | --- | --- | --- | --- |
| 1 | XGBoost | 0.612 | 0.639 | 0.612 |
| 2 | Random Forest | 0.605 | 0.632 | 0.609 |
| 3 | MLP | 0.591 | 0.609 | 0.594 |
| 4 | Decision Tree | 0.562 | 0.583 | 0.585 |
| 5 | Logistic Regression | 0.555 | 0.574 | 0.574 |
| 6 | Gaussian NB | 0.500 | 0.517 | 0.555 |

XGBoost is selected. Its lead over Random Forest is small (about 0.007 validation PR-AUC, about one fold standard deviation), which is stated openly; it also had the best untuned CV score. The full baseline-versus-tuned table is saved as model\_comparison.csv and model\_comparison.md (confirmed with Member A, task T8: the files are model\_comparison.csv, model\_comparison.png and selection.json in outputs/classification/comparison/ for random search and comparison\_optuna/ for the reported Optuna results; there is no .md version).

**Final training.** The model is fitted on the training set only (not on train plus validation), so that the cross-validation, validation, threshold and test scores all describe the same fitted model and the threshold chosen on validation remains valid. The decision threshold is 0.322 (maximum F1 on validation). At that threshold on validation: precision 0.509, recall 0.769, F1 0.612, PR-AUC 0.639.

**Saved artifacts** (artifacts/classification, created by python main.py train --task classification, not included in the ZIP):

- final\_pipeline.joblib: the fitted feature builder, preprocessing and classifier. A raw booking goes in and a probability comes out.
- final\_metadata.json: model name, threshold and rule, the 20 input columns, an input schema (for each number its minimum, maximum and default; for each category its allowed values and default), the cleaning limits, validation metrics, the tuning summary and library versions.

## 8. Inference and the command-line application

The predict command (src/classification/predict.py) loads the saved pipeline and never retrains. It accepts a booking as a JSON file or asks for each field (pressing Enter keeps the training default). Inputs are validated before any prediction:

- missing fields are filled with the training default and reported;
- numbers must be numeric and non-negative, and must respect the same fixed limits used in cleaning (at least 1 adult, ADR above 0 and at most 500, lead time at most 500, at most 2 babies, a stay of 1 to 21 nights, repeated-guest flag 0 or 1);
- text values are matched ignoring capital letters, a wrong value in a fixed field (month, meal, market segment, distribution channel, room type, customer type) is rejected with the valid options and close suggestions, and an unseen agent or company ID only produces a warning;
- all problems are reported together.

The result shows the cancellation probability, the decision threshold, the label (Canceled when the probability is at or above the threshold) and any warnings. Because the threshold is 0.322, a booking with a 33.9% probability is labelled Canceled.

Commands (run from the repository root): baseline, evaluate, tune, threshold, pca, lda, train and predict, for example python main.py predict --task classification --input examples/classification\_booking.json. The model comparison and improvement experiments are run with python -m src.classification.comparison and python -m src.classification.improvement\_experiments.

## 9. Final test-set evaluation

The test set (5,201 bookings, about 1,576 cancellations) was used only once, after the final model and threshold were fixed. Results from Member A's task T9 (outputs/classification/final\_optuna/). The final model is the Optuna-tuned XGBoost selected in T8, with the threshold 0.307 chosen on validation (Part A, sections 6 and 7):

| Split | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Validation | 0.703 | 0.507 | 0.776 | 0.613 | 0.793 | 0.648 |
| Test | 0.709 | 0.514 | 0.770 | 0.617 | 0.793 | 0.642 |

Test confusion matrix: TN 2,475, FP 1,149, FN 362, TP 1,215 (1,215 of 1,577 cancellations caught). ROC and PR curves: final\_optuna/xgboost/roc\_pr\_curves\_test.png. Test F1 is within 0.004 of the validation F1. The random-search XGBoost described in sections 3, 4 and 7 gives the same picture in Member A's T9 run (final/xgboost/): threshold 0.314, test precision 0.512, recall 0.768, F1 0.614, PR-AUC 0.639, within 0.002 of the validation numbers quoted above. The test results of all six models are in Part A, section 7.

## 10. Reproducibility

- Seed 42 for the split, the folds, the search and the models; settings, feature lists, search spaces and the final-model choice are in config.yaml; the split row ids are saved.
- Best parameters and every tuning trial are saved as JSON and CSV files.
- About 84 automated tests cover the split (proportions, no overlap, stratification), the feature builder, the preprocessing (scaler fitted on training data only), the pipeline, tuning, the threshold functions, LDA, the saved model (a reloaded pipeline gives identical probabilities) and prediction input validation. Command: python -m pytest -q.
- Order to regenerate everything: split check, baseline, evaluate, tune, threshold, pca, lda, comparison, train, predict (the README lists the exact commands). Model files are regenerated with the train command and are not in the ZIP.

## 11. Limitations

- The strict features are values taken the day before arrival in the source data, so a small risk of later-updated values remains.
- Duplicate rows were removed because there is no booking ID; identical rows could in principle be real group bookings. This lowered the cancel rate from 42.2% to 30.3%.
- The threshold is chosen on validation, so validation F1 at that threshold is slightly optimistic.
- The lead of XGBoost over Random Forest is small, and the test set is small (5,201 rows).
- At the chosen threshold about half of the flagged bookings are false alarms; this is a deliberate recall-oriented choice.
- Each model was tuned with 25 random trials; the wider XGBoost search suggests more trials would not help.
- Descriptive checks behind the has\_company flag and the previous-history columns, and the exploratory analysis, used all cleaned rows; no choice was tuned on validation or test results.
