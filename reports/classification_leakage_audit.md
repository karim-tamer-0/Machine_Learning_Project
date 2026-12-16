# Classification Leakage Audit (Milestone 2, Member A, T14)

This is the final leakage audit for Task B (IsCanceled). It extends the preliminary audit in Section 4 of `reports/classification_data_report.md` (Milestone 1) with measured evidence, a decision for every candidate column, and a check of every step of the workflow.

The evidence is produced by:

```bash
python -m src.classification.leakage_audit
```

Outputs are in `outputs/classification/leakage_audit/`: `summary.txt`, `single_column_scores.csv` and `.png`, `injection_validation.csv` and `.png`, `repeated_rows.csv` and `process_checks.csv`. The script uses the training and validation sets only. The test set is never scored in this audit.

## 1. Prediction point

The prediction is made **when the booking is created**. That is the earliest moment the hotel can act on it, for example by adjusting overbooking or contacting the guest. A feature is valid only if its value is known at that moment.

The dataset does not store the booking as it looked at creation. Each row was taken on the day before arrival, or when the booking was canceled. So being a booking field does not prove a value was known at creation: some fields are filled in or updated later, and how they change depends on whether the guest cancels.

## 2. How leakage can appear in this task

| Kind | What it means here | Examples |
|---|---|---|
| Direct | The column records the outcome itself | ReservationStatus |
| Timing (indirect) | The value is set or updated after creation, and the way it changes depends on the outcome | ReservationStatusDate, AssignedRoomType, BookingChanges, DaysInWaitingList, RequiredCarParkingSpaces, TotalOfSpecialRequests, DepositType, Country |
| Process | A fitted step or a decision sees rows it should not see | imputation, scaling, encoding, PCA/LDA, tuning, threshold, model selection, repeated bookings across the split |

## 3. Evidence

### 3.1 Each column on its own

Each column alone is fitted on the training set and scored on validation. Numbers use a depth-4 tree, and categories use their training cancel rate. A useful but valid column gives a modest score; a leak gives an almost perfect one.

| Column | Decision | Validation ROC-AUC | Validation PR-AUC |
|---|---|---:|---:|
| ReservationStatus | Drop | **1.000** | **1.000** |
| Days from arrival to ReservationStatusDate (derived) | Drop | **1.000** | **1.000** |
| Agent (strongest strict column) | Strict | 0.657 | 0.400 |
| ReservationStatusDate (raw date) | Drop | 0.652 | 0.446 |
| LeadTime | Strict | 0.633 | 0.393 |
| Country | Relaxed only | 0.613 | 0.392 |
| TotalOfSpecialRequests | Relaxed only | 0.594 | 0.357 |
| Room changed (AssignedRoomType ≠ ReservedRoomType, derived) | Drop | 0.565 | 0.334 |
| BookingChanges | Drop | 0.554 | 0.328 |
| RequiredCarParkingSpaces | Drop | 0.523 | 0.314 |
| DaysInWaitingList | Drop | 0.501 | 0.306 |

The full table for all 30 candidate columns is in `single_column_scores.csv`. A random model scores ROC-AUC 0.5 and PR-AUC 0.303 (the cancel rate).

- **ReservationStatus** is the outcome itself: Canceled and No-Show rows are exactly the IsCanceled = 1 rows.
- **ReservationStatusDate** is an indirect leak. For a canceled booking it is the cancellation date, which is before arrival. For a completed stay it is the check-out date, which is after arrival. Subtracting the arrival date turns it into a perfect predictor, even though the raw date alone looks harmless (0.652).
- The strict columns all score between 0.50 and 0.66. None of them predicts the outcome on its own.

### 3.2 Adding one dropped column to the strict features

Untuned XGBoost, fitted on the training set and scored on validation:

| Features | Validation PR-AUC | Change |
|---|---:|---:|
| Strict only | 0.628 | |
| Strict + ReservationStatus | 1.000 | +0.372 |
| Strict + days from arrival to status date | 1.000 | +0.372 |
| Strict + AssignedRoomType | 0.648 | +0.020 |
| Strict + BookingChanges | 0.636 | +0.008 |
| Strict + RequiredCarParkingSpaces | 0.636 | +0.008 |
| Strict + DaysInWaitingList | 0.627 | −0.001 |

The two status columns would make the model look perfect. The other dropped columns add little, and DaysInWaitingList adds nothing. **They are dropped because of when their values are recorded, not because of how much they help.** A column that leaks only a little still gives a result the hotel could never reproduce at booking time.

### 3.3 Strict vs relaxed features (from T7)

The relaxed list adds four borderline columns to the strict list. Untuned models, 5-fold CV PR-AUC on the training set:

| Model | Strict | Relaxed | Gap |
|---|---:|---:|---:|
| XGBoost | 0.601 | 0.764 | +0.163 |
| Logistic Regression | 0.555 | 0.663 | +0.108 |
| Gaussian Naive Bayes | 0.486 | 0.547 | +0.061 |

Gain from adding each borderline column alone (XGBoost, CV PR-AUC): TotalOfSpecialRequests +0.092, Country +0.077, DepositType +0.012, ArrivalDateYear +0.003.

All reported results use the strict list. The relaxed scores are an upper bound that shows how much the borderline columns would inflate the result.

### 3.4 Cancel rates behind the timing decisions (from the EDA)

| Condition | Bookings | Cancel rate if true | Cancel rate otherwise |
|---|---:|---:|---:|
| RequiredCarParkingSpaces > 0 | 1,847 | 0.0% | 31.4% |
| AssignedRoomType ≠ ReservedRoomType | 5,639 | 5.2% | 33.4% |
| BookingChanges > 0 | 8,429 | 16.8% | 32.9% |
| DaysInWaitingList > 0 | 705 | 39.3% | 30.2% |
| TotalOfSpecialRequests > 0 | 26,387 | 22.2% | 38.7% |
| DepositType = Non Refund | 802 | 97.0% | 29.3% |

Not a single booking with a parking request canceled. A parking space is most likely recorded when the guest arrives, so a canceled booking never gets one. A changed room works the same way: the room is assigned at check-in, which a canceled booking never reaches.

## 4. Decision for every candidate column

| Column | Decision | Reason |
|---|---|---|
| ReservationStatus | Drop | Direct leak: it is the outcome |
| ReservationStatusDate | Drop | Set when the booking reaches its final status; with the arrival date it reveals the outcome perfectly |
| AssignedRoomType | Drop | Assigned at check-in; a changed room means the guest arrived (5.2% vs 33.4% cancel) |
| BookingChanges | Drop | Counted until check-in or cancellation, so it is always 0 at creation |
| DaysInWaitingList | Drop | Known only once the booking is confirmed, after it enters the system |
| RequiredCarParkingSpaces | Drop | Most likely recorded at arrival: 0 of 1,847 bookings with parking canceled |
| TotalOfSpecialRequests | Relaxed only | Requests can be added after creation, so longer-lived bookings collect more |
| DepositType | Relaxed only | The source derives it from payments made before arrival or cancellation |
| Country | Relaxed only | Possibly confirmed or corrected at check-in (our assumption); also filled with an all-data mode in the shared preprocessing |
| ArrivalDateYear | Relaxed only | Not a leak, but a future booking has a year the model never saw |
| LeadTime | Strict | Known at creation (arrival date minus booking date) |
| ArrivalDateMonth, ArrivalDateWeekNumber, ArrivalDateDayOfMonth | Strict | The requested arrival date is part of the booking |
| StaysInWeekendNights, StaysInWeekNights | Strict | Requested length of stay |
| Adults, Children, Babies | Strict | Requested number of guests |
| Meal | Strict | Board type chosen when booking |
| MarketSegment, DistributionChannel | Strict | How the booking was made |
| ReservedRoomType | Strict | The room type requested, unlike the assigned one |
| CustomerType | Strict | Contract type of the booking (transient, group, contract) |
| Agent, Company | Strict | Who made the booking; an unseen ID is handled by the encoder |
| IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled | Strict | The guest's history before this booking |
| ADR | Strict, with a note | A price is quoted at booking; the source computes it from lodging transactions, so it may include later changes |

### Engineered features

The pipeline adds three features with fixed rules, so they learn nothing from the data (`src/features/booking_features.py`):

- `total_nights` = StaysInWeekendNights + StaysInWeekNights
- `total_guests` = Adults + Children + Babies
- `has_company` = 1 if a company is attached; the Company ID itself is dropped

Each one is built only from strict columns of the same row, so it is known at booking time.

## 5. How each step is kept apart from validation and test

| Step | What it learns | Fitted on | How it is enforced |
|---|---|---|---|
| Cleaning | Nothing: removes duplicates and rows past fixed limits (ADR 500, LeadTime 500, 21 nights, 2 babies) | No fitting | `clean_classification` runs before the split |
| Split | Nothing | | 70/20/10 stratified, seed 42, once (`src/data/split.py`) |
| BookingFeatures | Nothing | | Stateless first pipeline step |
| Imputation, one-hot encoding, log1p, scaling | Medians, categories, means and spreads | The training rows (or the training folds in CV) | All inside one sklearn `Pipeline` (`src/classification/pipeline.py`) |
| PCA and LDA | Components, discriminant direction | The training rows or folds | A pipeline step after preprocessing, refitted in every CV fold |
| Tuning (Optuna and random search) | Hyperparameters | 5-fold CV on the training set | The objective is `cross_val_score` on train (`src/classification/optuna_tuning.py`) |
| Decision threshold | One cutoff per model | Validation | Max F1 on validation (0.307 for the selected XGBoost) |
| Model selection | Which model | CV, then validation to break ties | Rule written before comparing; the test set is not an input |
| Final evaluation | Nothing | | Models fitted on train; test scored once for reporting |
| Error analysis | Nothing | | Permutation importance on validation; error tables on test with the model and cutoff already fixed |
| Application | Nothing | | Loads the saved pipeline and trains nothing |

### Automatic checks (13 of 13 passed)

From `process_checks.csv`:

1. Train, validation and test share no rows (36,403 / 10,401 / 5,201).
2. The three parts cover every cleaned row exactly once (52,005).
3. The cancel rate is the same in every part (0.303 / 0.303 / 0.303).
4. No exact duplicate rows remain before the split.
5. The outlier limits are fixed numbers, not learned from the data.
6. The strict list contains no dropped, relaxed-only or target column.
7. BookingFeatures gives the same output whether it is fitted on train or on validation.
8. The scaler's means equal the training-set means, not the all-data means.
9. PCA and LDA sit inside the pipeline: features → prep → reducer → model.
10. The tuning outputs contain CV and validation scores only, no test scores.
11. The model-selection rule uses CV and validation only.
12. The decision cutoff is chosen on validation.
13. The selected model uses the strict features.

## 6. Remaining risks and limitations

1. **Values are snapshots, not the original booking.** LeadTime, ADR, stay lengths and guest counts are the values on the day before arrival. 16.2% of cleaned bookings have at least one recorded change, and some changes may affect these fields. The data has no history of edits, so this cannot be undone.
2. **Repeated bookings across the split.** 10.5% of validation rows and 9.7% of test rows have exactly the same strict features as a training row. These are most likely separate bookings made together, such as group bookings. Their labels agree with the training majority 82% and 81% of the time, so scores may be slightly optimistic. The data has no group or customer ID, so a group-aware split is not possible.
3. **EDA saw all rows.** The EDA and the checks behind `has_company` and the history columns looked at all cleaned rows, including rows that later formed the test set. They were used only to describe the data, and the differences found were large (for example a 12.3% vs 31.2% cancel rate), so the risk is small.
4. **Country** is filled with a mode computed on all the data in the shared preprocessing (24 rows). Country is not in the strict list, so this does not affect the reported results.
5. **Order of work.** The final test evaluation was run for all three Member A models, for reporting. The comparison (T8) was later rerun with the Optuna tuning results, and it picked the same model on CV and validation. Test scores were never an input to any choice.

## 7. Summary

- The reported results use only the 20 strict features, all known when the booking is created.
- Two columns leak the outcome completely: ReservationStatus directly, and ReservationStatusDate once it is compared with the arrival date. Both are dropped, along with four columns that are recorded after creation.
- Four borderline columns are kept out of the reported model. With them, XGBoost's CV PR-AUC would rise from 0.601 to 0.764, a gain the hotel could not reproduce at booking time.
- Every fitted step is inside one pipeline and learns from the training rows only. Tuning uses CV on train, the threshold and tie-breaks use validation, and the test set is used once at the end.
