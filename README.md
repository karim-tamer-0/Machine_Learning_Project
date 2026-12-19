# Machine-Learning-Project
Team 28's Machine Learning Project

## Classification data preparation

```bash
pip install -r requirements.txt
python -m src.data.cleaning   # print the rows removed by each cleaning rule
python -m src.data.eda        # write tables and plots to outputs/classification/
```

```python
from src.data.loader import load_all_models, get_features
from src.data.cleaning import clean_classification

df, report = clean_classification(load_all_models())  # run before the train/test split
numeric, categorical = get_features("strict")         # or "relaxed"
```

## Project links

- GitHub repository: https://github.com/karim-tamer-0/Machine_Learning_Project
- Submitted commit SHA (Milestone 2): `$Format:%H$` (filled in automatically inside the submission ZIP; on GitHub it still shows the placeholder)

### Submission ZIP

Build the ZIP from the committed `main` branch, so it contains exactly the submitted commit:

```bash
git checkout main
git pull
git archive --format=zip --output=Machine_Learning_Project_M2.zip HEAD
```

- Only committed files go in, so `.venv/`, `.env` and local caches are left out.
- `.gitattributes` leaves out trained model files (`*.pkl`, `*.joblib`, `artifacts/`), as the project description requires. Regenerate them with the commands below before the discussion.
- The README inside the ZIP gets the exact commit SHA in place of the Milestone 2 placeholder above.

## Environment setup

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1      # Windows PowerShell (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Tested with Python 3.10 to 3.13 and scikit-learn 1.3 or newer. Run every command from the repository root.

On Linux, if `python` is not found, create the environment with `python3 -m venv .venv`. After activating it (`source .venv/bin/activate`), `python` works.

## Classification (IsCanceled): Milestone 2, Member B

Member B's part of the classification task: the split and pipeline, Random Forest, Decision Tree and MLP, the tuning framework, the decision threshold, LDA, the final saved model and the prediction command.

- Prediction point: booking creation time. Features: the "strict" list in `config.yaml` (20 booking-time columns).
- Data: the cleaned shared dataset (52,005 bookings), split 70% train / 20% validation / 10% test (stratified, seed 42). The test set is used only for the final evaluation.
- Tuning of Member B's models: RandomizedSearchCV, 25 trials, 5-fold CV on the training set, optimizing PR-AUC. The search spaces are in `config.yaml` (classification: tuning: search_spaces).
- Decision threshold: chosen on the validation set and saved with the final model.

```bash
python -m src.data.split                                               # split sizes, saves the row ids
python main.py baseline --task classification --model all              # untuned models, 5-fold CV on the training set
python main.py evaluate --task classification --model all              # validation metrics and confusion matrices
python main.py tune --task classification --model random_forest        # also: decision_tree, mlp
python main.py threshold --task classification --model random_forest   # decision threshold and class weights (any model name)
python main.py lda --task classification                               # original vs PCA vs LDA vs PCA then LDA features
python -m src.classification.improvement_experiments                   # feature and encoding experiments
python main.py train --task classification                             # fit the final model and save it
python main.py predict --task classification --input examples/classification_booking.json
python -m pytest -q --ignore=tests/test_clustering.py
```

The final model is set in `config.yaml` (classification: final: model). `train` fits it on the training set only, chooses the decision threshold on the validation set and saves `artifacts/classification/final_pipeline.joblib` and `final_metadata.json`. These files are not part of the ZIP, so run `train` first on a new machine. `predict` loads them, checks the input (valid categories, allowed ranges; missing fields get the training defaults) and never retrains. Leave out `--input` to answer the prompts (Enter keeps the default). These files are separate from the `.pkl` files created by Member A's `live_predict save`.

Results of Member B's part are written to `outputs/classification/`:

| Content | Files |
|---|---|
| Split | `splits/split_indices.csv` |
| Untuned baselines | `baseline_cv_metrics.csv`, `baseline_validation_metrics.csv`, `confusion_matrix_baseline_<model>.png` |
| Tuning | `tuning/<model>_best.json`, `tuning/<model>_cv_results.csv` |
| Decision threshold and class weights | `threshold_<model>.csv`, `threshold_curve_<model>_*.png` |
| LDA | `lda/` |
| Feature and encoding experiments | `improvement_experiments.csv` |

Member B's code:

| File | Purpose |
|---|---|
| `src/data/split.py` | Stratified train / validation / test split and CV folds |
| `src/features/booking_features.py` | Stateless features: `has_company`, `total_nights`, `total_guests` |
| `src/Preprocessing/Classification.py` | Scaled and unscaled preprocessing |
| `src/classification/pipeline.py` | Full pipeline: features, preprocessing, optional PCA or LDA, model |
| `src/classification/baseline.py`, `evaluate_baseline.py` | Model registry, untuned CV, validation evaluation |
| `src/classification/tuning.py` | RandomizedSearchCV driven by `config.yaml` |
| `src/classification/threshold.py` | Decision threshold and class-weight experiment |
| `src/classification/lda.py` | Original vs PCA vs LDA comparison |
| `src/classification/improvement_experiments.py` | Feature and encoding experiments |
| `src/classification/final_model.py`, `predict.py` | Train and save the final model; validated predictions |

## Classification (IsCanceled): Milestone 2, Member A

```bash
python -m src.classification.optuna_tuning                          # Optuna tuning: LR, Gaussian NB, XGBoost
python -m src.classification.comparison --tuning optuna             # T8: compare all six models, select one
python -m src.classification.final_evaluation --tuning optuna       # T9: CV, validation and final test results, all six models
python -m src.classification.error_analysis                         # T9: feature importance and error analysis
python -m src.classification.leakage_audit                          # T14: leakage evidence and process checks
streamlit run app/classification.py                                 # T13: classification page (results + prediction)
streamlit run app/regression.py                                     # Task A: ADR regression page (results + prediction)
```

The page reads the saved results in `outputs/classification/` and predicts with the saved final pipeline; it trains nothing.

Live prediction with the six saved models: Member A's Logistic Regression, Gaussian NB and XGBoost (Optuna settings) and Member B's Random Forest, Decision Tree and MLP (random-search settings):

```bash
python -m src.classification.live_predict save                                # fit on train, threshold on validation, save artifacts/classification/*.pkl
python -m src.classification.live_predict predict --input new_bookings.csv    # predict a new CSV or Excel file
```

- `save` takes about 20 seconds. The `.pkl` files are git-ignored and must be created on the demo computer.
- `predict` writes every booking's probability and 0/1 prediction for each model to `artifacts/classification/predictions/`. If the file has an `IsCanceled` column, it also prints each model's accuracy, precision, recall, F1, ROC-AUC, PR-AUC and confusion matrix.
- The file needs the 20 strict columns in the hotel data's format; extra columns are ignored. Raw text (padding, `NULL` agents) is handled, and missing values are filled with the training medians or most common values.
- The page's Predict tab does the same: one booking through a form, or a whole file through an upload.

## Regression (Task A, ADR): Milestone 2 models

- Target: `ADR` (average daily rate). Prediction point: booking creation time, so post-booking columns (IsCanceled, ReservationStatus*, AssignedRoomType, BookingChanges, DaysInWaitingList) and the raw Agent/Company IDs are dropped. `HasAgent` and `HasCompany` are retained as repaired binary flags.
- Cleaning: `Regression_M2.py` strips padded text, rebuilds the flags, removes the `ADR > 1000` outlier and duplicates, groups countries outside the fixed top 10 into `Other`, then removes implausible low-ADR labels (`ADR < 11.25`) before splitting. The post-split country regrouping was removed so it cannot create duplicates again.
- Data: 50,473 cleaned rows after the low-ADR filter, split 70% / 15% / 15% (seed 42) into 35,329 train / 7,573 validation / 7,571 test rows, with 57 features plus `ADR` (58 CSV columns) after selecting engineered groups B+D. The cleaned CSV has 30 columns. The scaler and one-hot encoder are fitted on the training split only; the test set remains locked.
- Linear Regression (OLS baseline): 5-fold CV on train gives MAE 18.46 ± 0.21, RMSE 24.71 ± 0.53, R² 0.6086. Validation: MAE 18.13, MSE 594.57, RMSE 24.38, R² 0.6164.
- ADR outlier handling: 90 low-ADR rows (`ADR < 11.25`) were removed before splitting. High ADR rows were retained; train-only caps at 350 and 300 were compared on validation/CV and did not beat no-cap beyond noise. See `reports/ADR_outlier_handling_M2.md`.
- Feature engineering (`B+D` active): 57 predictors (52 base predictors, including `MarketSegment_Undefined`, + 5 engineered B+D columns: `arrival_dow`, `arrival_dayofyear`, `arrival_is_weekend`, `booking_month`, `booking_dow`). Groups A and C remain available behind `M2_FEATURE_GROUPS`. Preprocessor and model artifacts are Git-ignored; regenerate preprocessing artifacts with `python src/Preprocessing/Regression/Regression_M2.py`. See `reports/ADR_feature_engineering_M2.md`.
- Regularized linear tuning (`GridSearchCV`, 5-fold CV): Ridge (`alpha=0.001`) validation RMSE 24.3839, R² 0.6164 (effectively identical to OLS); Lasso (`alpha=0.01`) RMSE 24.7164, R² 0.6058; ElasticNet (`alpha=0.01, l1_ratio=0.9`) RMSE 24.8099, R² 0.6029. None improves on the OLS baseline.
- Random Forest (`RandomizedSearchCV`, 15 iterations): untuned 5-fold CV R² 0.8156, RMSE 16.96, MAE 10.54; validation MAE 10.08, RMSE 16.60, R² 0.8222. Tuned (`n_estimators=157, max_depth=37, max_features=0.5, min_samples_leaf=2, min_samples_split=2`): CV R² 0.8246, RMSE 16.54, MAE 10.40; validation MAE 9.96, RMSE 16.23, R² 0.8300. Separate Random Forest PCA (`src/regression/random_forest_pca.py`): original 57 features score best (tuned validation R² 0.8300, RMSE 16.23); PCA drops tuned validation R² to 0.7408 at 99% (47 components), 0.7291 at 95% (42 components), 0.6961 at 90% (37 components), and 0.6877 at 80% (31 components).
- XGBoost Regressor (`Optuna TPESampler`, 60 trials): untuned 5-fold CV R² 0.8159, RMSE 16.95, MAE 11.23; validation MAE 10.75, RMSE 16.39, R² 0.8267. Tuned (`n_estimators=474, max_depth=10, learning_rate=0.0651, subsample=0.780, colsample_bytree=0.539, min_child_weight=8, reg_alpha=0.923, reg_lambda=4.577, gamma=1.726`): CV R² 0.8390, RMSE 15.84 ± 0.68, MAE 10.25; validation MAE 9.78, RMSE 15.51, R² 0.8447.
- Model comparison, selection & final test-set evaluation: selected **Optuna-Tuned XGBoost** by lowest 5-fold training CV RMSE ($15.84 ± 0.68; no other model within 1 CV SD). Evaluated once on the locked 7,571-row B+D test split: **Test MAE $10.10, MSE 240.45, RMSE $15.51, R² 0.8456**.
- Baseline Linear Regression PCA: `src/regression/pca_regression.py`. On the 57-feature B+D matrix, no PCA is best for Linear Regression (validation RMSE 24.3839, R² 0.6164); PCA at 99% (33 components) gives 27.5892 and 0.5089, and PCA at 95% (23 components) gives 29.7762 and 0.4279. PCA is a sensitivity/visualization check, not the recommended representation. See `reports/regression_pca.md`.
- Reports: `reports/ADR_outlier_handling_M2.md`, `reports/preprocessing_cleanup_and_baseline_fix_for_milestone_2.md`, `reports/regression_data_preparation_report.md`, `reports/regression_pca.md`, and `reports/regression_baselines_B+D_M2.md`.

```bash
python src/Preprocessing/Regression/Regression_M2.py          # rebuild Milestone 2 cleaned data, splits & preprocessor artifact
python main.py baseline --task regression --model linear_regression   # Linear Regression 5-fold CV
python main.py evaluate --task regression --model linear_regression   # validation metrics and residual plot
python main.py tune --task regression --model ridge           # Ridge tuning
python main.py tune --task regression --model lasso           # Lasso tuning
python main.py tune --task regression --model elasticnet      # ElasticNet tuning
python main.py pca --task regression                          # baseline Linear Regression PCA
python main.py baseline --task regression --model random_forest       # Random Forest 5-fold CV
python main.py evaluate --task regression --model random_forest       # Random Forest validation metrics
python main.py tune --task regression --model random_forest           # Random Forest tuning
python main.py pca --task regression --model random_forest            # Hamzah's separate Random Forest PCA
python main.py baseline --task regression --model xgboost             # XGBoost 5-fold CV
python main.py evaluate --task regression --model xgboost             # XGBoost validation metrics
python main.py tune --task regression --model xgboost                 # XGBoost tuning
python main.py compare --task regression                              # unified comparison, selection & final test evaluation
python main.py predict --task regression                              # saved-artifact ADR prediction (--input bookings.json/.csv)
python -m pytest -q --ignore=tests/test_clustering.py
```

Model results go to `outputs/regression/Milestone 2/` (including `comparison/`). Baseline Linear Regression PCA outputs go to `outputs/regression/pca/`; Hamzah's Random Forest PCA comparison stays in `outputs/regression/Milestone 2/`. Active split data is in `src/data/regression_data/Milestone 2/`.

## Clustering (Task C): K-Means, GMM, and Agglomerative

The clustering experiments group hotel bookings using K-Means, Gaussian Mixture Models (GMM), and agglomerative hierarchical clustering. Run commands from the repository root.

### Prepare data for K-Means and GMM

Copy `.env.example` to `.env` and check that `H2_original_dataset` points to `data/H2.csv`. The shared preprocessing step creates the feature matrix and its row-aligned reference data:

```bash
python -m src.Preprocessing.Clustering.kg_preprocessing
```

K-Means and GMM use the prepared feature matrix configured by `output_kg_preprocessing`. The reference CSV configured by `reference_kg_preprocessing` is for interpreting clusters only; do not use it as model input. The matrix excludes outcome/post-booking fields such as `IsCanceled`, `ADR`, and reservation status fields. Missing `Children` values are filled with zero, and `Babies` contributes to the merged children feature.

### Run K-Means

```bash
python src\clustering\kmeans\kmeans_baseline.py
python src\clustering\kmeans\kmeans_tuned.py
```

The baseline selects K using distortion, validation Silhouette, and Davies–Bouldin. The tuned run uses Optuna to tune K-Means settings at the selected K. Set `kmeans_baseline_output` and `kmeans_tuned_output` in `.env` to choose their separate output directories.

### Run GMM

```bash
python src\clustering\gmm\gmm_baseline.py
python src\clustering\gmm\gmm_tuned.py
```

The baseline searches component counts and covariance types, selecting by validation log-likelihood. The tuned run uses multi-objective Optuna search. Set `gmm_baseline_output` and `gmm_tuned_output` in `.env` to choose their separate output directories.

### Run Agglomerative clustering

Agglomerative clustering has its own preprocessing pipeline and does not use the K-Means/GMM feature matrix:

```bash
python -m src.Preprocessing.Clustering.agglomerative_preprocessing
python -m src.clustering.agglomerative_pipeline
```

The pipeline runs baseline, grid search, representation ablations, diagnostics, stability analysis, and final artifact generation. It uses a fixed 10,000-booking sample for the hierarchical distance calculations. Preprocessed data and results are written under `outputs/Clustering/agglomerative/`; model artifacts are written under `artifacts/clustering/agglomerative/`.

K-Means and GMM results are written to the output directories configured in `.env` (by default, under `outputs/Clustering/`). Run the clustering tests with:

```bash
python -m pytest -q tests/test_clustering.py tests/test_agglomerative_clustering.py tests/test_agglomerative_preprocessing.py tests/test_agglomerative_downstream.py
```

See [reports/clustering_phase2.md](reports/clustering_phase2.md) for the K-Means/GMM results and [reports/agglomerative_spec.md](reports/agglomerative_spec.md) for the agglomerative experiment specification.

