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
- Submitted commit SHA (Milestone 1): `TO BE FILLED AT SUBMISSION`###########!!PLZ DONT FORGET ME!!###########

## Environment setup

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1      # Windows PowerShell (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Tested with Python 3.13 and scikit-learn 1.2 or newer. Run every command from the repository root.

## Classification (IsCanceled): baselines, Milestone 1

- Prediction point: booking creation time. Features: the "strict" list in `config.yaml`.
- Data: the cleaned shared dataset, split 70% train / 20% validation / 10% test (stratified, seed 42). The test set is not used in Milestone 1.

```bash
python -m src.data.split                                    # check split sizes and save the split indices
python main.py baseline --task classification --model all   # untuned baselines, 5-fold CV on the training set
python main.py evaluate --task classification --model all   # validation metrics and confusion matrices
python -m pytest -q                                         # run all tests
```

Results are written to `outputs/classification/`: `baseline_cv_metrics.csv`, `baseline_validation_metrics.csv`, `confusion_matrix_baseline_*.png` and `splits/split_indices.csv`.

## Regression (Task A, ADR): Milestone 2 models

- Target: `ADR` (average daily rate). Prediction point: booking creation time, so post-booking columns (IsCanceled, ReservationStatus*, AssignedRoomType, BookingChanges, DaysInWaitingList) and the raw Agent/Company IDs are dropped. `HasAgent` and `HasCompany` are retained as repaired binary flags.
- Cleaning: `Regression_M2.py` strips padded text, rebuilds the flags, removes the `ADR > 1000` outlier and duplicates, groups countries outside the fixed top 10 into `Other`, then removes implausible low-ADR labels (`ADR < 11.25`) before splitting. The post-split country regrouping was removed so it cannot create duplicates again.
- Data: 50,473 cleaned rows after the low-ADR filter, split 70% / 15% / 15% (seed 42) into 35,329 train / 7,573 validation / 7,571 test rows, with 52 features plus `ADR` (53 CSV columns). The scaler and one-hot encoder are fitted on the training split only; the test set remains locked.
- Linear Regression: 5-fold CV on train gives R² 0.596 ± 0.010, RMSE 25.10 ± 0.51, MAE 18.91. Validation: MAE 18.62, RMSE 24.82, R² 0.6025. Final locked test (no ADR cap, evaluated once): MAE 18.83, MSE 613.16, RMSE 24.76, R² 0.6063.
- ADR outlier handling: 90 low-ADR rows (`ADR < 11.25`) were removed before splitting. High ADR rows were retained; train-only caps at 350 and 300 were compared on validation/CV and did not beat no-cap beyond noise. See `reports/ADR_outlier_handling_M2.md`.
- Split-change warning: Random Forest, XGBoost, PCA, tuning, and comparison metrics below were produced on the previous split and must be rerun after the low-ADR removal. Only the Linear Regression baseline and ADR cap experiment are current.
- Regularized linear tuning (`GridSearchCV`): Ridge (α=1.0) validation R² 0.6075; Lasso (α=0.01) 0.6073; ElasticNet (α=0.01, l1_ratio=0.9) 0.6067. None improves meaningfully on the OLS baseline.
- Random Forest (`RandomizedSearchCV`): untuned 5-fold CV R² 0.8060, RMSE 17.37, MAE 10.76; validation MAE 10.43, RMSE 16.90, R² 0.8245. Tuned (`n_estimators=157, max_depth=37, max_features=0.5, min_samples_leaf=2, min_samples_split=2`): CV R² 0.8154, RMSE 16.94; validation MAE 10.33, RMSE 16.60, R² 0.8305.
- XGBoost Regressor (`Optuna TPESampler`, 25 trials): untuned 5-fold CV R² 0.8055, RMSE 17.39, MAE 11.59; validation MAE 11.33, RMSE 16.73, R² 0.8279. Tuned (`n_estimators=343, max_depth=10, learning_rate=0.0748, subsample=0.608, colsample_bytree=0.664, min_child_weight=4, reg_lambda=6.741`): CV R² 0.8264, RMSE 16.43; validation MAE 10.45, RMSE 16.03, R² 0.8419.
- Model comparison, selection & final test-set evaluation: selected **Optuna-Tuned XGBoost** by lowest 5-fold training CV RMSE ($16.43 ± 0.37; validation R² 0.8419). Evaluated once on the locked 7,585-row test split: **Test MAE $10.62, MSE 304.92, RMSE $17.46, R² 0.8128**.
- PCA (Linear Regression & Random Forest): the full 51 features score best for both models (LR R² 0.6075; tuned RF R² 0.8305). Keeping 99% of variance (44 components) gives LR R² 0.6060 and tuned RF R² 0.7500; 95% (39 components) gives LR R² 0.5574 and tuned RF R² 0.7363; 80% (29 components) gives LR R² 0.4968 and tuned RF R² 0.6983.
- Reports: `reports/ADR_outlier_handling_M2.md`, `reports/preprocessing_cleanup_and_baseline_fix_for_milestone_2.md`, `reports/regression_data_preparation_report.md`, and `reports/Regression_PCA_Model_analysis.md`.

```bash
python src/Preprocessing/Regression/Regression_M2.py          # rebuild Milestone 2 cleaned data, splits & preprocessor artifact
python main.py baseline --task regression --model linear_regression   # Linear Regression 5-fold CV
python main.py evaluate --task regression --model linear_regression   # validation metrics and residual plot
python main.py tune --task regression --model ridge           # Ridge tuning
python main.py tune --task regression --model lasso           # Lasso tuning
python main.py tune --task regression --model elasticnet      # ElasticNet tuning
python main.py pca --task regression                          # PCA experiments (Linear Regression)
python main.py baseline --task regression --model random_forest       # Random Forest 5-fold CV
python main.py evaluate --task regression --model random_forest       # Random Forest validation metrics
python main.py tune --task regression --model random_forest           # Random Forest tuning
python main.py pca --task regression --model random_forest            # Random Forest + PCA comparison
python main.py baseline --task regression --model xgboost             # XGBoost 5-fold CV
python main.py evaluate --task regression --model xgboost             # XGBoost validation metrics
python main.py tune --task regression --model xgboost                 # XGBoost tuning
python main.py compare --task regression                              # unified comparison, selection & final test evaluation
python main.py predict --task regression                              # saved-artifact ADR prediction (--input bookings.json/.csv)
python -m pytest -q --ignore=tests/test_clustering.py
```

Results go to `outputs/regression/Milestone 2/` (including `comparison/`) and `outputs/regression/pca/`. Active split data is in `src/data/regression_data/Milestone 2/`.

## Clustering (Task C): baseline, Milestone 1

- Analysis point: booking creation time. Input: `outputs/Clustering/kmeans_cleaned_scaled.csv` (made by `src/Preprocessing/Clustering/latestpreprocessingkmeans.py`). Outcome columns (IsCanceled, ReservationStatus*, ADR, AssignedRoomType, BookingChanges, DaysInWaitingList) are not inputs.
- Report: `reports/clustering_milestone1.md`.

```bash
python src/Preprocessing/Clustering/latestpreprocessingkmeans.py  # preprocess H2.csv using paths in .env
python main.py cluster --algorithm kmeans                 # untuned K-Means (k=8), k=2..12 sweep, PCA plot, cluster profile
python main.py cluster --algorithm kmeans --compare       # same baseline on 4 feature representations
python -m pytest -q tests/test_clustering.py
```

The preprocessing script reads `H2_original_dataset` and writes the feature matrix and scaler to `output_clustering_processing`, both configured in `.env` (see `.env.example`).
Results go to `outputs/Clustering/` (`*_v1.*` is the team matrix). The fitted model is saved in `artifacts/clustering/` (git-ignored).
