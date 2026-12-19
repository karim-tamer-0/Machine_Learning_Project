"""Generic multi-objective GMM tuning. Requires optuna."""

import warnings
import numpy as np
import pandas as pd
import optuna
from sklearn.mixture import GaussianMixture
from gmm_common import load_data, FeatureScaler, evaluate, save_outputs, split_indices

import os
from dotenv import load_dotenv
from pathlib import Path
# ============================== SETTINGS ==============================
PROJECT_ROOT = Path(__file__).resolve().parents[3]

ENV_PATH = PROJECT_ROOT / ".env"
load_dotenv(ENV_PATH, override=True)
INPUT_CSV = os.getenv("output_kg_preprocessing")
OUTPUT_DIR = os.getenv("gmm_tuned_output")

REFERENCE_CSV = os.getenv("reference_kg_preprocessing")


RANDOM_STATE = 42
TEST_FRACTION = 0.20
VALIDATION_FRACTION = 0.15
N_TRIALS = 60
MAX_ITER = 300
TOL = 1e-3
MIN_COMPONENT_PERCENT = 0.5
SCALE_NON_BINARY = True
METRIC_SAMPLE_SIZE = 5000
# ======================================================================

def main():
    X, feature_names, reference = load_data(INPUT_CSV, REFERENCE_CSV)
    train_idx, val_idx, test_idx = split_indices(
        len(X), RANDOM_STATE, TEST_FRACTION, VALIDATION_FRACTION
    )
    scaler = FeatureScaler(feature_names, SCALE_NON_BINARY).fit(X[train_idx])
    X_train = scaler.transform(X[train_idx])
    X_val = scaler.transform(X[val_idx])

    # Two genuine objectives; no arbitrary weighted equation:
    # maximize validation log-likelihood and validation silhouette.
    def objective(trial):
        params = {
            "n_components": trial.suggest_int("n_components", 2, 15),
            "covariance_type": trial.suggest_categorical(
                "covariance_type", ["full", "diag", "tied", "spherical"]
            ),
            "reg_covar": trial.suggest_float("reg_covar", 1e-6, 1e-2, log=True),
            "n_init": trial.suggest_categorical("n_init", [1, 3, 5]),
            "init_params": trial.suggest_categorical("init_params", ["kmeans", "k-means++"]),
        }
        model = GaussianMixture(
            **params, max_iter=MAX_ITER, tol=TOL, random_state=RANDOM_STATE
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train)
        if not model.converged_:
            raise optuna.TrialPruned() 
        labels = model.predict(X_val)
        counts = np.bincount(labels, minlength=params["n_components"]) #Counts how many data points belong to each cluster.
        if counts.min() / len(labels) * 100 < MIN_COMPONENT_PERCENT:
            raise optuna.TrialPruned()
        X_metric = X_val
        y_metric = labels
        if len(X_metric) > METRIC_SAMPLE_SIZE:
            rng = np.random.default_rng(RANDOM_STATE)
            ix = np.sort(rng.choice(len(X_metric), METRIC_SAMPLE_SIZE, replace=False))
            X_metric, y_metric = X_metric[ix], y_metric[ix]
        if len(np.unique(y_metric)) < 2:
            raise optuna.TrialPruned()
        val_log_likelihood = float(model.score(X_val))
        val_silhouette = float(__import__("sklearn.metrics", fromlist=["silhouette_score"]).silhouette_score(X_metric, y_metric))
        trial.set_user_attr("val_BIC", float(model.bic(X_val)))
        trial.set_user_attr("smallest_cluster_pct", float(counts.min() / len(labels) * 100))
        return val_log_likelihood, val_silhouette

    study = optuna.create_study(
        directions=["maximize", "maximize"], #likelihood and sil
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
    )
    study.optimize(objective, n_trials=N_TRIALS)

    completed = [t for t in study.trials if t.values is not None]
    if not completed:
        raise RuntimeError("No tuning trial completed. Widen the search space or lower MIN_COMPONENT_PERCENT.")
    pareto = study.best_trials
    # Transparent default: among Pareto-optimal candidates, choose highest validation log-likelihood.
    # No weighted combination of metrics is used.
    chosen = max(pareto, key=lambda t: t.values[0])
    trial_rows = []
    for t in completed:
        trial_rows.append({
            "trial": t.number,
            "val_average_log_likelihood": t.values[0],
            "val_silhouette": t.values[1],
            "val_BIC": t.user_attrs.get("val_BIC"), 
            "smallest_cluster_pct": t.user_attrs.get("smallest_cluster_pct"),
            "pareto_optimal": t in pareto,
            **t.params,
        })
    out = __import__("pathlib").Path(OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(trial_rows).sort_values(
        ["pareto_optimal", "val_average_log_likelihood"], ascending=[False, False]
    ).to_csv(out / "tuning_trials.csv", index=False)
    # yl3n abo ml
    # Final evaluation: refit on train + validation, evaluate once on untouched test.
    fit_idx = np.concatenate([train_idx, val_idx])
    final_scaler = FeatureScaler(feature_names, SCALE_NON_BINARY).fit(X[fit_idx])
    X_fit = final_scaler.transform(X[fit_idx])
    X_test = final_scaler.transform(X[test_idx])
    params = dict(chosen.params)
    final_model = GaussianMixture(
        **params, max_iter=MAX_ITER, tol=TOL, random_state=RANDOM_STATE
    ).fit(X_fit)
    test_labels = final_model.predict(X_test)
    metrics = evaluate(X_test, test_labels, RANDOM_STATE, METRIC_SAMPLE_SIZE)

    # Full-data refit is for final cluster assignments and reference profiling only.
    all_scaler = FeatureScaler(feature_names, SCALE_NON_BINARY).fit(X)
    X_all = all_scaler.transform(X)
    all_model = GaussianMixture(
        **params, max_iter=MAX_ITER, tol=TOL, random_state=RANDOM_STATE
    ).fit(X_all)
    labels = all_model.predict(X_all)
    summary = {"selected_by": "Pareto front; highest validation average log-likelihood",
               "validation_average_log_likelihood": chosen.values[0],
               "validation_silhouette": chosen.values[1], **params}
    save_outputs(OUTPUT_DIR, all_model, all_scaler, X_all, feature_names,
                 reference, labels, metrics, summary)
    print(f"Selected: {params['n_components']} components / {params['covariance_type']} covariance")
    print(f"Test silhouette: {metrics['silhouette']:.4f} | Test DBI: {metrics['davies_bouldin']:.4f}")
    print(f"Pareto candidates: {len(pareto)} | Saved results to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
