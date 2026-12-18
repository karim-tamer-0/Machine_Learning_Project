"""Generic GMM baseline. Works with any numeric feature CSV."""

import warnings
import numpy as np
import pandas as pd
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
OUTPUT_DIR = os.getenv("gmm_baseline_output")

REFERENCE_CSV = os.getenv("reference_kg_preprocessing")


RANDOM_STATE = 42
TEST_FRACTION = 0.20
VALIDATION_FRACTION = 0.15  # Same split proportions as gmm_tuned.py
COMPONENTS = range(2, 16)
COVARIANCE_TYPES = ["diag", "full"]
N_INIT = 3
MAX_ITER = 300
REG_COVAR = 1e-5
SCALE_NON_BINARY = True  # 0/1 columns are always preserved
METRIC_SAMPLE_SIZE = 5000
# ======================================================================

def main():
    from pathlib import Path
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    X, feature_names, reference = load_data(INPUT_CSV, REFERENCE_CSV)
    # Use exactly the same train/validation/test split as the tuned model.
    train_idx, val_idx, test_idx = split_indices(
        len(X), RANDOM_STATE, TEST_FRACTION, VALIDATION_FRACTION
    )

    # Fit preprocessing scaler only on training rows.
    scaler = FeatureScaler(feature_names, SCALE_NON_BINARY).fit(X[train_idx])
    X_train = scaler.transform(X[train_idx])
    X_val = scaler.transform(X[val_idx])

    # Search the same baseline configurations as before.
    # BIC is still recorded, but final selection now uses validation
    # average log-likelihood, matching the tuned model's selection criterion.
    rows, best = [], None
    for k in COMPONENTS:
        for covariance in COVARIANCE_TYPES:
            try:
                model = GaussianMixture(
                    n_components=k, covariance_type=covariance, n_init=N_INIT,
                    max_iter=MAX_ITER, reg_covar=REG_COVAR,
                    random_state=RANDOM_STATE
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(X_train)

                if not model.converged_:
                    continue

                bic = model.bic(X_train)
                val_log_likelihood = float(model.score(X_val))

                rows.append({
                    "components": k,
                    "covariance": covariance,
                    "BIC_train": bic,
                    "validation_average_log_likelihood": val_log_likelihood,
                })

                # Same final selection criterion used by gmm_tuned.py.
                if best is None or val_log_likelihood > best[0]:
                    best = (val_log_likelihood, k, covariance, bic)

            except Exception as exc:
                print(f"Skipped k={k}, covariance={covariance}: {exc}")

    if best is None:
        raise RuntimeError("No GMM candidate converged. Try fewer components or a larger REG_COVAR.")

    pd.DataFrame(rows).sort_values(
        "validation_average_log_likelihood", ascending=False
    ).to_csv(f"{OUTPUT_DIR}/component_sweep.csv", index=False)

    # Refit the selected configuration on train + validation rows,
    # exactly as the tuned model does before its final test evaluation.
    fit_idx = np.concatenate([train_idx, val_idx])
    final_scaler = FeatureScaler(feature_names, SCALE_NON_BINARY).fit(X[fit_idx])
    X_fit = final_scaler.transform(X[fit_idx])
    X_test_scaled = final_scaler.transform(X[test_idx])

    model = GaussianMixture(
        n_components=best[1], covariance_type=best[2], n_init=N_INIT,
        max_iter=MAX_ITER, reg_covar=REG_COVAR, random_state=RANDOM_STATE
    ).fit(X_fit)

    test_labels = model.predict(X_test_scaled)
    metrics = evaluate(X_test_scaled, test_labels, RANDOM_STATE, METRIC_SAMPLE_SIZE)

    # For the saved final clustering and reference profile, refit on all rows.
    final_scaler = FeatureScaler(feature_names, SCALE_NON_BINARY).fit(X)
    X_all = final_scaler.transform(X)
    final_model = GaussianMixture(
        n_components=best[1], covariance_type=best[2], n_init=N_INIT,
        max_iter=MAX_ITER, reg_covar=REG_COVAR, random_state=RANDOM_STATE
    ).fit(X_all)
    labels = final_model.predict(X_all)
    summary = {"selected_by": "highest validation average log-likelihood",
               "validation_average_log_likelihood": best[0], "BIC_train": best[3],
               "components": best[1], "covariance": best[2]}
    save_outputs(OUTPUT_DIR, final_model, final_scaler, X_all, feature_names,
                 reference, labels, metrics, summary)
    print(f"Selected by validation log-likelihood: {best[1]} components / {best[2]} covariance")
    print(f"Test silhouette: {metrics['silhouette']:.4f} | Test DBI: {metrics['davies_bouldin']:.4f}")
    print(f"Saved results to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
