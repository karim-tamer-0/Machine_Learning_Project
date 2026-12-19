"""
Generic tuned K-Means. K is chosen by the same three-way vote as baseline.
Optuna tunes initialization settings using two objectives: maximize validation
Silhouette and minimize validation distortion. Test data is not used for tuning.
"""
from pathlib import Path
import pandas as pd
import optuna
from kmeans_common import *


import os
from dotenv import load_dotenv
from pathlib import Path
# ============================== SETTINGS ==============================
PROJECT_ROOT = Path(__file__).resolve().parents[3]

ENV_PATH = PROJECT_ROOT / ".env"
load_dotenv(ENV_PATH, override=True)
INPUT_CSV = os.getenv("output_kg_preprocessing")
OUTPUT_DIR = os.getenv("kmeans_tuned_output")

REFERENCE_CSV = os.getenv("reference_kg_preprocessing")

REFERENCE_EXCLUDE = []
RANDOM_STATE = 42
K_VALUES = range(2, 11)
SILHOUETTE_SAMPLE_SIZE = 5000
SCALE_NON_BINARY = False
N_TRIALS = 40
N_INIT_CHOICES = [5, 10, 20, 30]
MAX_ITER_CHOICES = [300, 500, 800]
TOL_CHOICES = [1e-4, 1e-3, 1e-2]
INIT_CHOICES = ["k-means++", "random"]
# --------------------------------------------------------------------



def main():
    out = Path(OUTPUT_DIR)
    if not INPUT_CSV or not OUTPUT_DIR:
        raise ValueError("Set INPUT_CSV and OUTPUT_DIR.")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a new or empty OUTPUT_DIR.")
    X, names, constants = load_data(INPUT_CSV)
    train, val, test = split_data(X, RANDOM_STATE)
    train, val, test, X_all, scaler = scale_data(
        train, val, test, X, SCALE_NON_BINARY
    )

    # Select K exactly as in the baseline.
    rows = []
    for k in K_VALUES:
        if k < 2 or k >= len(train):
            raise ValueError(f"Invalid K={k}.")
        model = make_model(k, RANDOM_STATE)
        model.fit(train)
        m = metrics(model, val, SILHOUETTE_SAMPLE_SIZE, RANDOM_STATE)
        rows.append({"k": k, "train_distortion": distortion(model, train),
                     "val_silhouette": m["silhouette"], "val_dbi": m["dbi"]})
        print(f"Finished K={k}")
    table = pd.DataFrame(rows)
    selected_k, ranked, picks = vote_for_k(table)
    out.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(out/"k_selection.csv", index=False)
    selection_plot(table, selected_k, out/"k_selection.png")

    # Tune K-Means settings at the selected K with multi-objective Optuna.
    def objective(trial):
        init = trial.suggest_categorical("init", INIT_CHOICES)
        n_init = trial.suggest_categorical("n_init", N_INIT_CHOICES)
        max_iter = trial.suggest_categorical("max_iter", MAX_ITER_CHOICES)
        tol = trial.suggest_categorical("tol", TOL_CHOICES)
        model = make_model(selected_k, RANDOM_STATE, n_init, init, max_iter, tol)
        model.fit(train)
        m = metrics(model, val, SILHOUETTE_SAMPLE_SIZE, RANDOM_STATE)
        if pd.isna(m["silhouette"]) or pd.isna(m["dbi"]):
            raise optuna.TrialPruned()
        trial.set_user_attr("validation_dbi", m["dbi"])
        return m["silhouette"], m["distortion"] #recording dbi but optimizing sil and dist

    study = optuna.create_study(
        directions=["maximize", "minimize"], #max sil, min dist
        sampler=optuna.samplers.NSGAIISampler(seed=RANDOM_STATE),
    )
    study.optimize(objective, n_trials=N_TRIALS)
    pareto = study.best_trials
    if not pareto:
        raise RuntimeError("No valid Optuna trials.")

    # Pick among Pareto candidates by equal average rank, not a weighted formula.
    sil_rank = pd.Series([t.values[0] for t in pareto]).rank( 
        ascending=False, method="average"
    )
    dist_rank = pd.Series([t.values[1] for t in pareto]).rank(
        ascending=True, method="average"
    )
    chosen = pareto[int((sil_rank + dist_rank).idxmin())] #equal avg rank selection
    params = chosen.params

    # Fair baseline-vs-tuned comparison on the exact same untouched test set.
    baseline_test_model = make_model(selected_k, RANDOM_STATE)
    baseline_test_model.fit(train)
    baseline_test = metrics(
        baseline_test_model, test, SILHOUETTE_SAMPLE_SIZE, RANDOM_STATE
    )

    tuned_test_model = make_model(
        selected_k, RANDOM_STATE, params["n_init"], params["init"],
        params["max_iter"], params["tol"]
    )
    tuned_test_model.fit(train)
    tuned_test = metrics(
        tuned_test_model, test, SILHOUETTE_SAMPLE_SIZE, RANDOM_STATE
    )
    comparison = pd.DataFrame([
        {"model": "baseline", **baseline_test},
        {"model": "tuned", **tuned_test},
    ])
    comparison.to_csv(out/"test_comparison.csv", index=False)
    study.trials_dataframe().to_csv(out/"optuna_trials.csv", index=False)

    # Final model is refitted on all rows for assignments and profiles.
    final_model = make_model(
        selected_k, RANDOM_STATE, params["n_init"], params["init"],
        params["max_iter"], params["tol"]
    )
    final_model.fit(X_all)
    sizes = final_outputs(X_all, names, final_model, out, RANDOM_STATE,
                          REFERENCE_CSV, REFERENCE_EXCLUDE)
    save_model(out/"kmeans_model.joblib", final_model, scaler, names)

    lines = [
        "K-MEANS TUNED", "=============",
        f"Rows: {len(X):,}", f"Features used: {len(names)}",
        f"Constant columns excluded: {constants}",
        "", f"Selected K: {selected_k}", "K votes:",
        *[f"  {name}: K={k}" for name, k in picks.items()],
        "", f"Selected parameters: {params}",
        f"Valid Optuna trials: {len([t for t in study.trials if t.values is not None])}",
        "", "Held-out test comparison:", comparison.to_string(index=False),
        "", "Cluster sizes:", sizes.to_string(index=False),
        "", "See k_selection.csv, test_comparison.csv and graphs.",
        "Final full-data profiles are descriptive, not test scores."
    ]
    (out/"summary.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(f"\nSelected K={selected_k}; parameters={params}. Results: {out}")


if __name__ == "__main__":
    main()
