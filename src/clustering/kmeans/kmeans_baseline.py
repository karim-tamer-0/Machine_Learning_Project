"""
Generic K-Means baseline. Select K by voting across distortion elbow,
validation Silhouette and validation Davies-Bouldin.
"""
"""train data is used to choose k
validation data used to run different k
test data is used to give scores to chosen k
full data to produce output """


from pathlib import Path
import pandas as pd
from kmeans_common import *

import os
from dotenv import load_dotenv
from pathlib import Path
# ============================== SETTINGS ==============================
PROJECT_ROOT = Path(__file__).resolve().parents[3]

ENV_PATH = PROJECT_ROOT / ".env"
load_dotenv(ENV_PATH, override=True)
INPUT_CSV = os.getenv("output_kg_preprocessing")
OUTPUT_DIR = os.getenv("kmeans_baseline_output")

REFERENCE_CSV = os.getenv("reference_kg_preprocessing")


REFERENCE_EXCLUDE = []   # Optional reference columns to omit from profiles.
RANDOM_STATE = 42
K_VALUES = range(2, 11)
N_INIT = 10
MAX_ITER = 300
TOL = 1e-4
SILHOUETTE_SAMPLE_SIZE = 5000
SCALE_NON_BINARY = False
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

    rows = []
    for k in K_VALUES:
        if k < 2 or k >= len(train):
            raise ValueError(f"Invalid K={k}.")
        model = make_model(k, RANDOM_STATE, N_INIT, "k-means++", MAX_ITER, TOL)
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

    # Untouched test evaluation.
    test_model = make_model(selected_k, RANDOM_STATE, N_INIT,
                            "k-means++", MAX_ITER, TOL)
    test_model.fit(train)
    test_metrics = metrics(test_model, test, SILHOUETTE_SAMPLE_SIZE, RANDOM_STATE)

    # Final descriptive model and cluster profiles use all rows.
    final_model = make_model(selected_k, RANDOM_STATE, N_INIT,
                             "k-means++", MAX_ITER, TOL)
    final_model.fit(X_all)
    sizes = final_outputs(X_all, names, final_model, out, RANDOM_STATE,
                          REFERENCE_CSV, REFERENCE_EXCLUDE)
    save_model(out/"kmeans_model.joblib", final_model, scaler, names)

    lines = [
        "K-MEANS BASELINE", "================",
        f"Rows: {len(X):,}", f"Features used: {len(names)}",
        f"Constant columns excluded: {constants}",
        "", f"Selected K: {selected_k}", "K votes:",
        *[f"  {name}: K={k}" for name, k in picks.items()],
        "", "Held-out test metrics:",
        f"  Silhouette: {test_metrics['silhouette']:.4f}",
        f"  Davies-Bouldin: {test_metrics['dbi']:.4f}",
        f"  Distortion: {test_metrics['distortion']:.4f}",
        "", "Cluster sizes:", sizes.to_string(index=False),
        "", "See k_selection.csv and k_selection.png for the K comparison.",
        "Final full-data profiles are descriptive, not test scores."
    ]
    (out/"summary.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(f"\nSelected K={selected_k}. Results: {out}")


if __name__ == "__main__":
    main()
