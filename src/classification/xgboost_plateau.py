"""Plateau check for XGBoost tuning (Member A, Milestone 2).

The regular search tried 25 settings. This one tries 60 in a wider space (more trees,
deeper trees, lower learning rates, and two extra regularisation settings: reg_alpha and
gamma). If the best score barely moves, tuning has reached a plateau: the model is limited
by the information in the features, not by its settings.

Same protocol as the regular search: 5-fold CV on the TRAINING set, optimising PR-AUC.
Both best settings are then refitted on train and scored once on the VALIDATION set.
The test set is never loaded here.

Run from the repo root:   python -m src.classification.xgboost_plateau
"""
import json

import numpy as np
import pandas as pd

from src.classification.baseline import baseline_models
from src.classification.evaluate_baseline import evaluate_on_validation
from src.classification.pipeline import build_pipeline
from src.classification.tuning import save_tuning_result, tune_model
from src.data.eda import BLUE, GRAY, _save, plt
from src.data.loader import PROJECT_ROOT, load_config
from src.data.split import get_cv, load_classification_split

NAME = "xgboost_wide"     # file names of the wider search: tuning/xgboost_wide_*


def running_best(scores):
    """Best score found so far after each trial, e.g. [0.50, 0.58, 0.55] -> [0.50, 0.58, 0.58]."""
    return np.maximum.accumulate(np.asarray(scores, dtype=float))


def tuned_xgboost_pipeline(params, config):
    """Untuned XGBoost from the registry, set to the given best parameters."""
    model, scaled = baseline_models(config["seed"])["xgboost"]
    return build_pipeline(model, "strict", scale=scaled, config=config).set_params(**params)


def plot_plateau(trial_scores, original_best, original_std, n_original, out_dir):
    """Every trial's score (dots), the best so far (line), and the first search's best
    with a grey band of one fold std around it."""
    trials = np.arange(1, len(trial_scores) + 1)
    best = running_best(trial_scores)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.axhspan(original_best - original_std, original_best + original_std, color=GRAY, alpha=0.12, lw=0)
    ax.axhline(original_best, color=GRAY, linestyle="--", linewidth=1)
    ax.text(len(trials) + 0.5, original_best, f"first search: {original_best:.3f}\n"
            f"(band = ± 1 fold std)", va="center", color=GRAY, fontsize=9)
    ax.scatter(trials, trial_scores, s=14, color=GRAY, alpha=0.6, label="Each setting tried")
    ax.plot(trials, best, color=BLUE, linewidth=2, label="Best so far")
    ax.text(len(trials), best[-1] - 0.004, f"best: {best[-1]:.3f}", ha="right", va="top",
            color=BLUE, fontsize=9)
    ax.set_xlim(0, len(trials) + 14)
    ax.set_ylim(max(0, min(trial_scores) - 0.02), max(best[-1], original_best + original_std) + 0.02)
    ax.set_xlabel(f"Setting tried (wider search, {len(trials)} trials; first search had {n_original})")
    ax.set_ylabel("CV PR-AUC (5-fold, training set)")
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("XGBoost tuning has plateaued: a wider, longer search finds the same score")
    _save(fig, out_dir, "xgboost_plateau.png")


def run_plateau_check():
    config = load_config()
    settings = config["classification"]["plateau_check"]
    out_dir = PROJECT_ROOT / config["classification"]["output_dir"] / "tuning"
    seed = config["seed"]

    # 1. the wider random search (Member B's tune_model): 5-fold CV PR-AUC on the training set
    X_train, X_val, _, y_train, y_val, _ = load_classification_split("strict", config)
    model, scaled = baseline_models(seed)["xgboost"]
    pipeline = build_pipeline(model, "strict", scale=scaled, config=config)
    result = tune_model(NAME, pipeline, X_train, y_train, get_cv(config), settings["search_space"],
                        settings["n_iter"], config["classification"]["tuning"]["scoring"],
                        seed, scaled=scaled)
    save_tuning_result(result, NAME, out_dir, seed)

    # 2. compare the first search's best with the wider search's best, on CV and validation
    original = json.loads((out_dir / "xgboost_best.json").read_text(encoding="utf-8"))
    original_cv = pd.read_csv(out_dir / "xgboost_cv_results.csv")
    searches = [
        {"search": "first search", "params": original["best_params"], "n_trials": original["n_iter"],
         "cv_pr_auc_mean": original["metrics"]["cv_pr_auc_mean"],
         "cv_pr_auc_std": original["metrics"]["cv_pr_auc_std"]},
        {"search": "wider search", "params": result["best_params"], "n_trials": settings["n_iter"],
         "cv_pr_auc_mean": result["row"]["cv_pr_auc_mean"],
         "cv_pr_auc_std": result["row"]["cv_pr_auc_std"]},
    ]
    rows = []
    for search in searches:
        fitted = tuned_xgboost_pipeline(search["params"], config).fit(X_train, y_train)
        metrics, _ = evaluate_on_validation(fitted, X_val, y_val)
        row = {k: search[k] for k in ("search", "n_trials", "cv_pr_auc_mean", "cv_pr_auc_std")}
        for metric, value in metrics.items():
            row[f"val_{metric}"] = value
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["cv_gain_over_first"] = summary["cv_pr_auc_mean"] - summary["cv_pr_auc_mean"].iloc[0]
    summary.to_csv(out_dir / "xgboost_plateau_summary.csv", index=False)

    trial_scores = result["cv_results"]["mean_test_pr_auc"].to_numpy()
    plot_plateau(trial_scores, original["metrics"]["cv_pr_auc_mean"],
                 original["metrics"]["cv_pr_auc_std"], len(original_cv), out_dir)

    print("best params:", result["best_params"])
    print(summary.round(4).T.to_string())
    print("saved:", out_dir)
    return summary


if __name__ == "__main__":
    run_plateau_check()
