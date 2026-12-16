"""Model comparison and selection for the classification task (Member A, Milestone 2, T8).

All six models (Logistic Regression, Gaussian Naive Bayes, XGBoost, Random Forest,
Decision Tree, MLP) are compared in ONE run under the same protocol, untuned and tuned:
    - the same strict features, the same split and the same 5-fold CV on the TRAINING set
    - each model with its own preprocessing (scaled for linear, Naive Bayes and MLP models;
      unscaled for tree models), built by the shared pipeline
    - tuned = the best parameters saved by the tuning step:
        --tuning random  (default): random search, tuning/<model>_best.json
        --tuning optuna:            Optuna, tuning_optuna/<model>_best.json; a model with no
                                    Optuna result keeps its random-search result, and the
                                    tuning_method column says which one was used
    - each configuration is then fitted on train and scored once on the VALIDATION set

Selection criterion (CV and validation only; the test set is never loaded here):
    1. highest mean CV PR-AUC
    2. configurations within one standard deviation of the best are treated as tied;
       among those, the highest validation PR-AUC wins
    3. a remaining tie goes to the faster model (fit time per fold)

The decision threshold of the selected model is then chosen on the validation set with
Member B's threshold experiment (src/classification/threshold.py), used as is.

Outputs: comparison/ (random search) or comparison_optuna/ (Optuna).

Run from the repo root:
    python -m src.classification.comparison
    python -m src.classification.comparison --tuning optuna
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from src.classification.baseline import baseline_models, run_cv
from src.classification.evaluate_baseline import evaluate_on_validation
from src.classification.pipeline import build_pipeline
from src.classification.threshold import (best_f1_threshold, load_tuned_pipeline,
                                          metrics_at_threshold, run_threshold_experiment)
from src.data.eda import BLUE, GRAY, _save, plt
from src.data.loader import PROJECT_ROOT, load_config
from src.data.split import get_cv, load_classification_split

# which team member built each model (shown in the table)
OWNERS = {"logistic_regression": "A", "gaussian_nb": "A", "xgboost": "A",
          "random_forest": "B", "decision_tree": "B", "mlp": "B"}
THRESHOLD_RULE = "max F1 on validation"
CRITERION = ("Highest mean CV PR-AUC (5-fold, training set). Configurations within one CV "
             "standard deviation of the best are tied; among them the highest validation "
             "PR-AUC wins, then the faster fit. The test set is not used.")
# where each tuning method saved its best settings, and how to name it in the table
TUNING_FOLDERS = {"random": "tuning", "optuna": "tuning_optuna"}
METHOD_LABELS = {"random": "random search", "optuna": "Optuna"}


def tuning_source(name, tuning, out_root):
    """Where the tuned parameters of `name` come from: (folder, method, saved best result).
    With 'optuna', a model that has no Optuna result falls back to its random-search result."""
    folder = out_root / TUNING_FOLDERS[tuning]
    method = tuning
    if not (folder / f"{name}_best.json").exists():
        folder, method = out_root / TUNING_FOLDERS["random"], "random"
    best = json.loads((folder / f"{name}_best.json").read_text(encoding="utf-8"))
    return folder, METHOD_LABELS[method], best


def tuning_effort(best):
    """(trials, seconds) from a saved result; random search and Optuna store them differently."""
    if "n_trials" in best:
        return best["n_trials"], best["tuning_time_s"]
    return best["n_iter"], best["metrics"]["total_time_s"]


def describe_params(params):
    """Short readable text for a parameter dict, with the 'model__' prefix dropped."""
    if not params:
        return "library defaults"
    parts = []
    for key, value in params.items():
        if isinstance(value, float):
            value = f"{value:.4g}"
        parts.append(f"{key.removeprefix('model__')}={value}")
    return ", ".join(parts)


def evaluate_configuration(name, config_label, pipeline, scaled, params, X_train, y_train,
                           X_val, y_val, cv):
    """One row: CV on train, then a fit on train scored on validation."""
    # 1. 5-fold CV on the training set (mean and std of every metric)
    row = run_cv(name, pipeline, X_train, y_train, cv, scaled=scaled)
    row["config"] = config_label
    # 2. fit once on the whole training set, and time it
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    row["train_fit_time_s"] = time.perf_counter() - start
    # 3. score that fitted model on validation; keys get a "val_" prefix (pr_auc -> val_pr_auc)
    metrics, _ = evaluate_on_validation(pipeline, X_val, y_val)
    for metric, value in metrics.items():
        row[f"val_{metric}"] = value
    row["owner"] = OWNERS.get(name, "")
    row["params"] = describe_params(params)
    return row


def select_model(table):
    """Apply the selection criterion. Returns (selected row, table with rank and tie flag)."""
    # 1. rank every configuration by mean CV PR-AUC, best first
    ranked = table.sort_values("cv_pr_auc_mean", ascending=False).reset_index(drop=True)
    best = ranked.iloc[0]
    # 2. anything within one CV standard deviation of the best counts as a tie
    #    (the difference is smaller than the noise between folds)
    tie_line = best["cv_pr_auc_mean"] - best["cv_pr_auc_std"]
    ranked["tied_with_best"] = ranked["cv_pr_auc_mean"] >= tie_line
    # 3. among the tied ones: highest validation PR-AUC first, then the fastest fit
    tied = ranked[ranked["tied_with_best"]]
    tied = tied.sort_values(["val_pr_auc", "fit_time_per_fold_s"], ascending=[False, True])
    winner = tied.index[0]
    ranked["selected"] = False
    ranked.loc[winner, "selected"] = True
    ranked.insert(0, "cv_rank", np.arange(1, len(ranked) + 1))
    return ranked.loc[winner], ranked


def plot_comparison(table, selected_name, out_dir):
    """Baseline -> tuned CV PR-AUC per model, with the fold std as whiskers.
    Each model gets one line: a hollow dot (untuned) joined to a filled dot (tuned).
    The shaded band marks the tie zone (within one std of the best)."""
    tuned = table[table["config"] == "tuned"].sort_values("cv_pr_auc_mean")
    base = table[table["config"] == "baseline"].set_index("model")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    best = tuned["cv_pr_auc_mean"].max()
    best_std = tuned.loc[tuned["cv_pr_auc_mean"].idxmax(), "cv_pr_auc_std"]
    ax.axvspan(best - best_std, best, color=BLUE, alpha=0.08, lw=0)
    for i, (_, r) in enumerate(tuned.iterrows()):
        b = base.loc[r["model"]]
        color = BLUE if r["model"] == selected_name else GRAY
        ax.plot([b["cv_pr_auc_mean"], r["cv_pr_auc_mean"]], [i, i], color=GRAY, linewidth=1.2, alpha=0.6)
        ax.scatter(b["cv_pr_auc_mean"], i, s=36, facecolor="white", edgecolor=GRAY, zorder=3)
        ax.errorbar(r["cv_pr_auc_mean"], i, xerr=r["cv_pr_auc_std"], fmt="o", color=color,
                    markersize=7, capsize=3, zorder=4)
        ax.text(max(r["cv_pr_auc_mean"], b["cv_pr_auc_mean"]) + r["cv_pr_auc_std"] + 0.006, i,
                f"{b['cv_pr_auc_mean']:.3f} → {r['cv_pr_auc_mean']:.3f}", va="center",
                color=color, fontsize=9, fontweight="bold" if color == BLUE else "normal")
    ax.set_yticks(range(len(tuned)), [f"{m} ({OWNERS.get(m, '')})" for m in tuned["model"]])
    ax.set_xlim(0.35, 0.72)
    ax.set_xlabel("CV PR-AUC (5-fold, training set)   ○ untuned   ● tuned (± 1 fold std)\n"
                  "shaded band = within one std of the best (counts as a tie)")
    ax.set_title(f"{selected_name} is selected: highest tuned CV PR-AUC")
    _save(fig, out_dir, "model_comparison.png")


def validation_threshold(pipeline, X_train, y_train, X_val, y_val):
    """Max-F1 cutoff on the validation set for a pipeline fitted on train (Member B's rule).
    predict_proba gives two columns (not canceled, canceled); [:, 1] keeps P(canceled)."""
    pipeline.fit(X_train, y_train)
    proba = pipeline.predict_proba(X_val)[:, 1]
    threshold, _ = best_f1_threshold(y_val, proba)
    return metrics_at_threshold(y_val, proba, threshold)


def run_comparison(tuning="random"):
    config = load_config()
    seed = config["seed"]
    out_root = PROJECT_ROOT / config["classification"]["output_dir"]
    out_dir = out_root / ("comparison" if tuning == "random" else f"comparison_{tuning}")
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_val, _, y_train, y_val, _ = load_classification_split("strict", config)
    cv = get_cv(config)

    # Every model twice: untuned ("baseline", library defaults) and tuned (best saved settings).
    # `scaled` says whether the model needs scaled inputs (LR, NB, MLP) or not (trees).
    rows, sources = [], {}
    for name, (model, scaled) in baseline_models(seed).items():
        tuning_dir, method, best = tuning_source(name, tuning, out_root)
        sources[name] = (tuning_dir, best)
        baseline = build_pipeline(model, "strict", scale=scaled, config=config)
        row = evaluate_configuration(name, "baseline", baseline, scaled, {},
                                     X_train, y_train, X_val, y_val, cv)
        row["tuning_method"] = "none"
        rows.append(row)
        tuned = load_tuned_pipeline(name, config, tuning_dir=tuning_dir)
        row = evaluate_configuration(name, "tuned", tuned, scaled, best["best_params"],
                                     X_train, y_train, X_val, y_val, cv)
        row["tuning_method"] = method
        row["tuning_trials"], row["tuning_time_s"] = tuning_effort(best)
        rows.append(row)
        print(f"done: {name} (tuned with {method})")

    table = pd.DataFrame(rows)
    selected, ranked = select_model(table)
    columns = ["cv_rank", "model", "owner", "config", "tuning_method", "preprocessing", "params",
               "cv_pr_auc_mean", "cv_pr_auc_std", "cv_roc_auc_mean", "cv_f1_mean",
               "cv_recall_mean", "cv_precision_mean", "cv_accuracy_mean", "train_f1_mean",
               "val_pr_auc", "val_roc_auc", "val_f1", "val_recall", "val_precision",
               "val_accuracy", "fit_time_per_fold_s", "train_fit_time_s", "tuning_trials",
               "tuning_time_s", "tied_with_best", "selected"]
    ranked[columns].to_csv(out_dir / "model_comparison.csv", index=False)

    # Decision cutoff of the selected model: the probability above which we say "canceled",
    # chosen to give the best F1 on the validation set (never on the test set).
    tuning_dir, best = sources[selected["model"]]
    if tuning == "random":
        thresholds = run_threshold_experiment(selected["model"])
        variant = thresholds[(thresholds["variant"] == "tuned")
                             & (thresholds["rule"] == THRESHOLD_RULE)].iloc[0]
    else:
        # same max-F1 rule on validation, without rewriting the random-search threshold files
        pipeline = load_tuned_pipeline(selected["model"], config, tuning_dir=tuning_dir)
        variant = validation_threshold(pipeline, X_train, y_train, X_val, y_val)
    best_params = best["best_params"]
    selection = {
        "criterion": CRITERION,
        "selected_model": selected["model"],
        "config": selected["config"],
        "tuning_method": selected["tuning_method"],
        "feature_set": "strict",
        "preprocessing": selected["preprocessing"],
        "best_params": best_params,
        "cv_pr_auc_mean": float(selected["cv_pr_auc_mean"]),
        "cv_pr_auc_std": float(selected["cv_pr_auc_std"]),
        "val_pr_auc": float(selected["val_pr_auc"]),
        "tied_with_best": ranked.loc[ranked["tied_with_best"], "model"].tolist(),
        "threshold_rule": THRESHOLD_RULE,
        "threshold": float(variant["threshold"]),
        "val_at_threshold": {k: float(variant[k]) for k in
                             ("precision", "recall", "f1", "accuracy")},
        "val_at_0.5": {k: float(selected[f"val_{k}"]) for k in
                       ("precision", "recall", "f1", "accuracy")},
    }
    (out_dir / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    plot_comparison(table, selected["model"], out_dir)

    show = ["cv_rank", "model", "config", "tuning_method", "cv_pr_auc_mean", "cv_pr_auc_std", "val_pr_auc",
            "val_f1", "train_f1_mean", "fit_time_per_fold_s", "tied_with_best", "selected"]
    print(ranked[show].round(4).to_string(index=False))
    print(json.dumps({k: v for k, v in selection.items() if k != "best_params"}, indent=2))
    print("saved:", out_dir)
    return ranked, selection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model comparison and selection (T8)")
    parser.add_argument("--tuning", default="random", choices=list(TUNING_FOLDERS),
                        help="which tuned parameters to compare (default: random search)")
    run_comparison(parser.parse_args().tuning)
