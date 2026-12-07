"""Model comparison and selection for the classification task (Member A, Milestone 2, T8).

All six models (Logistic Regression, Gaussian Naive Bayes, XGBoost, Random Forest,
Decision Tree, MLP) are compared in ONE run under the same protocol, untuned and tuned:
    - the same strict features, the same split and the same 5-fold CV on the TRAINING set
    - each model with its own preprocessing (scaled for linear, Naive Bayes and MLP models;
      unscaled for tree models), built by the shared pipeline
    - tuned = the best parameters saved by the tuning step (tuning/<model>_best.json)
    - each configuration is then fitted on train and scored once on the VALIDATION set

Selection criterion (CV and validation only; the test set is never loaded here):
    1. highest mean CV PR-AUC
    2. configurations within one standard deviation of the best are treated as tied;
       among those, the highest validation PR-AUC wins
    3. a remaining tie goes to the faster model (fit time per fold)

The decision threshold of the selected model is then chosen on the validation set with
Member B's threshold experiment (src/classification/threshold.py), used as is.

Run from the repo root:   python -m src.classification.comparison
"""
import json
import time

import numpy as np
import pandas as pd

from src.classification.baseline import baseline_models, run_cv
from src.classification.evaluate_baseline import evaluate_on_validation
from src.classification.pipeline import build_pipeline
from src.classification.threshold import load_tuned_pipeline, run_threshold_experiment
from src.data.eda import BLUE, GRAY, _save, plt
from src.data.loader import PROJECT_ROOT, load_config
from src.data.split import get_cv, load_classification_split

OWNERS = {"logistic_regression": "A", "gaussian_nb": "A", "xgboost": "A",
          "random_forest": "B", "decision_tree": "B", "mlp": "B"}
THRESHOLD_RULE = "max F1 on validation"
CRITERION = ("Highest mean CV PR-AUC (5-fold, training set). Configurations within one CV "
             "standard deviation of the best are tied; among them the highest validation "
             "PR-AUC wins, then the faster fit. The test set is not used.")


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
    row = run_cv(name, pipeline, X_train, y_train, cv, scaled=scaled)
    row["config"] = config_label
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    row["train_fit_time_s"] = time.perf_counter() - start
    metrics, _ = evaluate_on_validation(pipeline, X_val, y_val)
    row.update({f"val_{k}": v for k, v in metrics.items()})
    row["owner"] = OWNERS.get(name, "")
    row["params"] = describe_params(params)
    return row


def select_model(table):
    """Apply the selection criterion. Returns (selected row, table with rank and tie flag)."""
    ranked = table.sort_values("cv_pr_auc_mean", ascending=False).reset_index(drop=True)
    best = ranked.iloc[0]
    ranked["tied_with_best"] = ranked["cv_pr_auc_mean"] >= best["cv_pr_auc_mean"] - best["cv_pr_auc_std"]
    tied = ranked[ranked["tied_with_best"]].sort_values(
        ["val_pr_auc", "fit_time_per_fold_s"], ascending=[False, True])
    ranked["selected"] = False
    ranked.loc[tied.index[0], "selected"] = True
    ranked.insert(0, "cv_rank", np.arange(1, len(ranked) + 1))
    return ranked.loc[tied.index[0]], ranked


def plot_comparison(table, selected_name, out_dir):
    """Baseline -> tuned CV PR-AUC per model, with the fold std as whiskers."""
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


def run_comparison():
    config = load_config()
    seed = config["seed"]
    out_dir = PROJECT_ROOT / config["classification"]["output_dir"] / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    tuning_dir = PROJECT_ROOT / config["classification"]["output_dir"] / "tuning"

    X_train, X_val, _, y_train, y_val, _ = load_classification_split("strict", config)
    cv = get_cv(config)

    rows = []
    for name, (model, scaled) in baseline_models(seed).items():
        best = json.loads((tuning_dir / f"{name}_best.json").read_text(encoding="utf-8"))
        baseline = build_pipeline(model, "strict", scale=scaled, config=config)
        rows.append(evaluate_configuration(name, "baseline", baseline, scaled, {},
                                           X_train, y_train, X_val, y_val, cv))
        tuned = load_tuned_pipeline(name, config)
        row = evaluate_configuration(name, "tuned", tuned, scaled, best["best_params"],
                                     X_train, y_train, X_val, y_val, cv)
        row["tuning_trials"] = best["n_iter"]
        row["tuning_time_s"] = best["metrics"]["total_time_s"]
        rows.append(row)
        print(f"done: {name}")

    table = pd.DataFrame(rows)
    selected, ranked = select_model(table)
    columns = ["cv_rank", "model", "owner", "config", "preprocessing", "params",
               "cv_pr_auc_mean", "cv_pr_auc_std", "cv_roc_auc_mean", "cv_f1_mean",
               "cv_recall_mean", "cv_precision_mean", "cv_accuracy_mean", "train_f1_mean",
               "val_pr_auc", "val_roc_auc", "val_f1", "val_recall", "val_precision",
               "val_accuracy", "fit_time_per_fold_s", "train_fit_time_s", "tuning_trials",
               "tuning_time_s", "tied_with_best", "selected"]
    ranked[columns].to_csv(out_dir / "model_comparison.csv", index=False)

    thresholds = run_threshold_experiment(selected["model"])
    variant = thresholds[(thresholds["variant"] == "tuned") & (thresholds["rule"] == THRESHOLD_RULE)].iloc[0]
    best_params = json.loads((tuning_dir / f"{selected['model']}_best.json").read_text(encoding="utf-8"))["best_params"]
    selection = {
        "criterion": CRITERION,
        "selected_model": selected["model"],
        "config": selected["config"],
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

    show = ["cv_rank", "model", "config", "cv_pr_auc_mean", "cv_pr_auc_std", "val_pr_auc",
            "val_f1", "train_f1_mean", "fit_time_per_fold_s", "tied_with_best", "selected"]
    print(ranked[show].round(4).to_string(index=False))
    print(json.dumps({k: v for k, v in selection.items() if k != "best_params"}, indent=2))
    print("saved:", out_dir)
    return ranked, selection


if __name__ == "__main__":
    run_comparison()
