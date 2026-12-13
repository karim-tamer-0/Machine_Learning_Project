"""Final results for Member A's models (Member A, Milestone 2, T9).

For Logistic Regression, Gaussian Naive Bayes and XGBoost this writes one report per model
with every metric the specification requires:
    1. cross-validation: 5-fold on the TRAINING set, mean and std, untuned and tuned
    2. validation set: accuracy, precision, recall, F1, ROC-AUC, PR-AUC and the confusion
       matrix, at the default 0.5 cutoff and at the cutoff that maximises F1 on validation
    3. final test set: the same metrics, the confusion matrix, and ROC and PR curves

Order of use (no leakage):
    - every model is fitted on the training set only, with its tuned parameters
      (tuning/<model>_best.json, chosen by CV on the training set)
    - the cutoff is chosen on the validation set, never on the test set
    - the model was already selected in T8 (comparison/selection.json) without the test set,
      so the test scores below are reported only; they change no choice

Run from the repo root:
    python -m src.classification.final_evaluation
    python -m src.classification.final_evaluation --model xgboost
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                             precision_recall_curve, roc_auc_score, roc_curve)

from src.classification.baseline import baseline_models, run_cv
from src.classification.pipeline import build_pipeline
from src.classification.threshold import best_f1_threshold, load_tuned_pipeline, metrics_at_threshold
from src.data.eda import BLUE, GRAY, ORANGE, _save, plt
from src.data.loader import PROJECT_ROOT, load_config
from src.data.split import get_cv, load_classification_split

MODELS = {"logistic_regression": "Logistic Regression",
          "gaussian_nb": "Gaussian Naive Bayes",
          "xgboost": "XGBoost"}
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
LABELS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1-score",
          "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}


def cv_summary(name, pipeline, scaled, X_train, y_train, cv):
    """Mean and std of every metric over the CV folds of the training set."""
    row = run_cv(name, pipeline, X_train, y_train, cv, scaled=scaled)
    return {m: (row[f"cv_{m}_mean"], row[f"cv_{m}_std"]) for m in METRICS}


def split_rows(split, y, proba, chosen_threshold):
    """Metrics and confusion-matrix counts at 0.5 and at the validation-chosen cutoff."""
    return [{"split": split, "cutoff": rule, **metrics_at_threshold(y, proba, threshold)}
            for rule, threshold in (("default 0.5", 0.5), ("chosen on validation", chosen_threshold))]


def plot_confusion_matrices(test_rows, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, row in zip(axes, test_rows):
        cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
        ConfusionMatrixDisplay(cm, display_labels=["Not canceled", "Canceled"]).plot(
            ax=ax, cmap="Blues", values_format="d", colorbar=False)
        ax.set_title(f"cutoff {row['threshold']:.2f} ({row['cutoff']})", fontsize=10)
    fig.suptitle(title, fontweight="bold")
    _save(fig, path.parent, path.name)


def plot_curves(y_test, proba, title, path):
    fpr, tpr, _ = roc_curve(y_test, proba)
    precision, recall, _ = precision_recall_curve(y_test, proba)
    base_rate = float(np.mean(y_test))
    fig, (roc_ax, pr_ax) = plt.subplots(1, 2, figsize=(10, 4.2))
    roc_ax.plot(fpr, tpr, color=BLUE, linewidth=2, label=f"model (ROC-AUC {roc_auc_score(y_test, proba):.3f})")
    roc_ax.plot([0, 1], [0, 1], color=GRAY, linestyle="--", linewidth=1, label="random guessing (0.5)")
    roc_ax.set_xlabel("False positive rate")
    roc_ax.set_ylabel("True positive rate (recall)")
    roc_ax.set_title("ROC curve (test set)")
    roc_ax.legend(loc="lower right", frameon=False)
    pr_ax.plot(recall, precision, color=ORANGE, linewidth=2,
               label=f"model (PR-AUC {average_precision_score(y_test, proba):.3f})")
    pr_ax.axhline(base_rate, color=GRAY, linestyle="--", linewidth=1,
                  label=f"random guessing ({base_rate:.2f})")
    pr_ax.set_xlabel("Recall")
    pr_ax.set_ylabel("Precision")
    pr_ax.set_ylim(0, 1.02)
    pr_ax.set_title("Precision-recall curve (test set)")
    pr_ax.legend(loc="upper right", frameon=False)
    fig.suptitle(title, fontweight="bold")
    _save(fig, path.parent, path.name)


def format_report(title, params, preprocessing, cv_untuned, cv_tuned, rows, selected):
    """Plain-text report: every required metric for one model, in one place."""
    line = "=" * 78
    out = [line, f"{title}" + ("   <- SELECTED MODEL (T8)" if selected else ""), line,
           f"Tuned parameters : {params}", f"Preprocessing    : {preprocessing}", "",
           "1) Cross-validation, 5-fold on the training set (mean +/- std)",
           f"   {'Metric':<12}{'Untuned':>21}{'Tuned':>22}"]
    for m in METRICS:
        u, t = cv_untuned[m], cv_tuned[m]
        out.append(f"   {LABELS[m]:<12}{u[0]:>12.4f} +/- {u[1]:.4f}{t[0]:>13.4f} +/- {t[1]:.4f}")
    for number, split, note in ((2, "validation", "validation set (tuned model)"),
                                (3, "test", "FINAL TEST SET, used once (tuned model)")):
        part = [r for r in rows if r["split"] == split]
        out += ["", f"{number}) {note[0].upper() + note[1:]}",
                f"   {'Metric':<12}" + "".join(f"{'cutoff ' + format(r['threshold'], '.2f'):>16}" for r in part)]
        for m in METRICS:
            out.append(f"   {LABELS[m]:<12}" + "".join(f"{r[m]:>16.4f}" for r in part))
        out.append("   Confusion matrix [rows = actual, columns = predicted]:")
        for r in part:
            out += [f"     cutoff {r['threshold']:.2f} ({r['cutoff']}):",
                    f"                      predicted not   predicted canceled",
                    f"     actual not       {r['tn']:>13,}   {r['fp']:>18,}",
                    f"     actual canceled  {r['fn']:>13,}   {r['tp']:>18,}"]
    out.append("   (ROC-AUC and PR-AUC do not depend on the cutoff.)")
    return "\n".join(out)


def evaluate_model(name, config, splits, cv, root, selected_name):
    X_train, X_val, X_test, y_train, y_val, y_test = splits
    seed = config["seed"]
    tuning_dir = PROJECT_ROOT / config["classification"]["output_dir"] / "tuning"
    best = json.loads((tuning_dir / f"{name}_best.json").read_text(encoding="utf-8"))["best_params"]
    model, scaled = baseline_models(seed)[name]

    untuned = build_pipeline(model, "strict", scale=scaled, config=config)
    cv_untuned = cv_summary(name, untuned, scaled, X_train, y_train, cv)
    tuned = load_tuned_pipeline(name, config)
    cv_tuned = cv_summary(name, tuned, scaled, X_train, y_train, cv)

    tuned.fit(X_train, y_train)
    val_proba = tuned.predict_proba(X_val)[:, 1]
    chosen, _ = best_f1_threshold(y_val, val_proba)
    test_proba = tuned.predict_proba(X_test)[:, 1]
    rows = split_rows("validation", y_val, val_proba, chosen) + split_rows("test", y_test, test_proba, chosen)

    out_dir = root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "metrics.csv", index=False)
    cv_table = pd.DataFrame([{"config": label, "metric": m, "mean": stats[m][0], "std": stats[m][1]}
                             for label, stats in (("untuned", cv_untuned), ("tuned", cv_tuned))
                             for m in METRICS])
    cv_table.to_csv(out_dir / "cv_metrics.csv", index=False)
    title = f"{MODELS[name]} (tuned)"
    plot_confusion_matrices([r for r in rows if r["split"] == "test"],
                            f"{title}: confusion matrix on the test set", out_dir / "confusion_matrix_test.png")
    plot_curves(y_test, test_proba, f"{title}: test set", out_dir / "roc_pr_curves_test.png")

    params = ", ".join(f"{k.removeprefix('model__')}={v:.4g}" if isinstance(v, float)
                       else f"{k.removeprefix('model__')}={v}" for k, v in best.items())
    report = format_report(title, params, "scaled" if scaled else "unscaled",
                           cv_untuned, cv_tuned, rows, name == selected_name)
    (out_dir / "report.txt").write_text(report + "\n", encoding="utf-8")
    print(report + "\n")

    test_chosen = next(r for r in rows if r["split"] == "test" and r["cutoff"] == "chosen on validation")
    return {"model": name, "selected": name == selected_name, "cv_pr_auc_mean": cv_tuned["pr_auc"][0],
            "cv_pr_auc_std": cv_tuned["pr_auc"][1], "cutoff": chosen,
            **{f"test_{m}": test_chosen[m] for m in METRICS},
            "test_tn": test_chosen["tn"], "test_fp": test_chosen["fp"],
            "test_fn": test_chosen["fn"], "test_tp": test_chosen["tp"]}


def run_final_evaluation(model_name="all"):
    config = load_config()
    root = PROJECT_ROOT / config["classification"]["output_dir"] / "final"
    selection = root.parent / "comparison" / "selection.json"
    selected = json.loads(selection.read_text(encoding="utf-8"))["selected_model"] if selection.exists() else None
    names = list(MODELS) if model_name == "all" else [model_name]
    splits = load_classification_split("strict", config)
    cv = get_cv(config)

    summary = pd.DataFrame([evaluate_model(n, config, splits, cv, root, selected) for n in names])
    if model_name == "all":
        summary.to_csv(root / "summary_test.csv", index=False)
        print("Test set, tuned models, cutoff chosen on validation:")
        print(summary[["model", "selected", "cutoff"] + [f"test_{m}" for m in METRICS]].round(4).to_string(index=False))
    print("saved:", root)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Final results for Member A's classification models")
    parser.add_argument("--model", default="all", choices=["all", *MODELS])
    run_final_evaluation(parser.parse_args().model)
