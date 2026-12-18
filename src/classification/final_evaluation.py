"""Final results for all six classification models (Member A, Milestone 2, T9).

For Member A's Logistic Regression, Gaussian Naive Bayes and XGBoost, and Member B's Random
Forest, Decision Tree and MLP, this writes one report per model
with every metric the specification requires, for the untuned (baseline) and the tuned model:
    1. cross-validation: 5-fold on the TRAINING set, mean and std
    2. validation set: accuracy, precision, recall, F1, ROC-AUC, PR-AUC and the confusion matrix
    3. final test set: the same metrics and confusion matrix, plus ROC and PR curves
Both versions are scored at the default 0.5 cutoff; the tuned model is also scored at the
cutoff that maximises F1 on the validation set.

Order of use (no leakage):
    - every model is fitted on the training set only; tuned parameters were chosen by CV on
      the training set (random search: tuning/, or Optuna: tuning_optuna/). With --tuning
      optuna, a model that has no Optuna run (Member B's) uses its random-search settings
    - the cutoff is chosen on the validation set, never on the test set
    - the model was already selected in T8 without the test set, so the test scores below
      are reported only; they change no choice

Run from the repo root:
    python -m src.classification.final_evaluation --tuning optuna
    python -m src.classification.final_evaluation --tuning optuna --model xgboost
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                             precision_recall_curve, roc_auc_score, roc_curve)

from src.classification.baseline import baseline_models, run_cv
from src.classification.pipeline import build_pipeline
from src.classification.threshold import best_f1_threshold, metrics_at_threshold
from src.data.eda import BLUE, GRAY, ORANGE, _save, plt
from src.data.loader import PROJECT_ROOT, load_config
from src.data.split import get_cv, load_classification_split

# the six models this file reports on (Member A's, then Member B's), with the name shown in titles
MODELS = {"logistic_regression": "Logistic Regression",
          "gaussian_nb": "Gaussian Naive Bayes",
          "xgboost": "XGBoost",
          "random_forest": "Random Forest",
          "decision_tree": "Decision Tree",
          "mlp": "MLP"}
# the metrics the project description asks for (ROC-AUC and PR-AUC don't depend on the cutoff)
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
LABELS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1-score",
          "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}
TUNING_SOURCES = {"random": ("tuning", "random search"), "optuna": ("tuning_optuna", "Optuna")}
# Used only when no selection.json is on disk (it is written by T8).
DEFAULT_SELECTED = "xgboost"


def selected_model(out_root, tuning="random"):
    """Model chosen by T8 for this tuning method: comparison/ for random search,
    comparison_<tuning>/ otherwise, falling back to comparison/ and then DEFAULT_SELECTED."""
    folders = ["comparison"] if tuning == "random" else [f"comparison_{tuning}", "comparison"]
    for folder in folders:
        path = out_root / folder / "selection.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["selected_model"]
    return DEFAULT_SELECTED


def cv_summary(name, pipeline, scaled, X_train, y_train, cv):
    """Mean and std of every metric over the CV folds of the training set.
    Returns {metric: (mean, std)}, e.g. {"pr_auc": (0.620, 0.008), ...}."""
    row = run_cv(name, pipeline, X_train, y_train, cv, scaled=scaled)
    summary = {}
    for m in METRICS:
        summary[m] = (row[f"cv_{m}_mean"], row[f"cv_{m}_std"])
    return summary


def split_rows(split, y, untuned_proba, tuned_proba, chosen_threshold):
    """Metrics and confusion-matrix counts for one split, in three columns:
    untuned at 0.5, tuned at 0.5, tuned at the cutoff chosen on validation."""
    columns = (("untuned", "default 0.5", untuned_proba, 0.5),
               ("tuned", "default 0.5", tuned_proba, 0.5),
               ("tuned", "chosen on validation", tuned_proba, chosen_threshold))
    rows = []
    for version, rule, proba, cutoff in columns:
        # metrics_at_threshold: say "canceled" when proba >= cutoff, then compute every
        # metric and the confusion-matrix counts (tn, fp, fn, tp)
        row = {"split": split, "version": version, "cutoff": rule}
        row.update(metrics_at_threshold(y, proba, cutoff))
        rows.append(row)
    return rows


def _column_name(row):
    """Column heading in the text report, e.g. "tuned @ 0.31"."""
    return f"{row['version']} @ {row['threshold']:.2f}"


def plot_confusion_matrices(test_rows, title, path):
    """One confusion matrix per column: rows = actual class, columns = predicted class."""
    fig, axes = plt.subplots(1, len(test_rows), figsize=(4.5 * len(test_rows), 4))
    for ax, row in zip(np.atleast_1d(axes), test_rows):
        cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
        ConfusionMatrixDisplay(cm, display_labels=["Not canceled", "Canceled"]).plot(
            ax=ax, cmap="Blues", values_format="d", colorbar=False)
        ax.set_title(f"{row['version']}, cutoff {row['threshold']:.2f}", fontsize=10)
    fig.suptitle(title, fontweight="bold")
    _save(fig, path.parent, path.name)


def plot_curves(y_test, untuned_proba, tuned_proba, title, path):
    """ROC curve (recall vs false-alarm rate) and precision-recall curve on the test set.
    A model that guesses at random gets ROC-AUC 0.5, and PR-AUC equal to the cancel rate."""
    base_rate = float(np.mean(y_test))       # share of canceled bookings in the test set
    fig, (roc_ax, pr_ax) = plt.subplots(1, 2, figsize=(10, 4.2))
    for proba, color, style, label in ((untuned_proba, GRAY, "--", "untuned"),
                                       (tuned_proba, BLUE, "-", "tuned")):
        fpr, tpr, _ = roc_curve(y_test, proba)
        precision, recall, _ = precision_recall_curve(y_test, proba)
        roc_ax.plot(fpr, tpr, color=color, linestyle=style, linewidth=2,
                    label=f"{label} (ROC-AUC {roc_auc_score(y_test, proba):.3f})")
        pr_ax.plot(recall, precision, color=color, linestyle=style, linewidth=2,
                   label=f"{label} (PR-AUC {average_precision_score(y_test, proba):.3f})")
    roc_ax.plot([0, 1], [0, 1], color=ORANGE, linestyle=":", linewidth=1, label="random guessing (0.5)")
    roc_ax.set_xlabel("False positive rate")
    roc_ax.set_ylabel("True positive rate (recall)")
    roc_ax.set_title("ROC curve (test set)")
    roc_ax.legend(loc="lower right", frameon=False, fontsize=9)
    pr_ax.axhline(base_rate, color=ORANGE, linestyle=":", linewidth=1, label=f"random guessing ({base_rate:.2f})")
    pr_ax.set_xlabel("Recall")
    pr_ax.set_ylabel("Precision")
    pr_ax.set_ylim(0, 1.02)
    pr_ax.set_title("Precision-recall curve (test set)")
    pr_ax.legend(loc="upper right", frameon=False, fontsize=9)
    fig.suptitle(title, fontweight="bold")
    _save(fig, path.parent, path.name)


def format_report(title, params, preprocessing, cv_untuned, cv_tuned, rows, selected):
    """Plain-text report: every required metric for one model, untuned and tuned."""
    line = "=" * 82
    out = [line, title + ("   <- SELECTED MODEL (T8)" if selected else ""), line,
           f"Tuned parameters : {params}", f"Untuned          : library default settings",
           f"Preprocessing    : {preprocessing}", "",
           "1) Cross-validation, 5-fold on the training set (mean +/- std)",
           f"   {'Metric':<12}{'Untuned':>21}{'Tuned':>22}"]
    for m in METRICS:
        u, t = cv_untuned[m], cv_tuned[m]
        out.append(f"   {LABELS[m]:<12}{u[0]:>12.4f} +/- {u[1]:.4f}{t[0]:>13.4f} +/- {t[1]:.4f}")
    for number, split, note in ((2, "validation", "Validation set"),
                                (3, "test", "FINAL TEST SET, used once")):
        part = [r for r in rows if r["split"] == split]
        out += ["", f"{number}) {note}",
                f"   {'Metric':<12}" + "".join(f"{_column_name(r):>18}" for r in part)]
        for m in METRICS:
            out.append(f"   {LABELS[m]:<12}" + "".join(f"{r[m]:>18.4f}" for r in part))
        out.append("   Confusion matrix [rows = actual, columns = predicted]:")
        for r in part:
            out += [f"     {_column_name(r)} ({r['cutoff']}):",
                    "                      predicted not   predicted canceled",
                    f"     actual not       {r['tn']:>13,}   {r['fp']:>18,}",
                    f"     actual canceled  {r['fn']:>13,}   {r['tp']:>18,}"]
    out.append("   (ROC-AUC and PR-AUC do not depend on the cutoff.)")
    return "\n".join(out)


def evaluate_model(name, config, splits, cv, root, selected_name, tuning="random"):
    """Everything for one model: CV, validation, cutoff, test, report and plots."""
    X_train, X_val, X_test, y_train, y_val, y_test = splits
    seed = config["seed"]
    # the tuned settings saved by the tuning step (random search or Optuna)
    folder, method = TUNING_SOURCES[tuning]
    tuning_dir = PROJECT_ROOT / config["classification"]["output_dir"] / folder
    if not (tuning_dir / f"{name}_best.json").exists():
        # no Optuna run for this model (Member B's): use its random-search settings
        folder, method = TUNING_SOURCES["random"]
        tuning_dir = PROJECT_ROOT / config["classification"]["output_dir"] / folder
    best = json.loads((tuning_dir / f"{name}_best.json").read_text(encoding="utf-8"))["best_params"]

    # two pipelines for the same model: library defaults, and the tuned settings
    untuned_model, scaled = baseline_models(seed)[name]
    untuned = build_pipeline(untuned_model, "strict", scale=scaled, config=config)
    tuned_model, _ = baseline_models(seed)[name]
    tuned = build_pipeline(tuned_model, "strict", scale=scaled, config=config).set_params(**best)

    # 1. cross-validation on the training set
    cv_untuned = cv_summary(name, untuned, scaled, X_train, y_train, cv)
    cv_tuned = cv_summary(name, tuned, scaled, X_train, y_train, cv)

    # 2. fit both on the whole training set (fit = learn the weights / trees)
    untuned.fit(X_train, y_train)
    tuned.fit(X_train, y_train)

    # 3. validation: P(canceled) for every booking, and the cutoff with the best F1
    val_untuned = untuned.predict_proba(X_val)[:, 1]
    val_tuned = tuned.predict_proba(X_val)[:, 1]
    chosen, _ = best_f1_threshold(y_val, val_tuned)

    # 4. test set, used once: same models, same cutoff, nothing is changed after this
    test_untuned = untuned.predict_proba(X_test)[:, 1]
    test_tuned = tuned.predict_proba(X_test)[:, 1]
    rows = (split_rows("validation", y_val, val_untuned, val_tuned, chosen)
            + split_rows("test", y_test, test_untuned, test_tuned, chosen))

    out_dir = root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "metrics.csv", index=False)
    cv_rows = []
    for label, stats in (("untuned", cv_untuned), ("tuned", cv_tuned)):
        for m in METRICS:
            cv_rows.append({"config": label, "metric": m, "mean": stats[m][0], "std": stats[m][1]})
    pd.DataFrame(cv_rows).to_csv(out_dir / "cv_metrics.csv", index=False)
    title = f"{MODELS[name]}: untuned vs tuned with {method}"
    plot_confusion_matrices([r for r in rows if r["split"] == "test"],
                            f"{MODELS[name]}: confusion matrices on the test set", out_dir / "confusion_matrix_test.png")
    plot_curves(y_test, test_untuned, test_tuned, f"{MODELS[name]}: test set", out_dir / "roc_pr_curves_test.png")

    # readable settings text, e.g. "max_depth=13, learning_rate=0.0104"
    parts = []
    for key, value in best.items():
        if isinstance(value, float):
            value = f"{value:.4g}"
        parts.append(f"{key.removeprefix('model__')}={value}")
    params = ", ".join(parts)
    report = format_report(title, params, "scaled" if scaled else "unscaled",
                           cv_untuned, cv_tuned, rows, name == selected_name)
    (out_dir / "report.txt").write_text(report + "\n", encoding="utf-8")
    print(report + "\n")

    # one summary row: untuned at 0.5 vs tuned at the chosen cutoff, on the test set.
    # rows are in order: validation x3, then test (untuned 0.5, tuned 0.5, tuned chosen)
    untuned_test, tuned_test = rows[3], rows[5]
    summary = {"model": name, "selected": name == selected_name, "tuning": method, "cutoff": chosen,
               "cv_pr_auc_untuned": cv_untuned["pr_auc"][0], "cv_pr_auc_tuned": cv_tuned["pr_auc"][0]}
    for m in METRICS:
        summary[f"test_untuned_{m}"] = untuned_test[m]
    for m in METRICS:
        summary[f"test_tuned_{m}"] = tuned_test[m]
    return summary


def run_final_evaluation(model_name="all", tuning="random"):
    config = load_config()
    out_root = PROJECT_ROOT / config["classification"]["output_dir"]
    root = out_root / ("final" if tuning == "random" else f"final_{tuning}")
    selected = selected_model(out_root, tuning)
    names = list(MODELS) if model_name == "all" else [model_name]
    splits = load_classification_split("strict", config)
    cv = get_cv(config)

    summary = pd.DataFrame([evaluate_model(n, config, splits, cv, root, selected, tuning) for n in names])
    if model_name == "all":
        summary.to_csv(root / "summary_test.csv", index=False)
        print("Test set: untuned at 0.5 vs tuned at the cutoff chosen on validation")
        print(summary.drop(columns=["tuning"]).round(4).T.to_string())
    print("saved:", root)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Final results for the six classification models")
    parser.add_argument("--model", default="all", choices=["all", *MODELS])
    parser.add_argument("--tuning", default="random", choices=list(TUNING_SOURCES),
                        help="which tuned parameters to use: random search (default) or Optuna")
    args = parser.parse_args()
    run_final_evaluation(args.model, args.tuning)
