"""Class-weight and decision-threshold experiment (Member B, Phase 2, task T4).

The tuned models rank bookings well but, at the default 0.5 cutoff, they flag too few
cancellations (low recall). Two fixes are compared on the VALIDATION set:
    - the decision threshold (lower it to catch more cancellations)
    - balanced class weights (for models that support them)

Rules compared for every variant:
    default 0.5 | threshold that maximises F1 on validation | highest threshold with recall >= 0.60

Models are fitted on the TRAINING set only. The test set is not used.
Note: a threshold chosen on validation makes that validation F1 slightly optimistic; the
unbiased number comes from the single final test evaluation (T9).

Run from the repo root:
    python -m src.classification.threshold --model random_forest
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")  # save figures to files, no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)

from src.classification.baseline import baseline_models, select_models
from src.classification.pipeline import build_pipeline
from src.data.loader import PROJECT_ROOT, load_config
from src.data.split import load_classification_split

SUPPORTS_CLASS_WEIGHT = {"logistic_regression", "random_forest", "decision_tree"}
RECALL_TARGET = 0.60


def best_f1_threshold(y_true, proba):
    """Threshold with the highest F1. A booking is called 'canceled' when proba >= threshold."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    p, r = precision[:-1], recall[:-1]
    denom = p + r
    f1 = np.divide(2 * p * r, denom, out=np.zeros_like(denom), where=denom > 0)
    i = int(np.argmax(f1))
    return float(thresholds[i]), float(f1[i])


def threshold_for_recall(y_true, proba, target_recall):
    """Highest threshold (best precision) that still reaches the target recall."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    ok = np.where(recall[:-1] >= target_recall)[0]
    if len(ok) == 0:
        raise ValueError(f"No threshold reaches recall {target_recall}")
    i = int(ok[-1])
    return float(thresholds[i]), float(precision[i]), float(recall[i])


def metrics_at_threshold(y_true, proba, threshold):
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba),      # threshold-free
        "pr_auc": average_precision_score(y_true, proba),  # threshold-free
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def load_tuned_pipeline(name, config, extra_params=None, tuning_dir=None):
    """Rebuild the pipeline for `name` with the best parameters saved by the tuning step."""
    tuning_dir = tuning_dir or PROJECT_ROOT / config["classification"]["output_dir"] / "tuning"
    best = json.loads((tuning_dir / f"{name}_best.json").read_text(encoding="utf-8"))["best_params"]
    model, scaled = baseline_models(config["seed"])[name]
    pipeline = build_pipeline(model, "strict", scale=scaled, config=config)
    return pipeline.set_params(**best, **(extra_params or {}))


def evaluate_variant(model_name, variant, pipeline, X_train, y_train, X_val, y_val,
                     recall_target=RECALL_TARGET):
    """Fit on train, then score the three threshold rules on validation.
    Returns (rows, validation probabilities, best-F1 threshold)."""
    pipeline.fit(X_train, y_train)
    proba = pipeline.predict_proba(X_val)[:, 1]
    best_thr, _ = best_f1_threshold(y_val, proba)
    rules = [("default 0.5", 0.5), ("max F1 on validation", best_thr)]
    try:
        rules.append((f"recall >= {recall_target:.2f}",
                      threshold_for_recall(y_val, proba, recall_target)[0]))
    except ValueError:
        pass
    rows = [{"model": model_name, "variant": variant, "rule": rule,
             **metrics_at_threshold(y_val, proba, thr)} for rule, thr in rules]
    return rows, proba, best_thr


def save_threshold_curves(y_true, proba, best_thr, title, path):
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(thresholds, p, label="precision")
    ax.plot(thresholds, r, label="recall")
    ax.plot(thresholds, f1, label="F1")
    ax.axvline(0.5, color="grey", linestyle=":", label="default 0.5")
    ax.axvline(best_thr, color="black", linestyle="--", label=f"max F1 = {best_thr:.2f}")
    ax.set_xlabel("decision threshold")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_threshold_experiment(model_name="all"):
    config = load_config()
    X_train, X_val, _, y_train, y_val, _ = load_classification_split("strict", config)
    out_dir = PROJECT_ROOT / config["classification"]["output_dir"]
    tuning_dir = out_dir / "tuning"

    # only models that are in the registry AND already have tuned parameters
    registry = baseline_models(config["seed"])
    tuned = {n: m for n, m in registry.items() if (tuning_dir / f"{n}_best.json").exists()}

    all_rows = []
    for name in select_models(tuned, model_name):
        variants = [("tuned", {})]
        if name in SUPPORTS_CLASS_WEIGHT:
            variants.append(("tuned + balanced class weights", {"model__class_weight": "balanced"}))
        rows = []
        for variant, extra in variants:
            pipeline = load_tuned_pipeline(name, config, extra)
            variant_rows, proba, best_thr = evaluate_variant(
                name, variant, pipeline, X_train, y_train, X_val, y_val)
            rows += variant_rows
            tag = "balanced" if extra else "tuned"
            save_threshold_curves(y_val, proba, best_thr, f"{name} ({variant})",
                                  out_dir / f"threshold_curve_{name}_{tag}.png")
        table = pd.DataFrame(rows)
        table.to_csv(out_dir / f"threshold_{name}.csv", index=False)
        all_rows += rows
        cols = ["variant", "rule", "threshold", "precision", "recall", "f1", "pr_auc"]
        print(f"\n{name} (validation set)")
        print(table[cols].round(4).to_string(index=False))
    return pd.DataFrame(all_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Class-weight and threshold experiment")
    parser.add_argument("--model", default="all")
    run_threshold_experiment(parser.parse_args().model)