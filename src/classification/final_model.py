"""Fit the selected classification model and save it for prediction (T10).

    python main.py train --task classification            # the model in config.yaml (xgboost)
    python main.py train --task classification --model random_forest

Steps, none of which uses the test set:
  1. take the model's tuned settings (Optuna for Logistic Regression, Gaussian NB and
     XGBoost; random search for the others)
  2. fit the full pipeline on the training set
  3. choose the threshold on the validation set (best F1, or a recall target)
  4. save artifacts/classification/final_pipeline.joblib and final_metadata.json,
     which src/classification/predict.py loads

The saved files are not committed: model files stay out of the submission ZIP.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
import xgboost
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score

from src.classification.baseline import baseline_models
from src.classification.live_predict import TUNING_FOLDER, booking_inputs
from src.classification.pipeline import build_pipeline
from src.classification.predict import METADATA_FILE, PIPELINE_FILE
from src.classification.threshold import best_f1_threshold
from src.data.loader import PROJECT_ROOT, get_features, load_config
from src.data.split import load_classification_split


def recall_target_threshold(y_true, proba, target):
    """The highest threshold whose recall is still at least `target`."""
    _, recall, thresholds = precision_recall_curve(y_true, proba)
    ok = np.where(recall[:-1] >= target)[0]
    return float(thresholds[ok[-1]]) if len(ok) else float(thresholds[0])


def train_final(model=None, config=None, out_dir=None):
    """Fit, choose the threshold and save the final model. Returns the metadata."""
    config = config or load_config()
    final = config["classification"]["final"]
    name = model or final["model"]
    out_dir = Path(out_dir) if out_dir else PROJECT_ROOT / final["artifact_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_val, _, y_train, y_val, _ = load_classification_split("strict", config)
    numeric, categorical = get_features("strict", config)

    # 1. tuned settings
    tuning_dir = PROJECT_ROOT / config["classification"]["output_dir"] / TUNING_FOLDER[name]
    best = json.loads((tuning_dir / f"{name}_best.json").read_text(encoding="utf-8"))["best_params"]
    estimator, scaled = baseline_models(config["seed"])[name]
    pipeline = build_pipeline(estimator, "strict", scale=scaled, config=config).set_params(**best)

    # 2. fit on the training set only
    pipeline.fit(X_train, y_train)

    # 3. threshold on the validation set
    val_proba = pipeline.predict_proba(X_val)[:, 1]
    if final["threshold_rule"] == "recall_target":
        threshold = recall_target_threshold(y_val, val_proba, final["recall_target"])
    else:
        threshold, _ = best_f1_threshold(y_val, val_proba)

    # 4. save
    joblib.dump(pipeline, out_dir / PIPELINE_FILE)
    metadata = {
        "model": name,
        "threshold": float(threshold),
        "threshold_rule": final["threshold_rule"],
        "feature_columns": numeric + categorical,
        "inputs": booking_inputs(X_train, numeric, categorical),
        "limits": config["classification"]["cleaning"]["outlier_limits"],
        "best_params": best,
        "tuning": TUNING_FOLDER[name],
        "validation": {"pr_auc": float(average_precision_score(y_val, val_proba)),
                       "roc_auc": float(roc_auc_score(y_val, val_proba)),
                       "f1": float(f1_score(y_val, val_proba >= threshold))},
        "trained_on": f"training set, {len(X_train):,} bookings (strict features)",
        "versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
    }
    (out_dir / METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {name} to {out_dir}: threshold {threshold:.3f}, "
          f"validation PR-AUC {metadata['validation']['pr_auc']:.4f}, F1 {metadata['validation']['f1']:.4f}")
    return metadata


if __name__ == "__main__":
    train_final()
