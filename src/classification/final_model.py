"""Final classification model (Member B, Phase 2, task T10).

Fits the selected model on the TRAINING set only, chooses the decision threshold on the
VALIDATION set, and saves what inference needs:

    artifacts/classification/final_pipeline.joblib   fitted BookingFeatures -> preprocessing -> model
    artifacts/classification/final_metadata.json     model, parameters, threshold, input schema, metrics

The selected model, the threshold rule and the folder with the tuned parameters are set in
config.yaml (classification -> final: model, threshold_rule, tuning_dir). tuning_dir is relative
to outputs/classification and defaults to 'tuning' (the random-search results).
The test set is not used here: the single final test evaluation is a separate step.

Run from the repo root:   python main.py train --task classification
"""
import json
import platform
from datetime import datetime, timezone

import joblib
import sklearn

from src.classification.baseline import baseline_models
from src.classification.pipeline import build_pipeline
from src.classification.predict import METADATA_FILE, PIPELINE_FILE
from src.classification.threshold import (best_f1_threshold, metrics_at_threshold,
                                          threshold_for_recall)
from src.data.loader import PROJECT_ROOT, get_features, load_config
from src.data.split import load_classification_split


def read_best_params(path):
    """Best parameters from a tuning JSON ('best_params' or 'params'). A name without a pipeline
    prefix gets 'model__' (the classifier is the pipeline step called model)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    params = data.get("best_params") or data.get("params")
    if not params:
        raise ValueError(f"No 'best_params' in {path.name}; the file has these keys: {', '.join(data)}")
    return {(k if "__" in k else f"model__{k}"): v for k, v in params.items()}


def tuning_path(config, name):
    """Where the tuned parameters of `name` are read from."""
    folder = config["classification"]["final"].get("tuning_dir", "tuning")
    return PROJECT_ROOT / config["classification"]["output_dir"] / folder / f"{name}_best.json"


def summarize_tuning(data, source, best_params):
    """Short record of how the final model was tuned. Understands both result formats:
    random search (n_iter, metrics) and Optuna (n_trials, method, cv_metrics, validation_metrics).
    Missing fields are kept as None or empty."""
    return {"source": source, "method": data.get("method"), "best_params": best_params,
            "n_iter": data.get("n_iter") or data.get("n_trials"),
            "optimisation_metric": data.get("optimisation_metric"),
            "cv_metrics": data.get("metrics") or data.get("cv_metrics") or {},
            "validation_metrics": data.get("validation_metrics") or {}}


def build_final_pipeline(name, config, best_params):
    """The registry model with the tuned parameters, inside the full pipeline."""
    model, scaled = baseline_models(config["seed"])[name]
    return build_pipeline(model, "strict", scale=scaled, config=config).set_params(**best_params)


def choose_threshold(y_val, proba, rule="max_f1", recall_target=0.60):
    """Decision threshold chosen on the validation set."""
    if rule == "max_f1":
        return best_f1_threshold(y_val, proba)[0]
    if rule == "recall_target":
        return threshold_for_recall(y_val, proba, recall_target)[0]
    raise ValueError(f"Unknown threshold rule '{rule}' (use 'max_f1' or 'recall_target')")


def input_schema(X, numeric, categorical):
    """What a valid booking looks like, learned from the training set: used by predict."""
    return {
        "numeric": {c: {"min": float(X[c].min()), "max": float(X[c].max()),
                        "default": float(X[c].median())} for c in numeric},
        "categorical": {c: {"categories": sorted(str(v) for v in X[c].dropna().unique()),
                            "default": str(X[c].mode().iloc[0])} for c in categorical},
    }


def _plain(metrics):
    return {k: (int(v) if k in ("tn", "fp", "fn", "tp") else float(v)) for k, v in metrics.items()}


def _versions():
    versions = {"python": platform.python_version(), "scikit-learn": sklearn.__version__}
    try:
        import xgboost
        versions["xgboost"] = getattr(xgboost, "__version__", "unknown")
    except ImportError:
        pass
    return versions


def fit_and_save(name, pipeline, X_train, y_train, X_val, y_val, config, out_dir,
                 tuning_summary=None):
    """Fit on train, pick the threshold on validation, save pipeline and metadata."""
    final = config["classification"]["final"]
    pipeline.fit(X_train, y_train)
    proba = pipeline.predict_proba(X_val)[:, 1]
    threshold = choose_threshold(y_val, proba, final["threshold_rule"],
                                 final.get("recall_target", 0.60))
    numeric, categorical = get_features("strict", config)

    metadata = {
        "model": name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target": config["classification"]["target"],
        "prediction_point": config["classification"]["prediction_point"],
        "feature_set": "strict",
        "feature_columns": list(X_train.columns),
        "fitted_on": "training set only",
        "n_train_rows": int(len(X_train)),
        "n_validation_rows": int(len(X_val)),
        "threshold": float(threshold),
        "threshold_rule": final["threshold_rule"],
        "validation_at_threshold": _plain(metrics_at_threshold(y_val, proba, threshold)),
        "validation_at_0.5": _plain(metrics_at_threshold(y_val, proba, 0.5)),
        "tuning": tuning_summary or {},
        "inputs": input_schema(X_train, numeric, categorical),
        "limits": dict(config["classification"]["cleaning"]["outlier_limits"]),
        "versions": _versions(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_dir / PIPELINE_FILE)
    (out_dir / METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def train_final(model_name=None):
    config = load_config()
    final = config["classification"]["final"]
    name = model_name or final["model"]
    if name not in baseline_models(config["seed"]):
        raise SystemExit(f"Unknown model '{name}'. Choose from: {', '.join(baseline_models(config['seed']))}")
    path = tuning_path(config, name)
    if not path.exists():
        raise SystemExit(f"No tuned parameters for '{name}' in {path.parent}. "
                         f"Run: python main.py tune --task classification --model {name}, "
                         "or set classification: final: tuning_dir in config.yaml")
    try:
        best_params = read_best_params(path)
    except ValueError as error:
        raise SystemExit(str(error))
    tuning_summary = summarize_tuning(json.loads(path.read_text(encoding="utf-8")),
                                      path.parent.name, best_params)

    X_train, X_val, _, y_train, y_val, _ = load_classification_split("strict", config)
    out_dir = PROJECT_ROOT / final["artifact_dir"]
    metadata = fit_and_save(name, build_final_pipeline(name, config, best_params), X_train, y_train,
                            X_val, y_val, config, out_dir, tuning_summary)

    m = metadata["validation_at_threshold"]
    print(f"model: {name} (fitted on {metadata['n_train_rows']} training rows)")
    print(f"tuned parameters from: outputs/classification/{path.parent.name}/{path.name}")
    print(f"threshold: {metadata['threshold']:.4f} ({metadata['threshold_rule']}, chosen on validation)")
    print(f"validation at that threshold: precision {m['precision']:.3f}, recall {m['recall']:.3f}, "
          f"F1 {m['f1']:.3f}, PR-AUC {m['pr_auc']:.3f}")
    print("saved:", out_dir)
    return metadata


if __name__ == "__main__":
    train_final()