"""Save the six classification models and predict new bookings with them (Member A).

For the live demo: the saved models predict new bookings, including a whole new dataset
that the examiner may bring. Nothing is retrained when predicting.

    save      fit the six models with their tuned settings on the TRAINING set
              (Member A: Logistic Regression, Gaussian NB, XGBoost, tuned with Optuna;
              Member B: Random Forest, Decision Tree, MLP, tuned with random search), choose each threshold on the VALIDATION set (best F1), and save
              each model as artifacts/classification/<model>.pkl with a <model>.json next to it
    predict   load the saved models and predict every row of a CSV or Excel file; if the
              file has an IsCanceled column, also print the scores of each model

The saved pipeline holds every step (BookingFeatures, imputer, log1p, scaler, one-hot
encoder, model), so a raw booking goes in and P(canceled) comes out.
The .pkl files are not committed: the project description keeps model files out of the ZIP.

Run from the repo root:
    python -m src.classification.live_predict save
    python -m src.classification.live_predict predict --input new_bookings.csv
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

from src.classification.baseline import baseline_models
from src.classification.pipeline import build_pipeline
from src.classification.threshold import best_f1_threshold
from src.data.loader import PROJECT_ROOT, get_features, load_config
from src.data.split import load_classification_split

MODELS = {"xgboost": "XGBoost", "logistic_regression": "Logistic Regression",
          "gaussian_nb": "Gaussian Naive Bayes", "random_forest": "Random Forest",
          "decision_tree": "Decision Tree", "mlp": "MLP"}
# where each model's tuned settings are: Member A used Optuna, Member B used random search
TUNING_FOLDER = {"xgboost": "tuning_optuna", "logistic_regression": "tuning_optuna",
                 "gaussian_nb": "tuning_optuna", "random_forest": "tuning",
                 "decision_tree": "tuning", "mlp": "tuning"}
OWNER = {name: ("Member A" if folder == "tuning_optuna" else "Member B")
         for name, folder in TUNING_FOLDER.items()}
SELECTED = "xgboost"            # the model chosen in T8
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "classification"


# ----------------------------------------------------------------------------- save
def booking_inputs(X_train, numeric, categorical):
    """What a booking form needs for each column, learned from the training set only:
    numbers get the median as default plus the min and max; categories get the list of
    values seen in training and the most common one as default."""
    inputs = {"numeric": {}, "categorical": {}}
    for col in numeric:
        values = X_train[col]
        inputs["numeric"][col] = {"default": float(values.median()),
                                  "min": float(values.min()), "max": float(values.max())}
    for col in categorical:
        values = X_train[col].astype(str)
        inputs["categorical"][col] = {"categories": sorted(values.unique()),
                                      "default": values.mode()[0]}
    return inputs


def save_models(config=None, out_dir=ARTIFACT_DIR):
    """Fit, choose the threshold and save the six models. The test set is not used."""
    config = config or load_config()
    X_train, X_val, _, y_train, y_val, _ = load_classification_split("strict", config)
    numeric, categorical = get_features("strict", config)
    output_root = PROJECT_ROOT / config["classification"]["output_dir"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for name, title in MODELS.items():
        # 1. the settings chosen by tuning with 5-fold CV on the training set
        tuning_file = output_root / TUNING_FOLDER[name] / f"{name}_best.json"
        best = json.loads(tuning_file.read_text(encoding="utf-8"))["best_params"]
        model, scaled = baseline_models(config["seed"])[name]
        pipeline = build_pipeline(model, "strict", scale=scaled, config=config).set_params(**best)

        # 2. fit on the training set (learn the medians, scaler, categories and the model)
        pipeline.fit(X_train, y_train)

        # 3. threshold on the validation set: the one with the best F1
        val_proba = pipeline.predict_proba(X_val)[:, 1]
        threshold, val_f1 = best_f1_threshold(y_val, val_proba)

        # 4. save the pipeline (.pkl) and what the app needs to use it (.json)
        joblib.dump(pipeline, out_dir / f"{name}.pkl")
        metadata = {
            "model": title,
            "name": name,
            "selected": name == SELECTED,
            "owner": OWNER[name],
            "tuning": TUNING_FOLDER[name],
            "threshold": threshold,
            "feature_columns": numeric + categorical,
            "inputs": booking_inputs(X_train, numeric, categorical),
            "limits": config["classification"]["cleaning"]["outlier_limits"],
            "best_params": best,
            "validation": {"pr_auc": float(average_precision_score(y_val, val_proba)),
                           "roc_auc": float(roc_auc_score(y_val, val_proba)), "f1": val_f1},
            "trained_on": f"training set, {len(X_train):,} bookings (strict features)",
            "versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
        }
        (out_dir / f"{name}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        summary.append({"model": title, "owner": OWNER[name], "threshold": round(threshold, 3),
                        "val_pr_auc": round(metadata["validation"]["pr_auc"], 4),
                        "file": f"artifacts/classification/{name}.pkl"})
    return pd.DataFrame(summary)


# ----------------------------------------------------------------------------- load
def saved_models(model_dir=ARTIFACT_DIR):
    """Names of the models saved in model_dir, the selected one first."""
    names = [n for n in MODELS if (Path(model_dir) / f"{n}.pkl").exists()]
    return names


def load_model(name, model_dir=ARTIFACT_DIR):
    """(fitted pipeline, metadata) for one saved model."""
    model_dir = Path(model_dir)
    pipeline = joblib.load(model_dir / f"{name}.pkl")
    metadata = json.loads((model_dir / f"{name}.json").read_text(encoding="utf-8"))
    return pipeline, metadata


# ----------------------------------------------------------------------------- predict
def clean_category(value):
    """One text value as it looked in training: no padding, and 9.0 -> "9" for IDs."""
    if pd.isna(value):
        return value                          # left missing; the imputer fills it
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).strip()


def prepare_new_data(df, metadata):
    """Raw bookings -> the 20 strict columns, in the same form as the training data.
    Rows are never dropped: every booking gets a prediction."""
    numeric = list(metadata["inputs"]["numeric"])
    categorical = list(metadata["inputs"]["categorical"])
    missing = [c for c in numeric + categorical if c not in df.columns]
    if missing:
        raise ValueError("The file is missing these columns: " + ", ".join(missing))

    X = df[numeric + categorical].copy()
    for col in numeric:
        X[col] = pd.to_numeric(X[col], errors="coerce")    # bad text -> missing -> imputer
    for col in categorical:
        X[col] = X[col].map(clean_category)
    # NULL means "no agent / no company", the same rule as cleaning.py
    for col, none in (("Agent", "NoAgent"), ("Company", "NoCompany")):
        X[col] = X[col].fillna(none).replace({"NULL": none, "": none})
    return X


def scores(y_true, proba, threshold):
    """Every metric the project description asks for, at the model's threshold."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, proba) if y_true.nunique() == 2 else float("nan"),
            "pr_auc": average_precision_score(y_true, proba) if y_true.nunique() == 2 else float("nan"),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def predict_dataframe(df, model_dir=ARTIFACT_DIR):
    """Predict every row with every saved model.
    Returns (predictions table, scores table or None if the file has no IsCanceled)."""
    names = saved_models(model_dir)
    if not names:
        raise FileNotFoundError("No saved models. Run: python -m src.classification.live_predict save")

    out = df.copy()
    has_answer = "IsCanceled" in df.columns
    if has_answer:
        y_true = pd.to_numeric(df["IsCanceled"], errors="coerce")
        known = y_true.notna()               # only rows with a 0/1 answer are scored
    rows = []
    for name in names:
        pipeline, metadata = load_model(name, model_dir)
        X = prepare_new_data(df, metadata)
        proba = pipeline.predict_proba(X)[:, 1]                 # P(canceled) for every row
        out[f"{name}_probability"] = proba.round(4)
        out[f"{name}_prediction"] = (proba >= metadata["threshold"]).astype(int)
        if has_answer and known.any():
            row = {"model": metadata["model"], "threshold": round(metadata["threshold"], 3)}
            row.update(scores(y_true[known].astype(int), proba[known.to_numpy()], metadata["threshold"]))
            rows.append(row)
    return out, (pd.DataFrame(rows) if rows else None)


def read_bookings(path):
    """A CSV or Excel file of bookings."""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path)
    return pd.read_csv(path)


def run_predict(input_path, output_path=None):
    df = read_bookings(input_path)
    predictions, table = predict_dataframe(df)
    if output_path is None:
        output_path = ARTIFACT_DIR / "predictions" / f"{Path(input_path).stem}_predictions.csv"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)

    print(f"Predicted {len(df):,} bookings with {len(saved_models())} models -> {output_path}")
    for name in saved_models():
        share = predictions[f"{name}_prediction"].mean()
        print(f"  {MODELS[name]:<22} predicted canceled: {share:.1%}")
    if table is not None:
        print("\nScores against the file's IsCanceled column:")
        print(table.round(3).to_string(index=False))
    return predictions, table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Save the six classification models, or predict new bookings")
    parser.add_argument("command", choices=["save", "predict"])
    parser.add_argument("--input", help="CSV or Excel file of bookings (for predict)")
    parser.add_argument("--output", help="where to write the predictions CSV (optional)")
    args = parser.parse_args()
    if args.command == "save":
        print(save_models().to_string(index=False))
    else:
        if not args.input:
            parser.error("predict needs --input <file>")
        run_predict(args.input, args.output)
