"""Inference for the classification task (Member B, Phase 2, task T11).

Loads the saved pipeline and its metadata and predicts for new bookings. The model is never
retrained here. The saved pipeline contains the feature builder, the encoders and scaler,
and the classifier, so a raw booking goes in and a probability comes out.

Run from the repo root:
    python main.py predict --task classification                           (asks for each field)
    python main.py predict --task classification --input examples/classification_booking.json
"""
import difflib
import json
from pathlib import Path

import joblib
import pandas as pd

from src.data.loader import PROJECT_ROOT, load_config

# identifier columns: a new agent or company ID is legitimate, so an unseen value only warns.
# Every other categorical field has a fixed vocabulary, so an unseen value is an error.
OPEN_CATEGORY_FIELDS = {"Agent", "Company"}

PIPELINE_FILE = "final_pipeline.joblib"
METADATA_FILE = "final_metadata.json"


def load_artifacts(artifact_dir=None):
    """Return (fitted pipeline, metadata) saved by `python main.py train --task classification`."""
    if artifact_dir is None:
        artifact_dir = PROJECT_ROOT / load_config()["classification"]["final"]["artifact_dir"]
    artifact_dir = Path(artifact_dir)
    pipeline_path, metadata_path = artifact_dir / PIPELINE_FILE, artifact_dir / METADATA_FILE
    if not pipeline_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            f"No saved classification model in {artifact_dir}. "
            "Create it with: python main.py train --task classification")
    return joblib.load(pipeline_path), json.loads(metadata_path.read_text(encoding="utf-8"))


def validate_booking(record, metadata):
    """Check a booking dictionary against the training data and the fixed cleaning limits.
    Missing fields are filled with training defaults (median or most common value).
    Returns {"record", "warnings", "errors", "defaults_used"}."""
    numeric = metadata["inputs"]["numeric"]
    categorical = metadata["inputs"]["categorical"]
    columns = metadata["feature_columns"]
    limits = metadata.get("limits", {})
    clean, warnings, errors, defaults_used = {}, [], [], []

    for key in record:
        if key not in columns:
            warnings.append(f"ignored unknown field '{key}'")

    for col in columns:
        value = record.get(col)
        if value is None or (isinstance(value, str) and not value.strip()):
            clean[col] = (numeric[col] if col in numeric else categorical[col])["default"]
            defaults_used.append(col)
        elif col in numeric:
            try:
                clean[col] = float(value)
            except (TypeError, ValueError):
                errors.append(f"{col} must be a number, got {value!r}")
                continue
            if clean[col] < 0:
                errors.append(f"{col} cannot be negative")
        else:
            text = str(value).strip()
            categories = categorical[col]["categories"]
            if text not in categories:
                by_lower = {c.lower(): c for c in categories}
                if text.lower() in by_lower:  # "july" -> "July", "fb" -> "FB"
                    text = by_lower[text.lower()]
                else:
                    close = difflib.get_close_matches(text, categories, n=3, cutoff=0.6)
                    hint = f" Did you mean: {', '.join(close)}?" if close else ""
                    if col in OPEN_CATEGORY_FIELDS:
                        warnings.append(f"{col} = '{text}' was not seen in training; "
                                        f"it is treated as a rare category.{hint}")
                    else:
                        shown = ", ".join(categories) if len(categories) <= 12 else "see training data"
                        errors.append(f"{col} = '{text}' is not a valid value. Options: {shown}.{hint}")
            clean[col] = text

    def has(*cols):
        return all(c in clean and isinstance(clean[c], float) for c in cols)

    # business rules: the same fixed limits that were used to clean the training data
    if has("Adults") and clean["Adults"] < 1:
        errors.append("Adults must be at least 1")
    if has("IsRepeatedGuest") and clean["IsRepeatedGuest"] not in (0.0, 1.0):
        errors.append("IsRepeatedGuest must be 0 or 1")
    if has("ADR") and clean["ADR"] <= 0:
        errors.append("ADR must be above 0")
    for col in ("ADR", "LeadTime", "Babies"):
        if col in limits and has(col) and clean[col] > limits[col]:
            errors.append(f"{col} is above the supported limit of {limits[col]}")
    if has("StaysInWeekendNights", "StaysInWeekNights"):
        nights = clean["StaysInWeekendNights"] + clean["StaysInWeekNights"]
        if nights < 1:
            errors.append("the stay must have at least 1 night")
        if "TotalNights" in limits and nights > limits["TotalNights"]:
            errors.append(f"the stay is above the supported limit of {limits['TotalNights']} nights")

    return {"record": clean, "warnings": warnings, "errors": errors, "defaults_used": defaults_used}


def predict_booking(record, artifacts=None):
    """Predict one booking. Raises ValueError listing every invalid field."""
    pipeline, metadata = artifacts if artifacts is not None else load_artifacts()
    checked = validate_booking(record, metadata)
    if checked["errors"]:
        raise ValueError("; ".join(checked["errors"]))
    frame = pd.DataFrame([checked["record"]], columns=metadata["feature_columns"])
    probability = float(pipeline.predict_proba(frame)[0, 1])
    canceled = probability >= metadata["threshold"]
    return {
        "cancel_probability": probability,
        "predicted_canceled": bool(canceled),
        "label": "Canceled" if canceled else "Not canceled",
        "threshold": metadata["threshold"],
        "model": metadata["model"],
        "warnings": checked["warnings"],
        "defaults_used": checked["defaults_used"],
    }


def ask_for_booking(metadata, ask=input):
    """Prompt for every field; pressing Enter keeps the default."""
    record = {}
    for col in metadata["feature_columns"]:
        if col in metadata["inputs"]["numeric"]:
            info = metadata["inputs"]["numeric"][col]
            hint = f" (training range {info['min']:g} to {info['max']:g})"
        else:
            info = metadata["inputs"]["categorical"][col]
            options = info["categories"]
            shown = ", ".join(options) if len(options) <= 12 else ", ".join(options[:5]) + ", ..."
            hint = f" (options: {shown})"
        answer = ask(f"{col}{hint} [{info['default']}]: ").strip()
        if answer:
            record[col] = answer
    return record


def format_result(result):
    lines = [
        f"Prediction: {result['label']}",
        f"Cancellation probability: {result['cancel_probability']:.1%}"
        f" (decision threshold {result['threshold']:.3f}, model: {result['model']})",
    ]
    if result["defaults_used"]:
        lines.append("Defaults used for: " + ", ".join(result["defaults_used"]))
    lines += [f"Warning: {w}" for w in result["warnings"]]
    return "\n".join(lines)


def run_predict(input_path=None):
    artifacts = load_artifacts()
    if input_path:
        record = json.loads(Path(input_path).read_text(encoding="utf-8"))
    else:
        record = ask_for_booking(artifacts[1])
    try:
        result = predict_booking(record, artifacts)
    except ValueError as error:
        raise SystemExit(f"Invalid booking: {error}")
    print(format_result(result))
    return result