"""Streamlit page for Task A / Subteam 1: ADR regression.

The page reads saved outputs and artifacts. Training, evaluation, tuning and PCA
commands run only through explicit confirmed buttons in the Train / artifacts tab.
Random Forest results are shown alongside the other models.

Run from the repository root:
    streamlit run app/regression.py
"""
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.app.common import set_page_config_once
from src.data.loader import PROJECT_ROOT
from src.inference.regression_inference import (
    LEAKAGE_AND_ID_COLS,
    MONTH_MAP,
    PREPROCESSOR_ARTIFACT,
    SAMPLE_BOOKING,
    ensure_preprocessor_artifact,
    predict_adr,
)
from src.regression.baseline_M2 import regression_metrics

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "regression" / "Milestone 2"
PCA_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "regression" / "pca"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
DATA_DIR = PROJECT_ROOT / "src" / "data" / "regression_data" / "Milestone 2"
RAW_ALL_MODELS = PROJECT_ROOT / "src" / "data" / "All_models_data.csv"
RAW_H2 = PROJECT_ROOT / "data" / "H2.csv"

# Internal model id to reader-friendly display label.
MODEL_LABELS = {
    "linear_regression": "Linear Regression",
    "ridge": "Ridge",
    "lasso": "Lasso",
    "elasticnet": "ElasticNet",
    "xgboost": "XGBoost",
    "random_forest": "Random Forest",
}
# Order shown in the tuning tab; owner models plus teammate's Random Forest.
TUNING_MODELS = ("ridge", "lasso", "elasticnet", "xgboost", "random_forest")
OWNER_TUNING_MODELS = ("ridge", "lasso", "elasticnet", "xgboost")
# Every artifact the page expects, with short labels for the status table.
EXPECTED_ARTIFACTS = (
    ("Preprocessor", "regression_preprocessor.joblib"),
    ("Selected model", "regression_selected_model.joblib"),
    ("Tuned XGBoost", "regression_xgboost_tuned.joblib"),
    ("Tuned Ridge", "regression_ridge_tuned.joblib"),
    ("Tuned Lasso", "regression_lasso_tuned.joblib"),
    ("Tuned ElasticNet", "regression_elasticnet_tuned.joblib"),
    ("Tuned Random Forest", "regression_random_forest_tuned.joblib"),
    ("Linear Regression baseline", "regression_linear_regression.pkl"),
)
# Artifacts offered in the Predict model selector, in display order.
PREDICTION_ARTIFACTS = (
    ("Selected model", "regression_selected_model.joblib"),
    ("Linear Regression baseline", "regression_linear_regression.pkl"),
    ("Tuned Ridge", "regression_ridge_tuned.joblib"),
    ("Tuned Lasso", "regression_lasso_tuned.joblib"),
    ("Tuned ElasticNet", "regression_elasticnet_tuned.joblib"),
    ("Tuned XGBoost", "regression_xgboost_tuned.joblib"),
    ("Tuned Random Forest", "regression_random_forest_tuned.joblib"),
)
# Bare tuned estimators whose saved files do not carry their own labels.
ARTIFACT_MODEL_LABELS = {
    "regression_xgboost_tuned.joblib": ("xgboost", "tuned"),
    "regression_ridge_tuned.joblib": ("ridge", "tuned"),
    "regression_lasso_tuned.joblib": ("lasso", "tuned"),
    "regression_elasticnet_tuned.joblib": ("elasticnet", "tuned"),
    "regression_random_forest_tuned.joblib": ("random_forest", "tuned"),
}
# Text placeholders treated as missing in the shared H2 table.
MISSING_TEXT_VALUES = {"NULL", "NA", "NAN", ""}
# Shared tooltip explaining why raw Agent/Company IDs are not requested.
AGENT_COMPANY_HELP = (
    "Whether the booking has an agent/company. Only presence matters; "
    "the raw Agent/Company ID is dropped by inference."
)
# Post-cleaning splits checked for missing cells; test is deliberately excluded.
POST_CLEANING_FILES = (
    ("Regression cleaned", "regression_cleaned.csv"),
    ("Train", "train_regression.csv"),
    ("Validation", "val_regression.csv"),
)
# Valid arrival-date range learned from the training booking dates.
ARRIVAL_MIN_DATE = date(2015, 7, 1)
ARRIVAL_MAX_DATE = date(2017, 8, 31)
# Per-field numeric bounds taken from training data ranges.
NUMERIC_BOUNDS = {
    "LeadTime": (0, 629),
    "StaysInWeekendNights": (0, 10),
    "StaysInWeekNights": (0, 25),
    "Adults": (0, 4),
    "Children": (0, 3),
    "Babies": (0, 10),
    "IsRepeatedGuest": (0, 1),
    "PreviousCancellations": (0, 21),
    "PreviousBookingsNotCanceled": (0, 72),
    "RequiredCarParkingSpaces": (0, 3),
    "TotalOfSpecialRequests": (0, 5),
}
# Bounds for derived totals enforced by the booking form.
TOTAL_NIGHTS_BOUNDS = (1, 34)
TOTAL_GUESTS_BOUNDS = (1, 12)
# Translucent green row highlight keeps selected-row text readable.
SELECTED_ROW_STYLE = "background-color: rgba(46,160,67,0.35)"
# Explanations for every dropped leakage/ID column shown in Dataset tab.
LEAKAGE_REASONS = {
    "IsCanceled": "Outcome column; not known when the booking is created.",
    "ReservationStatus": "Final reservation status; only known after the stay.",
    "ReservationStatusDate": "Date of the final status; post-booking information.",
    "AssignedRoomType": "Assigned later, after the booking is created.",
    "BookingChanges": "Number of changes made after booking creation.",
    "DaysInWaitingList": "Waiting time after booking creation.",
    "Agent": "Raw agency identifier; replaced by the HasAgent flag.",
    "Company": "Raw company identifier; replaced by the HasCompany flag.",
    "ADR": "Target variable.",
}
# The four arrival-date columns are produced by one date picker.
DATE_FIELDS = ("ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth")
# Form fields exclude date parts, which are derived, and raw Agent/Company.
FORM_FIELDS = [
    name for name in SAMPLE_BOOKING
    if name not in DATE_FIELDS and name not in {"Agent", "Company"}
]


# ----------------------------------------------------------------------------- data access
def _stamp(path):
    """File modification stamp used in cache keys so edits invalidate cached data."""
    # Accept both str and Path inputs from callers.
    path = Path(path)
    try:
        # Missing files return None so their cache entries stay stable.
        return path.stat().st_mtime_ns if path.exists() else None
    except OSError:
        return None


@st.cache_data(show_spinner=False)
def _read_csv_cached(path_str, stamp):
    """Read a CSV once per path+mtime; cached because reruns touch the same tables."""
    # Return None for absent files so callers can show a not-generated hint.
    path = Path(path_str)
    return pd.read_csv(path) if path.exists() else None


@st.cache_data(show_spinner=False)
def _read_json_cached(path_str, stamp):
    """Read a JSON file once per path+mtime; cached like the CSV reader."""
    # JSON is read only when the path exists; callers handle None.
    path = Path(path_str)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def read_csv(path):
    """A saved CSV table, or None when the step that writes it has not been run."""
    path = Path(path)
    # Do not cache missing outputs; the page shows the command to create them.
    if not path.exists():
        return None
    # Absolute path + mtime key invalidates the cached frame when the file changes.
    return _read_csv_cached(str(path.resolve()), _stamp(path))


def read_json(path):
    """A saved JSON file as a dict, or None when it does not exist."""
    path = Path(path)
    # Missing JSON means the generating step has not been run yet.
    if not path.exists():
        return None
    # Use the same path + mtime cache key pattern as CSV reads.
    return _read_json_cached(str(path.resolve()), _stamp(path))


def selection(root):
    """The saved comparison selection, or None."""
    # selection.json records the chosen model, family, config and criterion.
    return read_json(Path(root) / "comparison" / "selection.json")


def gap_table(root):
    """Train/CV/validation RMSE and R2 gaps from model_comparison.csv."""
    # Load the saved comparison table produced by compare.
    table = read_csv(Path(root) / "comparison" / "model_comparison.csv")
    if table is None:
        return None
    # Require the metric columns needed to derive train/CV/validation gaps.
    needed = ["model", "config", "train_RMSE", "cv_RMSE_mean", "val_RMSE",
              "train_R2", "cv_R2_mean", "val_R2"]
    if not all(column in table.columns for column in needed):
        return None
    # Keep identity columns and add derived RMSE gap columns.
    out = table[needed].copy()
    # Positive values mean cross-validation RMSE exceeds training RMSE.
    out["CV RMSE - Train RMSE"] = out["cv_RMSE_mean"] - out["train_RMSE"]
    out["Val RMSE - Train RMSE"] = out["val_RMSE"] - out["train_RMSE"]
    return out


def top_coefficients(root, n=15):
    """The largest absolute OLS coefficients, or None."""
    # Read the OLS coefficient table saved by evaluate.
    table = read_csv(Path(root) / "linear_regression_coefficients.csv")
    if table is None or "coefficient" not in table.columns:
        return None
    out = table.copy()
    # Rank coefficients by absolute magnitude regardless of sign.
    out["abs_coefficient"] = out["coefficient"].abs()
    # Return the largest n coefficients without the temporary abs column.
    return out.sort_values("abs_coefficient", ascending=False).head(n).drop(columns="abs_coefficient")


def xgb_importance(root, kind="gain", n=15):
    """Top XGBoost gain or permutation importances, or None."""
    # Gain and permutation importances live in two separate output CSVs.
    name = "xgboost_baseline_gain_importance.csv" if kind == "gain" else "xgboost_baseline_permutation_importance.csv"
    table = read_csv(Path(root) / name)
    # Show only the top n rows in the Analysis tab.
    return None if table is None else table.head(n)


def rf_importance(root, n=15):
    """Top Random Forest baseline importances, or None."""
    # Random Forest baseline importances are saved in one CSV.
    table = read_csv(Path(root) / "random_forest_baseline_feature_importances.csv")
    return None if table is None else table.head(n)


def tuning_best(root, model):
    """The saved tuning summary JSON for one model, or None."""
    # Tuning summaries are JSON files named by model id.
    return read_json(Path(root) / f"{model}_tuning_best.json")


def tuning_comparison(root, model):
    """The saved baseline-vs-tuned table for one model, or None."""
    # Each model has its own baseline-vs-tuned comparison CSV.
    return read_csv(Path(root) / f"{model}_baseline_vs_tuned.csv")


def tuning_cv_results(root, model):
    """The saved CV search results for one model, or None."""
    # Each tuning run saves its cross-validation candidate table.
    return read_csv(Path(root) / f"{model}_tuning_cv_results.csv")


def top_cv_results(table, n=10):
    """The first n CV candidates, best RMSE first when a rank column exists."""
    # Return None when the tuning result file has not been generated.
    if table is None:
        return None
    # Work on a copy so cached tables are not mutated by sorting.
    out = table.copy()
    # Prefer the explicit rank column, then fall back to mean RMSE.
    if "rank_test_RMSE" in out.columns:
        out = out.sort_values("rank_test_RMSE")
    elif "mean_test_RMSE" in out.columns:
        out = out.sort_values("mean_test_RMSE")
    # Keep only the leading configurations requested by the page.
    return out.head(n)


def tuning_method(best):
    """Human-readable search method from a tuning summary, including RandomizedSearchCV."""
    # Most tuning runs store 'search'; Optuna runs store 'optimiser'.
    method = best.get("search") or best.get("optimiser") if best else None
    if method:
        return str(method)
    # RandomizedSearchCV JSON stores n_iter instead of a method name.
    if best and "n_iter" in best:
        return f"RandomizedSearchCV ({best['n_iter']} candidates)"
    # No recognised method metadata means no caption.
    return ""


def tuning_improvement(table):
    """A sentence comparing tuned and baseline rows in a baseline-vs-tuned table."""
    if table is None or "config" not in table.columns:
        return ""
    # Normalise config labels so baseline/tuned rows are easy to find.
    configs = table["config"].astype(str).str.lower()
    # Separate the untuned baseline row and the tuned row.
    baseline = table[configs.str.startswith("baseline")]
    tuned = table[configs.str.startswith("tuned")]
    # Return empty when either comparison row is absent.
    if baseline.empty or tuned.empty:
        return ""
    # Compare the first baseline row with the first tuned row.
    base, best = baseline.iloc[0], tuned.iloc[0]
    # Accumulate readable delta phrases for each available metric.
    parts = []
    # Show both CV and validation RMSE deltas when present.
    for label, column in (("CV RMSE", "cv_RMSE_mean"), ("validation RMSE", "val_RMSE")):
        if column in table.columns:
            # Tuned minus baseline: negative means the tuned model improved.
            delta = float(best[column]) - float(base[column])
            parts.append(f"{label} {delta:+.4f}")
    if not parts:
        return ""
    # Check improvement on both CV and validation RMSE.
    improved = all(float(best[column]) < float(base[column])
                   for column in ("cv_RMSE_mean", "val_RMSE") if column in table.columns)
    # Use a plain-language verdict for the info banner.
    verdict = "improved on both CV and validation" if improved else "did not improve on both CV and validation"
    return f"Tuned {verdict}; " + ", ".join(parts) + "."


def search_space_table(best):
    """Search space as a table with setting, type, range and best value."""
    if not best or "search_space" not in best:
        return None
    # Build table rows from the saved search-space specification.
    rows = []
    # Describe each hyperparameter's allowed values or numeric bounds.
    for key, spec in best["search_space"].items():
        # Grid spaces store the explicit list of candidate values.
        if "values" in spec:
            value_range = ", ".join(str(value) for value in spec["values"])
        # Optuna spaces store low/high numeric bounds instead.
        elif "low" in spec and "high" in spec:
            value_range = f"{spec['low']} to {spec['high']}"
        else:
            value_range = ""
        # Strip sklearn's model__ prefix and collect the row values.
        rows.append({
            "Setting": key.removeprefix("model__"),
            "Type": spec.get("type", ""),
            "Range": value_range,
            "Log scale": bool(spec.get("log", False)),
            # Attach the winning value when it is available.
            "Best": best.get("best_params", {}).get(key),
        })
    return pd.DataFrame(rows)


def best_params_table(best):
    """Best parameters as a two-column table."""
    # Only build the table when the summary contains best parameters.
    if not best or "best_params" not in best:
        return None
    # Turn the best_params mapping into a two-column table.
    return pd.DataFrame(
        [{"Setting": key.removeprefix("model__"), "Value": value}
         for key, value in best["best_params"].items()]
    )


def artifact_model_labels(model_path):
    """(model_name, config) for a tuned bare-estimator artifact, or None for bundles."""
    # Bare tuned artifacts are identified by their canonical filenames.
    return ARTIFACT_MODEL_LABELS.get(Path(model_path).name)


def apply_artifact_labels(result, model_path):
    """Replace predict_adr's generic labels for bare artifacts with page labels."""
    # Only rewrite label columns if predict_adr returned them and a label exists.
    labels = artifact_model_labels(model_path)
    if labels is None or "Model" not in result.columns or "Config" not in result.columns:
        return result
    # Avoid modifying the caller's DataFrame in place.
    out = result.copy()
    # predict_adr labels bare estimators generically as loaded_regressor.
    generic = out["Model"].astype(str) == "loaded_regressor"
    # Replace the generic labels only on rows using the generic label.
    if generic.any():
        out.loc[generic, "Model"] = labels[0]
        out.loc[generic, "Config"] = labels[1]
    return out


@st.cache_resource(show_spinner=False)
def _expected_feature_columns_cached(path_str, stamp):
    """Load preprocessor feature_columns once per artifact path+mtime."""
    # joblib.load is cached on path+mtime by Streamlit's resource cache.
    payload = joblib.load(path_str)
    # Only dict preprocessor bundles record feature_columns.
    columns = payload.get("feature_columns") if isinstance(payload, dict) else None
    # Return an immutable tuple so Streamlit can cache it safely.
    return tuple(columns) if columns is not None else None


def expected_feature_columns(preprocessor_path):
    """Feature columns recorded in the saved preprocessor artifact, or None."""
    # Resolve the artifact path before checking whether it exists.
    path = Path(preprocessor_path)
    if not path.exists():
        return None
    # Convert load errors into None at this display-oriented helper.
    try:
        # Pass the resolved path and modification stamp to the cached loader.
        columns = _expected_feature_columns_cached(str(path.resolve()), _stamp(path))
    except Exception:
        # Load failure means the expected columns are unavailable.
        return None
    # Expose a fresh list so callers cannot mutate the cached tuple.
    return list(columns) if columns is not None else None


@st.cache_resource(show_spinner=False)
def _loaded_feature_names_cached(path_str, stamp):
    """Load a model artifact once per path+mtime and return its stored feature names."""
    # Loading or inspecting errors are surfaced as a status string.
    try:
        # Load through Streamlit's resource cache keyed on path+mtime.
        payload = joblib.load(path_str)
    except Exception as error:
        return "error", str(error)
    # Bundles wrap the estimator under 'estimator'; bare artifacts already are one.
    estimator = (
        payload["estimator"]
        if isinstance(payload, dict) and "estimator" in payload
        else payload
    )
    # Some estimators expose feature_names_in_ only when fitted on a DataFrame.
    try:
        # Read feature names stored by sklearn when the estimator exposes them.
        feature_names = getattr(estimator, "feature_names_in_", None)
    except Exception:
        feature_names = None
    # A missing attribute is unknown compatibility, not automatically stale.
    if feature_names is None:
        return "unknown", None
    # Store a stringified name list for easy set comparison.
    return "ok", tuple(str(name) for name in feature_names)


def artifact_compatibility(path, expected_columns):
    """Compare a model's feature_names_in_ with expected preprocessor columns.

    Returns (status, message) with status "ok", "stale" or "unknown".
    "unknown" means the estimator stores no feature_names_in_ and is treated as ok.
    """
    # Inspect feature names via the path+mtime cached loader.
    path = Path(path)
    # Load/inspection errors are treated as unknown and do not block prediction.
    state, payload = _loaded_feature_names_cached(str(path.resolve()), _stamp(path))
    # Surface the inspection error in the compatibility message.
    if state == "error":
        return "unknown", f"Could not inspect the artifact ({payload}); treating it as ok."
    # No feature_names_in_ means compatibility cannot be judged.
    if state == "unknown":
        return (
            "unknown",
            "The artifact stores no feature_names_in_; compatibility is unknown (treated as ok).",
        )
    # Build sets so ordering differences do not affect compatibility.
    model_features = set(payload)
    # Expected columns come from the saved preprocessor, as strings.
    expected_features = {str(name) for name in (expected_columns or [])}
    # Features missing from the model are stale.
    missing = sorted(expected_features - model_features)
    # Extra model features are also stale because inputs cannot provide them.
    extra = sorted(model_features - expected_features)
    # Exact equality means the artifact matches the preprocessor.
    if not missing and not extra:
        return "ok", f"Feature names match the preprocessor ({len(expected_features)} features)."
    # Preview only the first few mismatches to keep the message compact.
    missing_preview = ", ".join(missing[:3]) if missing else "none"
    # Same compact preview for extra features.
    extra_preview = ", ".join(extra[:3]) if extra else "none"
    # Compose a detailed stale-artifact explanation.
    message = (
        f"Stale artifact: trained on a different feature set. "
        f"{len(missing)} expected feature(s) missing from the model "
        f"(first 3: {missing_preview}); "
        f"{len(extra)} extra model feature(s) not in the preprocessor "
        f"(first 3: {extra_preview})."
    )
    # Return both status and message for display in tables/predict errors.
    return "stale", message


@st.cache_resource(show_spinner=False)
def _selected_model_names_cached(path_str, stamp):
    """Load the selected bundle once per path+mtime and return its model/config names."""
    # Selected-model bundles store model_name and config for their label.
    payload = joblib.load(path_str)
    # Bundles are dicts; unexpected formats simply produce the default label.
    if isinstance(payload, dict):
        # Extract the two fields used in the selected-model label.
        return payload.get("model_name"), payload.get("config")
    # Fallback when payload is not a dict.
    return None, None


def selected_model_label(path):
    """Display label for the selected-model bundle."""
    path = Path(path)
    # Handle read errors gracefully so the page still renders.
    try:
        # Load names through the cached helper.
        model_name, config = _selected_model_names_cached(str(path.resolve()), _stamp(path))
    except Exception:
        return "Selected model"
    # Only include parenthesised metadata when both fields are non-empty.
    if model_name and config:
        # Selected-model label used in the status list and Predict selector.
        return f"Selected model ({model_name}, {config})"
    # Generic fallback label when metadata is unavailable.
    return "Selected model"


def artifact_status(artifact_dir):
    """Present/missing status and compatibility for every expected regression artifact."""
    # Coerce caller input to Path for simpler joins below.
    artifact_dir = Path(artifact_dir)
    # Expected feature names come from the saved preprocessor artifact.
    expected = expected_feature_columns(artifact_dir / "regression_preprocessor.joblib")
    # Collect one status row per expected artifact.
    rows = []
    # Iterate the canonical registry so missing files are shown too.
    for label, name in EXPECTED_ARTIFACTS:
        path = artifact_dir / name
        # Stat the file only when it exists to avoid OSError.
        present = path.exists()
        # Keep the stat result for size and modified-time columns.
        stat = path.stat() if present else None
        if not present:
            # Missing artifacts are reported distinctly from incompatible ones.
            compatible = "missing"
        # The preprocessor is the reference artifact, so it is always ok when present.
        elif name == "regression_preprocessor.joblib":
            compatible = "ok"
        # Without expected columns compatibility cannot be determined.
        elif expected is None:
            compatible = "unknown"
        else:
            # Other artifacts are compared against the preprocessor feature list.
            compatible, _ = artifact_compatibility(path, expected)
        # Build the display row with presence, compatibility, size and mtime.
        rows.append({
            "Artifact": label,
            "File": name,
            "Status": "present" if present else "missing",
            "Compatible": compatible,
            "Size (KB)": round(stat.st_size / 1024, 1) if stat else None,
            "Modified": pd.to_datetime(stat.st_mtime, unit="s") if stat else None,
        })
    # Return a DataFrame so the page can render it directly.
    return pd.DataFrame(rows)


def selected_fallback_model(artifact_dir, selection_path):
    """Predict selector entry for selection.json's model when the bundle is absent."""
    # If the selected-model bundle exists, the selector already lists it.
    artifact_dir = Path(artifact_dir)
    # Return early when the primary selected artifact is present.
    if (artifact_dir / "regression_selected_model.joblib").exists():
        return None
    # Read selection.json to discover which tuned model was chosen.
    chosen = read_json(selection_path)
    # Ignore missing or malformed selection metadata.
    if not isinstance(chosen, dict):
        return None
    # Normalise the model and config strings before forming the filename.
    model = str(chosen.get("selected_model", "")).strip()
    # Both fields are required to construct the artifact filename.
    config = str(chosen.get("config", "")).strip()
    # Return None when selection.json lacks model or config.
    if not model or not config:
        return None
    # Look for the bare tuned artifact corresponding to the selection.
    name = f"regression_{model}_{config}.joblib"
    # Only offer the fallback if that artifact actually exists.
    path = artifact_dir / name
    if not path.exists():
        # Stop when the selected tuned artifact file does not exist.
        return None
    expected = expected_feature_columns(artifact_dir / "regression_preprocessor.joblib")
    # Require expected preprocessor columns to check compatibility.
    if expected is None:
        # Absent preprocessor means the fallback cannot be validated.
        return None
    # Reject fallback artifacts whose feature names are stale.
    compatibility, message = artifact_compatibility(path, expected)
    # A stale fallback would fail prediction, so omit it entirely.
    if compatibility == "stale":
        return None
    # Label the fallback so the source of the chosen model is clear.
    label = f"Selected per selection.json ({model}, {config}) - from {name}"
    # Return selector metadata matching the shape of normal model entries.
    return {
        "label": label,
        "base_label": label,
        "path": path,
        "name": name,
        "compatibility": compatibility,
        "compatibility_message": message,
        # Fallback entries are always usable, hence not marked stale.
        "stale": False,
        # Mark this entry as coming from selection.json metadata.
        "fallback": True,
    }


def prediction_models(artifact_dir):
    """Saved models listed on the Predict tab; stale ones are marked "(stale)"."""
    artifact_dir = Path(artifact_dir)
    # Expected columns let each model artifact be checked for staleness.
    expected = expected_feature_columns(artifact_dir / "regression_preprocessor.joblib")
    # Build selector entries for every present prediction artifact.
    models = []
    # Iterate the registry so ordering matches the intended UI order.
    for label, name in PREDICTION_ARTIFACTS:
        path = artifact_dir / name
        # Skip artifacts that are not on disk.
        if not path.exists():
            continue
        # Selected-model bundle gets its dynamic label from bundle metadata.
        if name == "regression_selected_model.joblib":
            # Replace the static registry label with the dynamic one.
            label = selected_model_label(path)
        if expected is None:
            # Without preprocessor columns compatibility is unknown but allowed.
            compatibility, message = "unknown", "Preprocessor feature columns unavailable."
        else:
            # Compare model feature names with the preprocessor.
            compatibility, message = artifact_compatibility(path, expected)
        # Stale entries stay listed but are disabled in the UI.
        stale = compatibility == "stale"
        # Stale entries keep their base label and gain a '(stale)' suffix.
        models.append({
            "label": f"{label} (stale)" if stale else label,
            "base_label": label,
            "path": path,
            "name": name,
            "compatibility": compatibility,
            # Keep compatibility message for the warning shown when selected.
            "compatibility_message": message,
            # Flag selector entries that must be disabled.
            "stale": stale,
        })
    return models


def missing_value_counts(frame):
    """Per-column missing counts, including NaN and NULL/NA/NAN/blank text."""
    # One row per column summarises placeholder-aware missing counts.
    rows = []
    # Scan columns in original data order.
    for column in frame.columns:
        # Grab the column Series to build the missing mask.
        series = frame[column]
        # Treat literal NULL/NA/NAN/blank strings as missing too.
        text = series.astype(str).str.strip().str.upper()
        # Combine true NaN/None values with text placeholder matches.
        mask = series.isna() | text.isin(MISSING_TEXT_VALUES)
        # Record the column name and integer missing count.
        rows.append({"column": column, "missing": int(mask.sum())})
    # Return a two-column table for direct display.
    return pd.DataFrame(rows, columns=["column", "missing"])


@st.cache_data(show_spinner=False)
def _raw_overview_cached(path_str, stamp):
    """Compute the shared-table overview once per file path+mtime."""
    # Read the shared table once per path+mtime.
    frame = pd.read_csv(path_str)
    # Dtypes table with explicit column names for the page.
    dtypes = frame.dtypes.astype(str).rename("dtype").rename_axis("column").reset_index()
    # Count missing values using the placeholder-aware helper.
    missing = missing_value_counts(frame)
    # Describe every column (numeric and text) in one table.
    describe = frame.describe(include="all").transpose().rename_axis("column").reset_index()
    # Bundle all overview tables and counts for the cached caller.
    return {
        "rows": len(frame),
        "columns": frame.shape[1],
        "duplicates": int(frame.duplicated().sum()),
        "dtypes": dtypes,
        "missing": missing,
        # Include the describe table in the same cached dictionary.
        "describe": describe,
    }


def raw_overview(root):
    """Rows, columns, dtypes, missing values, duplicates and describe for All_models_data.csv."""
    # Resolve the shared upstream-cleaned table path.
    path = Path(root) / "src" / "data" / "All_models_data.csv"
    # Missing file means the Dataset tab should show regeneration guidance.
    if not path.exists():
        return None
    # Delegate to the cached overview builder using path+mtime.
    return _raw_overview_cached(str(path.resolve()), _stamp(path))


@st.cache_data(show_spinner=False)
def _raw_h2_shape_cached(path_str, stamp):
    """Count raw H2 rows and columns without holding the whole file in cache."""
    # Read just the first column to count rows efficiently.
    rows = len(pd.read_csv(path_str, usecols=[0]))
    # Read only the header to count columns without loading data.
    columns = len(pd.read_csv(path_str, nrows=0).columns)
    # Return the raw shape dictionary used in the page caption.
    return {"rows": rows, "columns": columns}


def raw_h2_shape(root):
    """Shape of the full raw H2 file, or None."""
    # Resolve the raw H2 dataset path.
    path = Path(root) / "data" / "H2.csv"
    # Return None when the raw dataset is absent.
    if not path.exists():
        return None
    # Use the path+mtime cached shape reader.
    return _raw_h2_shape_cached(str(path.resolve()), _stamp(path))


@st.cache_data(show_spinner=False)
def _cleaning_summary_cached(keys):
    """Load only the first column of each split so test ADR values are never loaded."""
    # Build one row per requested dataset using only its first column.
    rows = []
    # The row loop ensures test data is counted without loading ADR values.
    for label, path_str in keys:
        # Read first column only; len gives the row count safely.
        rows.append({"Dataset": label, "Rows": len(pd.read_csv(path_str, usecols=[0]))})
    # Return the two-column display table.
    return pd.DataFrame(rows)


def cleaning_summary(root):
    """Raw, cleaned and split row counts; only the test split's row count is loaded."""
    # Resolve all six dataset paths under the project root.
    root = Path(root)
    # Map readable display labels to their source CSV paths.
    paths = {
        "Raw H2 (data/H2.csv)": root / "data" / "H2.csv",
        "Shared upstream-cleaned table (All_models_data.csv)": root / "src" / "data" / "All_models_data.csv",
        "Cleaned (regression_cleaned.csv)": root / "src" / "data" / "regression_data" / "Milestone 2" / "regression_cleaned.csv",
        "Train (train_regression.csv)": root / "src" / "data" / "regression_data" / "Milestone 2" / "train_regression.csv",
        "Validation (val_regression.csv)": root / "src" / "data" / "regression_data" / "Milestone 2" / "val_regression.csv",
        "Test (test_regression.csv, row count only)": root / "src" / "data" / "regression_data" / "Milestone 2" / "test_regression.csv",
    }
    # Require every dataset to exist before building the summary table.
    if any(not path.exists() for path in paths.values()):
        # Return None so the caller can show a not-generated message.
        return None
    # Create stable path keys for the cached reader.
    keys = tuple((label, str(path.resolve())) for label, path in paths.items())
    # Delegate counting to the cached first-column loader.
    return _cleaning_summary_cached(keys)


@st.cache_data(show_spinner=False)
def _row_count_chain_cached(keys):
    """Format the row-count chain from cached first-column row counts only."""
    # Count rows using only the first column for every role.
    counts = {role: len(pd.read_csv(path_str, usecols=[0])) for role, path_str in keys}
    # Assemble the one-line chain with explicit test-count wording.
    return (
        f"Raw H2 {counts['h2']:,} -> shared upstream-cleaned table "
        f"(All_models_data.csv) {counts['shared']:,} "
        f"(rows with ADR<=0, zero nights or zero guests removed in "
        f"src/Preprocessing/All models.py) -> regression cleaned {counts['cleaned']:,} "
        f"-> train {counts['train']:,} / validation {counts['val']:,} / "
        f"test {counts['test']:,} (test row count only; test values are never loaded)"
    )


def row_count_chain(root):
    """One-line row-count chain from raw H2 to the regression splits."""
    # Resolve the regression data directory under the root.
    root = Path(root)
    # Map role keys to the six files referenced by the chain.
    data_dir = root / "src" / "data" / "regression_data" / "Milestone 2"
    # Role-keyed paths keep the generated sentence ordering clear.
    paths = {
        "h2": root / "data" / "H2.csv",
        "shared": root / "src" / "data" / "All_models_data.csv",
        "cleaned": data_dir / "regression_cleaned.csv",
        "train": data_dir / "train_regression.csv",
        "val": data_dir / "val_regression.csv",
        "test": data_dir / "test_regression.csv",
    }
    # All files must exist to produce the complete chain.
    if any(not path.exists() for path in paths.values()):
        # Return None when any required file is missing.
        return None
    # Create cache keys from the role/path pairs.
    keys = tuple((role, str(path.resolve())) for role, path in paths.items())
    # Format from cached counts instead of reading values again.
    return _row_count_chain_cached(keys)


@st.cache_data(show_spinner=False)
def _post_cleaning_missing_cached(keys):
    """Count missing cells in the cleaned/train/validation frames only."""
    # Accumulate one summary row per post-cleaning dataset.
    rows = []
    # Iterate the three non-test files supplied by the caller.
    for label, path_str in keys:
        # Load the full table to count missing cells across all columns.
        frame = pd.read_csv(path_str)
        # Reuse the placeholder-aware missing counter.
        counts = missing_value_counts(frame)
        # Row/column counts plus total missing cells form the displayed table.
        rows.append({
            "Dataset": label,
            "Rows": len(frame),
            "Columns": frame.shape[1],
            "Missing cells": int(counts["missing"].sum()),
        })
    # Return a DataFrame for direct rendering.
    return pd.DataFrame(rows)


def post_cleaning_missing(root):
    """Missing-cell counts for post-cleaning splits; the test split is never loaded."""
    # Use the regression data directory under the supplied root.
    data_dir = Path(root) / "src" / "data" / "regression_data" / "Milestone 2"
    # All three post-cleaning splits must exist before summarising.
    if any(not (data_dir / name).exists() for _, name in POST_CLEANING_FILES):
        return None
    # Pair each label with its resolved path to form stable cache keys.
    keys = tuple((label, str((data_dir / name).resolve()))
                 for label, name in POST_CLEANING_FILES)
    # Delegate the full scan to the cached helper.
    return _post_cleaning_missing_cached(keys)


@st.cache_data(show_spinner=False)
def _train_adr_cached(path_str, stamp):
    """Summarise the training ADR column and build its histogram once per mtime."""
    # Load only the training ADR column; no other split is read.
    adr = pd.read_csv(path_str, usecols=["ADR"])["ADR"]
    # Use pandas describe and append skew for the summary table.
    summary = adr.describe().rename("value").rename_axis("statistic").reset_index()
    # Append skew as an extra statistic row.
    summary.loc[len(summary)] = {"statistic": "skew", "value": float(adr.skew())}
    # Histogram with 30 equal-width bins for the bar chart.
    counts, edges = np.histogram(adr, bins=30)
    # Label each bin with its numeric range and count.
    histogram = pd.DataFrame({
        "ADR bin": [f"{edges[i]:.1f} to {edges[i + 1]:.1f}" for i in range(len(counts))],
        "Bookings": counts,
    })
    # Return both the summary and histogram in one cached dict.
    return {"summary": summary, "histogram": histogram}


def train_adr(root):
    """ADR summary and histogram from the training split only."""
    # Resolve the training split path explicitly.
    path = Path(root) / "src" / "data" / "regression_data" / "Milestone 2" / "train_regression.csv"
    # Skip reading when the split has not been generated.
    if not path.exists():
        return None
    # Read cached ADR statistics keyed by path+mtime.
    return _train_adr_cached(str(path.resolve()), _stamp(path))


@st.cache_resource(show_spinner=False)
def _preprocessor_options_cached(path_str, stamp):
    """Load encoder categories and country grouping once per preprocessor mtime."""
    # Load the preprocessor bundle whose encoder stores category options.
    payload = joblib.load(path_str)
    # The encoder may be absent in an older/incomplete artifact.
    encoder = payload.get("encoder")
    if encoder is None:
        return None
    # Pair each input column name with its fitted category list.
    options = {column: list(values) for column, values in
               zip(encoder.feature_names_in_, encoder.categories_)}
    # Preserve the explicit top-country ordering when stored.
    top_countries = list(payload.get("top_10_countries", []))
    # Merge top countries first, then remaining categories without duplicates.
    if top_countries and "Country" in options:
        # dict.fromkeys preserves order while deduplicating.
        options["Country"] = list(dict.fromkeys(top_countries + options["Country"]))
    # Return the column-to-options mapping for the form.
    return options


def preprocessor_options(preprocessor_path):
    """Dropdown options from the saved encoder categories, or None."""
    # Resolve the preprocessor artifact path.
    path = Path(preprocessor_path)
    # Return None when the file is missing.
    if not path.exists():
        return None
    # Use the cached resource loader keyed by path+mtime.
    return _preprocessor_options_cached(str(path.resolve()), _stamp(path))


def required_columns():
    """The 24 raw input field names; HasAgent/HasCompany may satisfy Agent/Company."""
    # SAMPLE_BOOKING defines the 24 raw fields needed at prediction time.
    return list(SAMPLE_BOOKING)


def missing_required_columns(frame, required=None):
    """Required columns absent from an uploaded booking table.

    HasAgent/HasCompany satisfy the corresponding Agent/Company requirement because
    inference accepts either representation of the presence flags.
    """
    # Use caller-supplied required list or default to all booking fields.
    required = required_columns() if required is None else list(required)
    # Set lookup makes repeated membership checks cheap.
    columns = set(frame.columns)
    # Accumulate fields with no direct or acceptable alternative column.
    missing = []
    # Direct presence always satisfies a required field.
    for column in required:
        if column in columns:
            continue
        # HasAgent is accepted in place of the raw Agent column.
        if column == "Agent" and "HasAgent" in columns:
            continue
        # HasCompany is accepted in place of the raw Company column.
        if column == "Company" and "HasCompany" in columns:
            continue
        # Record fields that are genuinely missing.
        missing.append(column)
    # Return the order-preserving missing list for the error message.
    return missing


@st.cache_data(show_spinner=False)
def _read_booking_csv_cached(path_str, stamp, max_rows):
    """Read a booking CSV from disk once per path+mtime, preserving literal NULL text."""
    # Keep literal 'NULL' strings instead of pandas converting them to NaN.
    return pd.read_csv(path_str, keep_default_na=False, dtype=str, nrows=max_rows)


def read_booking_csv(source, max_rows=20000):
    """Read a booking CSV without turning the literal text NULL into NaN."""
    # Filesystem sources use the cached path+mtime CSV reader.
    if isinstance(source, (str, Path)):
        # Resolve to absolute path for a stable cache key.
        path = Path(source)
        # Delegate to the cached reader with the file stamp.
        return _read_booking_csv_cached(str(path.resolve()), _stamp(path), max_rows)
    # Uploaded streams are read directly because their content can change.
    return pd.read_csv(source, keep_default_na=False, dtype=str, nrows=max_rows)


def booking_template():
    """One-row CSV template built from SAMPLE_BOOKING."""
    # Wrap SAMPLE_BOOKING in a one-row DataFrame for the CSV template.
    return pd.DataFrame([SAMPLE_BOOKING])


def _presence(value):
    """True when a raw Agent/Company value represents an actual ID rather than NULL/blank."""
    # Treat NULL/NA/NAN/blank text as no ID, everything else as present.
    return str(value).strip().upper() not in MISSING_TEXT_VALUES


def form_validation_error(record):
    """Return a message when total nights or total guests are outside valid bounds."""
    # Total nights and guests are validated across their component fields.
    # Total nights sum both stay-night fields.
    nights = int(record["StaysInWeekendNights"]) + int(record["StaysInWeekNights"])
    # Total guests sum adults, children and babies.
    guests = int(record["Adults"]) + int(record["Children"]) + int(record["Babies"])
    # Require at least one total night.
    if nights < TOTAL_NIGHTS_BOUNDS[0]:
        return "Total nights (weekend + week nights) must be at least 1."
    # Reject total nights above the training-derived maximum.
    if nights > TOTAL_NIGHTS_BOUNDS[1]:
        return f"Total nights (weekend + week nights) must be at most {TOTAL_NIGHTS_BOUNDS[1]}."
    # Require at least one guest overall.
    if guests < TOTAL_GUESTS_BOUNDS[0]:
        return "Total guests (adults + children + babies) must be at least 1."
    # Reject total guests above the training-derived maximum.
    if guests > TOTAL_GUESTS_BOUNDS[1]:
        return f"Total guests (adults + children + babies) must be at most {TOTAL_GUESTS_BOUNDS[1]}."
    # Return None when the record satisfies both total checks.
    return None


def booking_range_issues(frame):
    """Count uploaded rows outside the training ranges; warnings only, never blocking."""
    # Collect column -> number of rows outside training bounds.
    issues = {}
    # Check each numeric field against its training range.
    for column, (low, high) in NUMERIC_BOUNDS.items():
        # Skip columns absent from this uploaded file.
        if column not in frame.columns:
            continue
        # Coerce values to numbers; non-numeric entries become NaN.
        values = pd.to_numeric(frame[column], errors="coerce")
        # Flag rows that cannot be parsed or lie outside the range.
        bad = values.isna() | (values < low) | (values > high)
        # Only report a field when at least one row is problematic.
        if bad.any():
            # Store the violation count keyed by a readable column/range label.
            issues[f"{column} outside {low}-{high}"] = int(bad.sum())

    # Derived total nights use the two night columns.
    night_cols = ["StaysInWeekendNights", "StaysInWeekNights"]
    # Only compute totals when both component columns exist.
    if all(column in frame.columns for column in night_cols):
        # Sum numeric values, propagating NaN for unparseable rows.
        total = sum(pd.to_numeric(frame[column], errors="coerce") for column in night_cols)
        # Load total-night bounds for clarity.
        low, high = TOTAL_NIGHTS_BOUNDS
        # Flag out-of-range or unparseable total-night rows.
        bad = total.isna() | (total < low) | (total > high)
        # Record total-night violations under their own key.
        if bad.any():
            issues[f"Total nights outside {low}-{high}"] = int(bad.sum())

    # Derived total guests use adults, children and babies.
    guest_cols = ["Adults", "Children", "Babies"]
    # Only compute totals when all three guest columns exist.
    if all(column in frame.columns for column in guest_cols):
        # Sum numeric guest counts with NaN for unparseable rows.
        total = sum(pd.to_numeric(frame[column], errors="coerce") for column in guest_cols)
        # Load total-guest bounds for clarity.
        low, high = TOTAL_GUESTS_BOUNDS
        # Flag out-of-range or unparseable total-guest rows.
        bad = total.isna() | (total < low) | (total > high)
        # Record total-guest violations under their own key.
        if bad.any():
            issues[f"Total guests outside {low}-{high}"] = int(bad.sum())

    # Date range checking needs year, month and day columns.
    date_cols = ["ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth"]
    # Only check dates when those three columns are present.
    if all(column in frame.columns for column in date_cols):
        # Parse year values numerically.
        year = pd.to_numeric(frame["ArrivalDateYear"], errors="coerce")
        # Normalise month strings before mapping names.
        month_names = frame["ArrivalDateMonth"].astype(str).str.strip()
        # Accept month names (data format) or numeric months (the form format).
        # Map month names through the shared MONTH_MAP table.
        month = month_names.map(MONTH_MAP)
        # Support numeric months too because the form sends numbers.
        month = month.where(month.notna(), pd.to_numeric(month_names, errors="coerce"))
        # Parse day values numerically.
        day = pd.to_numeric(frame["ArrivalDateDayOfMonth"], errors="coerce")
        # Combine year/month/day and coerce invalid dates to NaT.
        dates = pd.to_datetime(
            pd.DataFrame({"year": year, "month": month, "day": day}), errors="coerce"
        )
        bad = (
            # Flag invalid dates and dates outside the training range.
            dates.isna()
            | (dates < pd.Timestamp(ARRIVAL_MIN_DATE))
            | (dates > pd.Timestamp(ARRIVAL_MAX_DATE))
        )
        # Report date violations with the allowed date range label.
        if bad.any():
            issues[
                f"Arrival date outside {ARRIVAL_MIN_DATE.isoformat()} to {ARRIVAL_MAX_DATE.isoformat()}"
            ] = int(bad.sum())
    # Return the range-issue dictionary for warning display.
    return issues


def sample_arrival_date():
    """The sample booking's arrival date."""
    # Convert the sample booking's month name to a month number.
    month = list(MONTH_MAP).index(SAMPLE_BOOKING["ArrivalDateMonth"]) + 1
    # Reconstruct the sample booking's arrival date.
    return date(int(SAMPLE_BOOKING["ArrivalDateYear"]), month,
                int(SAMPLE_BOOKING["ArrivalDateDayOfMonth"]))


def dataset_week_number(day):
    """The dataset's week rule: weeks start Sunday, week 1 contains Jan 1."""
    # Week 1 contains Jan 1 and weeks start on Sunday per dataset rule.
    jan_1 = date(day.year, 1, 1)
    # Offset by the weekday of Jan 1, then integer-divide into weeks.
    return ((day - jan_1).days + (jan_1.weekday() + 1) % 7) // 7 + 1


def default_booking(arrival=None):
    """The 24-field default booking, equal to SAMPLE_BOOKING for the sample date."""
    # Default to the sample booking's arrival date when none is supplied.
    arrival = sample_arrival_date() if arrival is None else arrival
    # Start from the 24-field sample record and override date fields.
    record = dict(SAMPLE_BOOKING)
    # Update all four derived date fields from the chosen arrival date.
    record.update({
        "ArrivalDateYear": arrival.year,
        "ArrivalDateMonth": list(MONTH_MAP)[arrival.month - 1],
        "ArrivalDateWeekNumber": dataset_week_number(arrival),
        "ArrivalDateDayOfMonth": arrival.day,
    })
    # Return the complete validated-shape booking dictionary.
    return record


def source_label(path):
    """A repository-relative source path for captions."""
    # Resolve symlinks so path comparisons are reliable.
    path = Path(path)
    # Prefer repository-relative paths for source captions.
    try:
        # Compute repository-relative POSIX path for display.
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    # Fall back to the resolved absolute path if outside the project.
    except ValueError:
        return path.as_posix()


def command_for_path(path):
    """The command that creates a missing file."""
    # Resolve path forms before matching filename/path patterns.
    path = Path(path)
    # Filename is enough for most artifact checks.
    name = path.name
    # Lowercase full path helps match outputs subfolders.
    text = path.as_posix().lower()
    # Preprocessor artifact is rebuilt by the Regression_M2 preprocessing script.
    if name == "regression_preprocessor.joblib":
        return "python src/Preprocessing/Regression/Regression_M2.py"
    # Selected model bundle is written by compare.
    if name == "regression_selected_model.joblib":
        return "python main.py compare --task regression"
    # OLS artifact is saved by the dedicated script.
    if name == "regression_linear_regression.pkl":
        return "python src/regression/save_linear_artifact.py"
    # Tuned joblib filenames encode the model id.
    if name.startswith("regression_") and name.endswith("_tuned.joblib"):
        model = name.removeprefix("regression_").removesuffix("_tuned.joblib")
        # Map tuned artifacts to tune commands.
        return f"python main.py tune --task regression --model {model}"
    # Feature-ablation fold tables come from the ablation module.
    if "xgboost_feature_group_ablation" in name:
        return "python -m src.regression.xgboost_feature_ablation_M2"
    # Repeated-CV confirmation outputs come from its module.
    if "feature_set_confirmation" in name:
        return "python -m src.regression.feature_set_confirmation_M2"
    # XGBoost importance files come from the importance module.
    if "xgboost" in name and ("gain_importance" in name or "permutation_importance" in name):
        return "python -m src.regression.xgboost_importance_M2"
    # Random Forest PCA outputs come from the model-specific PCA command.
    if "random_forest_pca" in text:
        return "python main.py pca --task regression --model random_forest"
    # Linear Regression PCA outputs come from the shared PCA command.
    if "linear_regression_pca" in text:
        return "python main.py pca --task regression"
    # Comparison outputs are all produced by compare.
    if name in {"selection.json", "final_test_metrics.csv", "final_test_diagnostics.png",
                "model_comparison.csv", "model_comparison.png"} or "comparison" in text:
        return "python main.py compare --task regression"
    # Shared cleaned table comes from the upstream cleaning script.
    if name == "All_models_data.csv":
        return "python src/Preprocessing/All models.py"
    # Raw H2 data must be restored rather than generated.
    if name == "H2.csv":
        # Raw input data: restore it from the course dataset if missing.
        return "restore data/H2.csv from the raw H2 hotel dataset"
    # Cleaned and split CSVs are regenerated by Regression_M2.
    if name in {"regression_cleaned.csv", "train_regression.csv", "val_regression.csv",
                "test_regression.csv"}:
        # The Milestone 2 preprocessing script regenerates cleaned and split tables.
        return "python src/Preprocessing/Regression/Regression_M2.py"
    # Tuning comparison/coefficient tables are produced by tune.
    if name.endswith("_baseline_vs_tuned.csv") or name.endswith("_tuned_coefficients.csv"):
        model = "random_forest" if name.startswith("random_forest_") else name.split("_", 1)[0]
        return f"python main.py tune --task regression --model {model}"
    # Tuning summaries and CV results are produced by tune.
    if name.endswith("_tuning_best.json") or name.endswith("_tuning_cv_results.csv"):
        model = "random_forest" if name.startswith("random_forest_") else name.split("_", 1)[0]
        return f"python main.py tune --task regression --model {model}"
    # Baseline CV table comes from the baseline command.
    if name in {"baseline_cv_metrics.csv"}:
        return "python main.py baseline --task regression --model linear_regression"
    # Linear evaluation outputs come from evaluate.
    if name in {"baseline_validation_metrics.csv", "linear_regression_coefficients.csv",
                "linear_regression_residuals.png", "linear_regression_predictions_val.csv"}:
        return "python main.py evaluate --task regression --model linear_regression"
    # XGBoost baseline CV metrics come from baseline.
    if name.startswith("xgboost_baseline_cv_metrics"):
        return "python main.py baseline --task regression --model xgboost"
    # XGBoost validation/diagnostic outputs come from evaluate.
    if name.startswith("xgboost_baseline_"):
        return "python main.py evaluate --task regression --model xgboost"
    # Random Forest baseline CV metrics come from baseline.
    if name.startswith("random_forest_baseline_cv_metrics"):
        return "python main.py baseline --task regression --model random_forest"
    # Random Forest validation/diagnostic outputs come from evaluate.
    if name.startswith("random_forest_baseline_"):
        return "python main.py evaluate --task regression --model random_forest"
    # Any unmatched regression output defaults to compare.
    return "python main.py compare --task regression"


# ----------------------------------------------------------------------------- page helpers
def _source(st, path):
    """Show the repository-relative source path of a displayed table or figure."""
    # Caption shows the repository-relative source file path.
    st.caption(f"Source: `{source_label(path)}`")


def _table(st, table, path, label=None):
    """Show a table and its source, or a not-generated-yet note."""
    # Optional bold section label above the table.
    if label:
        st.markdown(f"**{label}**")
    # Missing outputs show the command that creates them.
    if table is None:
        st.info(f"not generated yet, run `{command_for_path(path)}`")
    else:
        # Render the table with full width and no index column.
        st.dataframe(table, width="stretch", hide_index=True)
        # Show source file caption under generated tables.
        _source(st, path)


def _image(st, path, caption=None):
    """Show a saved figure, or a not-generated-yet note."""
    # Resolve caller input to a Path before existence check.
    path = Path(path)
    # Present saved figure when it exists.
    if path.exists():
        # Use a stretch width so figures fit the tab.
        st.image(str(path), caption=caption, width="stretch")
        # Caption identifies the source figure path.
        _source(st, path)
    else:
        # Missing figure shows its generating command.
        st.info(f"not generated yet, run `{command_for_path(path)}`")


def _run_command(st, label, command, key, confirm_text, warning=None):
    """A confirmed subprocess button whose output appears in an expander."""
    # Show a warning above the confirmation control when supplied.
    if warning:
        st.warning(warning)
    # Require an explicit tick before enabling the action button.
    confirmed = st.checkbox(confirm_text, key=f"confirm_{key}")
    # Button is disabled until its confirmation checkbox is true.
    if st.button(label, key=f"button_{key}", disabled=not confirmed):
        # Show a spinner while the subprocess runs.
        with st.spinner(f"Running {label.lower()}..."):
            # Execute the command from the project root and capture its output.
            result = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True)
        # Display command output in an expanded expander.
        with st.expander(f"{label} output", expanded=True):
            # Show the exact command line for reproducibility.
            st.code(" ".join(str(part) for part in command))
            # Print stdout when non-empty.
            if result.stdout:
                st.code(result.stdout)
            # Print stderr when non-empty.
            if result.stderr:
                st.code(result.stderr)
            # A non-zero exit code is shown as an error.
            if result.returncode:
                st.error(f"{label} failed with exit code {result.returncode}.")
            # Zero exit code is shown as success.
            else:
                st.success(f"{label} finished.")


def _run_preprocessor(st):
    """A confirmed button that rebuilds the saved preprocessor artifact."""
    # Preprocessor rebuild also requires explicit confirmation.
    confirmed = st.checkbox("Confirm rebuilding the preprocessor artifact",
                            key="confirm_preprocessor")
    # Disable the rebuild button until confirmed.
    if st.button("Rebuild preprocessor artifact", key="button_preprocessor",
                 disabled=not confirmed):
        # Call the shared inference helper to build the artifact.
        with st.spinner("Rebuilding the preprocessor artifact..."):
            # Attempt the rebuild and catch any error for a clean message.
            try:
                payload = ensure_preprocessor_artifact()
            # Show the command that would regenerate it if the call fails.
            except Exception as error:
                st.error(f"Could not rebuild the preprocessor artifact: {error}")
                st.code("python src/Preprocessing/Regression/Regression_M2.py")
            else:
                # On success show the payload keys inside an expander.
                with st.expander("Preprocessor artifact output", expanded=True):
                    # Confirm completion and expose artifact contents summary.
                    st.success("Preprocessor artifact rebuilt.")
                    # List bundle keys so the user can verify the saved artifact.
                    st.write("Keys:", ", ".join(sorted(payload)))


# ----------------------------------------------------------------------------- tabs
def render_dataset(st):
    """Show shared-table overview, row counts, missing cells, leakage columns and train ADR."""
    # Dataset tab opens with shared cleaned-table overview.
    st.subheader("Shared upstream-cleaned table (All_models_data.csv)")
    # Compute or retrieve the cached overview.
    overview = raw_overview(PROJECT_ROOT)
    # Also count raw H2 rows/columns for context.
    h2 = raw_h2_shape(PROJECT_ROOT)
    if h2 is None:
        # Raw count missing shows how to restore the raw file.
        st.info(f"not generated yet, run `{command_for_path(RAW_H2)}`")
    else:
        # Explain the full raw dataset size.
        st.markdown(
            f"**Raw H2 (`data/H2.csv`)**: {h2['rows']:,} rows x {h2['columns']} columns."
        )
    # Missing shared table shows the cleaning command.
    if overview is None:
        st.info(f"not generated yet, run `{command_for_path(RAW_ALL_MODELS)}`")
    # Three headline metrics: row count, column count and duplicates.
    else:
        columns = st.columns(3)
        # Rows metric uses cached overview count.
        columns[0].metric("Rows", f"{overview['rows']:,}")
        # Columns metric uses cached overview shape.
        columns[1].metric("Columns", f"{overview['columns']:,}")
        # Duplicate-rows metric uses pandas duplicate count.
        columns[2].metric("Duplicate rows", f"{overview['duplicates']:,}")
        # Show dtype table for all columns.
        st.markdown("**Dtypes**")
        # Dtypes are displayed as a regular dataframe.
        st.dataframe(overview["dtypes"], width="stretch", hide_index=True)
        # Show per-column missing counts including text placeholders.
        st.markdown("**Missing values per column (including text placeholders)**")
        # Missing-count table covers placeholder strings too.
        st.dataframe(overview["missing"], width="stretch", hide_index=True)
        # Caption explains NULL placeholders and filled columns.
        st.caption(
            "Missing values include the text 'NULL' used in H2 for Agent/Company. "
            "Children (4 rows) and Country (24 rows) were already filled in the shared cleaning step."
        )
        # Show describe output for all columns.
        st.markdown("**Describe**")
        # Describe table comes from cached overview.
        st.dataframe(overview["describe"], width="stretch", hide_index=True)
        # Source caption points to All_models_data.csv.
        _source(st, RAW_ALL_MODELS)

    # Cleaning summary section shows row counts and missing cells.
    st.subheader("Cleaning summary")
    # Row-count chain explains how the split sizes were reached.
    chain = row_count_chain(PROJECT_ROOT)
    # Show chain when all files exist.
    if chain is not None:
        st.markdown(f"**Row-count chain:** {chain}")
    # Summarise raw/cleaned/split row counts.
    counts = cleaning_summary(PROJECT_ROOT)
    if counts is None:
        # Missing summary shows regeneration command.
        st.info("not generated yet, run `python src/Preprocessing/Regression/Regression_M2.py`")
    else:
        # Render cleaning summary table.
        st.dataframe(counts, width="stretch", hide_index=True)
        # Warn that only the test row count was loaded.
        st.caption("Only the test split's row count is loaded; its ADR values are never loaded.")
    # Count missing cells in cleaned/train/validation frames.
    post_missing = post_cleaning_missing(PROJECT_ROOT)
    # Show post-cleaning missing table when available.
    if post_missing is not None:
        st.markdown("**Missing cells in post-cleaning splits**")
        # Purple warning line shows post-cleaning missing cells.
        st.dataframe(post_missing, width="stretch", hide_index=True)
        # Caption reiterates test-split handling.
        st.caption("Post-cleaning splits have 0 missing cells; only the test split's row count is loaded.")

    st.subheader("Dropped leakage and ID columns")
    # List leakage/ID columns and why each is excluded.
    leakage = pd.DataFrame(
        [{"Column": column, "Reason": LEAKAGE_REASONS.get(column, "Excluded from booking-time inputs.")}
         for column in LEAKAGE_AND_ID_COLS]
    )
    # Render leakage explanation table.
    st.dataframe(leakage, width="stretch", hide_index=True)
    # Cite inference module as source of the column list.
    st.caption("Source: `src/inference/regression_inference.py` (`LEAKAGE_AND_ID_COLS`).")

    st.subheader("ADR on the training split only")
    # ADR summary and histogram use the training split only.
    adr = train_adr(PROJECT_ROOT)
    if adr is None:
        # Missing split shows its regeneration command.
        st.info("not generated yet, run `python src/Preprocessing/Regression/Regression_M2.py`")
    else:
        # Render ADR summary statistics.
        st.dataframe(adr["summary"], width="stretch", hide_index=True)
        # Histogram heading.
        st.markdown("**Histogram**")
        # Bar chart bins ADR ranges against booking counts.
        st.bar_chart(adr["histogram"].set_index("ADR bin"))
        # Source caption identifies training split file.
        st.caption("Source: `src/data/regression_data/Milestone 2/train_regression.csv`.")


def render_lr(st, root):
    """Show Linear Regression CV/validation metrics, residuals and coefficients."""
    # Linear Regression CV metrics table and source.
    _table(st, read_csv(root / "baseline_cv_metrics.csv"),
           root / "baseline_cv_metrics.csv", "5-fold training CV")
    # Linear Regression validation metrics table.
    _table(st, read_csv(root / "baseline_validation_metrics.csv"),
           root / "baseline_validation_metrics.csv", "Validation metrics")
    # Residual diagnostics figure.
    _image(st, root / "linear_regression_residuals.png",
           "Linear Regression validation residuals")
    # Top 15 absolute coefficients table.
    _table(st, top_coefficients(root), root / "linear_regression_coefficients.csv",
           "Top 15 coefficients by absolute size")
    # Caption explains coefficient instability caused by collinearity.
    st.caption(
        "OLS coefficients are unstable because several features are collinear "
        "(e.g. the arrival date features and the two 'Undefined' dummy columns); "
        "predictions are unaffected."
    )


def render_lr_pca(st, root):
    """Show Linear Regression PCA explained variance, loadings and comparison."""
    # PCA explained variance table.
    _table(st, read_csv(root / "linear_regression_pca_explained_variance.csv"),
           root / "linear_regression_pca_explained_variance.csv", "Explained variance")
    # PCA variance plot.
    _image(st, root / "linear_regression_pca_explained_variance.png",
           "Linear Regression PCA explained variance")
    # Model comparison with/without PCA.
    _table(st, read_csv(root / "linear_regression_pca_model_comparison.csv"),
           root / "linear_regression_pca_model_comparison.csv", "With vs without PCA")
    # Validation PC1-PC2 scatter.
    _image(st, root / "linear_regression_pca_2d_adr.png",
           "Validation bookings in PC1-PC2 space")
    # Top component loadings table.
    _table(st, read_csv(root / "linear_regression_pca_top_loadings.csv"),
           root / "linear_regression_pca_top_loadings.csv", "Top loadings")


def render_xgboost(st, root):
    """Show XGBoost baseline CV/validation metrics and feature importances."""
    # XGBoost baseline CV metrics.
    _table(st, read_csv(root / "xgboost_baseline_cv_metrics.csv"),
           root / "xgboost_baseline_cv_metrics.csv", "5-fold training CV")
    # XGBoost validation metrics.
    _table(st, read_csv(root / "xgboost_baseline_validation_metrics.csv"),
           root / "xgboost_baseline_validation_metrics.csv", "Validation metrics")
    # XGBoost diagnostics figure.
    _image(st, root / "xgboost_baseline_diagnostics.png",
           "Untuned XGBoost diagnostics")
    # Top 15 gain importances.
    _table(st, xgb_importance(root, "gain"), root / "xgboost_baseline_gain_importance.csv",
           "Top 15 gain importances")
    # Top 15 validation permutation importances.
    _table(st, xgb_importance(root, "permutation"),
           root / "xgboost_baseline_permutation_importance.csv",
           "Top 15 validation permutation importances")


def render_random_forest(st, root):
    """Show saved Random Forest baseline, tuning and importance outputs."""
    # Random Forest baseline CV metrics.
    _table(st, read_csv(root / "random_forest_baseline_cv_metrics.csv"),
           root / "random_forest_baseline_cv_metrics.csv", "5-fold training CV")
    # Random Forest validation metrics.
    _table(st, read_csv(root / "random_forest_baseline_validation_metrics.csv"),
           root / "random_forest_baseline_validation_metrics.csv", "Validation metrics")
    # Random Forest diagnostics figure.
    _image(st, root / "random_forest_baseline_diagnostics.png",
           "Random Forest baseline diagnostics")
    # Top 15 Random Forest feature importances.
    _table(st, rf_importance(root), root / "random_forest_baseline_feature_importances.csv",
           "Top 15 feature importances")
    # Baseline vs tuned comparison table.
    _table(st, read_csv(root / "random_forest_baseline_vs_tuned.csv"),
           root / "random_forest_baseline_vs_tuned.csv", "Baseline vs tuned")


def render_rf_pca(st, root):
    """Show saved Random Forest PCA comparison outputs."""
    # Random Forest PCA model comparison table.
    _table(st, read_csv(root / "random_forest_pca_comparison.csv"),
           root / "random_forest_pca_comparison.csv", "Original features vs PCA")
    # Random Forest PCA comparison figure.
    _image(st, root / "random_forest_pca_comparison.png",
           "Random Forest PCA comparison")


def render_analysis(st, root, pca_root):
    """Show every model's analysis outputs and the train/CV/validation gap table."""
    # Nested analysis tabs for each model/representation.
    tabs = st.tabs(["Linear Regression", "LR + PCA", "XGBoost",
                    "Random Forest", "RF + PCA"])
    # Linear Regression section.
    with tabs[0]:
        render_lr(st, root)
    # Linear Regression PCA section.
    with tabs[1]:
        render_lr_pca(st, pca_root)
    # XGBoost section.
    with tabs[2]:
        render_xgboost(st, root)
    # Random Forest section.
    with tabs[3]:
        render_random_forest(st, root)
    # Random Forest PCA section.
    with tabs[4]:
        render_rf_pca(st, root)

    # Gap table compares train/CV/validation RMSE.
    st.subheader("Train vs CV vs validation gap")
    # Gap table derived from model_comparison.csv.
    _table(st, gap_table(root), root / "comparison" / "model_comparison.csv",
           "Gap table from model_comparison.csv")
    # Explain how to interpret positive gap values.
    st.caption("Positive CV/validation gaps mean the model scores worse out of sample than on train.")


def render_artifacts(st):
    """Show artifact status and confirmed buttons for training/evaluation commands."""
    # Artifact readiness section.
    st.subheader("Expected artifacts")
    # Status table lists presence and compatibility for each artifact.
    st.dataframe(artifact_status(ARTIFACT_DIR), width="stretch", hide_index=True)
    # Caption explains how compatibility is judged.
    st.caption(
        "Compatible compares each saved estimator's feature names with the saved "
        "preprocessor's feature_columns. Stale artifacts are marked in Predict and disabled."
    )

    # Actions section starts with confirmation guidance.
    st.subheader("Training and evaluation actions")
    # Every action requires pressing its confirmation checkbox first.
    st.caption("Each button is disabled until its confirmation checkbox is ticked.")
    # Warning describes overwrite and runtime implications.
    st.warning("Commands overwrite existing saved outputs. Tuning can take minutes and runs on the training split only.")
    # Preprocessor rebuild action.
    _run_preprocessor(st)
    # Linear Regression artifact training action.
    _run_command(
        st,
        "Train Linear Regression baseline and save .pkl",
        [sys.executable, "src/regression/save_linear_artifact.py"],
        "linear_artifact",
        "Confirm training the Linear Regression baseline",
        warning="Overwrites artifacts/regression_linear_regression.pkl.",
    )
    # Linear Regression baseline CV action.
    _run_command(
        st,
        "Run Linear Regression baseline",
        [sys.executable, "main.py", "baseline", "--task", "regression", "--model", "linear_regression"],
        "linear_baseline",
        "Confirm running Linear Regression baseline",
        warning="Overwrites existing Linear Regression baseline outputs.",
    )
    # Linear Regression evaluation action.
    _run_command(
        st,
        "Run Linear Regression evaluation",
        [sys.executable, "main.py", "evaluate", "--task", "regression", "--model", "linear_regression"],
        "linear_evaluate",
        "Confirm running Linear Regression evaluation",
        warning="Overwrites existing Linear Regression validation outputs.",
    )
    # Linear Regression PCA action.
    _run_command(
        st,
        "Run Linear Regression PCA",
        [sys.executable, "main.py", "pca", "--task", "regression"],
        "linear_pca",
        "Confirm running Linear Regression PCA",
        warning="Overwrites existing Linear Regression PCA outputs.",
    )
    # XGBoost baseline action.
    _run_command(
        st,
        "Run XGBoost baseline",
        [sys.executable, "main.py", "baseline", "--task", "regression", "--model", "xgboost"],
        "xgboost_baseline",
        "Confirm running XGBoost baseline",
        warning="Overwrites existing XGBoost baseline outputs.",
    )
    # XGBoost evaluation action.
    _run_command(
        st,
        "Run XGBoost evaluation",
        [sys.executable, "main.py", "evaluate", "--task", "regression", "--model", "xgboost"],
        "xgboost_evaluate",
        "Confirm running XGBoost evaluation",
        warning="Overwrites existing XGBoost validation outputs.",
    )
    # Owner tuning actions for Ridge, Lasso, ElasticNet and XGBoost.
    for model in OWNER_TUNING_MODELS:
        _run_command(
            st,
            f"Run {MODEL_LABELS[model]} tuning",
            [sys.executable, "main.py", "tune", "--task", "regression", "--model", model],
            f"tune_{model}",
            f"Confirm running {MODEL_LABELS[model]} tuning",
            warning=f"{MODEL_LABELS[model]} tuning can take minutes and overwrites existing tuning outputs.",
        )
    # Random Forest actions, kept confirm-first like the owner models.
    for key, label, args, confirm, warning in (
        (
            "random_forest_baseline",
            "Run Random Forest baseline",
            ["baseline", "--task", "regression", "--model", "random_forest"],
            "Confirm running Random Forest baseline",
            "Overwrites existing Random Forest baseline outputs.",
        ),
        (
            "random_forest_evaluate",
            "Run Random Forest evaluation",
            ["evaluate", "--task", "regression", "--model", "random_forest"],
            "Confirm running Random Forest evaluation",
            "Overwrites existing Random Forest validation outputs.",
        ),
        (
            "random_forest_tune",
            "Run Random Forest tuning",
            ["tune", "--task", "regression", "--model", "random_forest"],
            "Confirm running Random Forest tuning",
            "Random Forest tuning can take minutes and overwrites existing tuning outputs.",
        ),
        (
            "random_forest_pca",
            "Run Random Forest PCA",
            ["pca", "--task", "regression", "--model", "random_forest"],
            "Confirm running Random Forest PCA",
            "Overwrites existing Random Forest PCA outputs.",
        ),
    ):
        _run_command(
            st,
            label,
            [sys.executable, "main.py", *args],
            key,
            confirm,
            warning=warning,
        )

    # Compare command is display-only because it reads the test split.
    st.subheader("Shared comparison command (terminal only)")
    # Show the exact locked-test compare command.
    st.code("python main.py compare --task regression")
    # Caption explains why the page never executes it.
    st.caption(
        "This command reads the locked test split once to report final metrics, "
        "so the page only displays it and never runs it."
    )


def render_tuning(st, root):
    """Show baseline-vs-tuned tables, best parameters, search space and top CV rows."""
    # Tuning tab intro explains where each displayed value comes from.
    st.markdown(
        "Each model's saved baseline-vs-tuned table, best parameters, search space, "
        "optimisation metric and top 10 CV candidates are read from its own files."
    )
    # One section per saved tuning model.
    for model in TUNING_MODELS:
        label = MODEL_LABELS[model]
        # Model label as subheading.
        st.subheader(label)
        comparison = tuning_comparison(root, model)
        # Baseline-vs-tuned comparison table.
        _table(st, comparison, root / f"{model}_baseline_vs_tuned.csv",
               "Baseline vs tuned")
        # Auto-generated improvement sentence when comparison rows exist.
        sentence = tuning_improvement(comparison)
        if sentence:
            st.info(sentence)
        # Tuning summary JSON carries best params and search metadata.
        best = tuning_best(root, model)
        # Missing summary shows the tune command to create it.
        if best is None:
            st.info(f"not generated yet, run `python main.py tune --task regression --model {model}`")
        else:
            # Caption summarises metric, folds and search method.
            st.caption(
                f"Optimisation metric: {best.get('optimisation_metric', '')}; "
                f"CV folds: {best.get('cv_folds', '')}; "
                f"method: {tuning_method(best)}."
            )
            # Best parameter table from tuning JSON.
            st.markdown("**Best parameters**")
            st.dataframe(best_params_table(best), width="stretch", hide_index=True)
            # Source caption for tuning JSON.
            _source(st, root / f"{model}_tuning_best.json")
            # Search space table from tuning JSON.
            st.markdown("**Search space**")
            st.dataframe(search_space_table(best), width="stretch", hide_index=True)
        # Top 10 CV candidate rows table.
        _table(st, top_cv_results(tuning_cv_results(root, model)),
               root / f"{model}_tuning_cv_results.csv", "Top 10 CV candidates")


def _booking_form(st, options):
    """The booking form; the four arrival-date fields come from one constrained date input."""
    with st.form("booking_form"):
        # Constrained date picker for all four arrival-date fields.
        arrival = st.date_input(
            "Arrival date",
            # Default arrival date equals the sample booking's date.
            value=sample_arrival_date(),
            min_value=ARRIVAL_MIN_DATE,
            max_value=ARRIVAL_MAX_DATE,
        )
        # Explain that week number follows dataset convention.
        st.caption("Week number follows the dataset's convention")
        # Build defaults from the shared SAMPLE_BOOKING.
        defaults = default_booking(arrival)
        record = {}
        # Arrange form inputs in three columns.
        columns = st.columns(3)
        # Add a selectbox or number input for each form field.
        for index, field in enumerate(FORM_FIELDS):
            # Cycle through the three columns for layout.
            box = columns[index % 3]
            default = defaults[field]
            # Selectbox for fields with encoder category options.
            if field in options:
                # Use encoder categories as options in stored order.
                values = list(options[field])
                # Pre-select the default value when it is among the options.
                position = values.index(str(default)) if str(default) in values else 0
                # Store the selected category value.
                record[field] = box.selectbox(field, values, index=position)
            else:
                # Numeric inputs use training-derived bounds.
                low, high = NUMERIC_BOUNDS.get(field, (0, 1_000_000))
                # Number input restricts values and stores the integer in the record.
                record[field] = box.number_input(
                    field,
                    min_value=low,
                    max_value=high,
                    value=int(default),
                    step=1,
                )
        # Checkboxes represent Agent/Company presence flags.
        # Form uses only presence; inference drops the raw IDs after deriving flags.
        # Has agent checkbox defaults to sample booking's presence.
        has_agent = columns[0].checkbox(
            "Has agent", value=_presence(defaults["Agent"]), help=AGENT_COMPANY_HELP
        )
        # Has company checkbox defaults to sample booking's presence.
        has_company = columns[1].checkbox(
            "Has company", value=_presence(defaults["Company"]), help=AGENT_COMPANY_HELP
        )
        # Helper caption explains why raw IDs are not requested.
        st.caption(AGENT_COMPANY_HELP)
        # Submit button inside the form.
        submitted = st.form_submit_button("Predict ADR")
    # While not submitted, keep the page in input state.
    if not submitted:
        return None
    # Add the date fields derived from the date picker.
    record.update({field: defaults[field] for field in DATE_FIELDS})
    # Agent is encoded as 9 when present, NULL otherwise.
    record["Agent"] = "9" if has_agent else "NULL"
    # Company is encoded as 5 when present, NULL otherwise.
    record["Company"] = "5" if has_company else "NULL"
    # Validate total nights and total guests across fields.
    error = form_validation_error(record)
    # Show a form error and stop when totals are invalid.
    if error:
        st.error(error)
        return None
    # Return the validated booking record for prediction.
    return record


def _predict_error(st, error, model_path):
    """Show a friendly stale-artifact message for feature-name errors, else the raw error."""
    # Detect sklearn feature-name mismatch errors.
    if "feature names" in str(error).lower():
        # Compare the model's feature names with the saved preprocessor columns.
        status, message = artifact_compatibility(
            model_path, expected_feature_columns(PREPROCESSOR_ARTIFACT)
        )
        # If status is not stale, still show a generic stale message.
        if status != "stale":
            message = (
                "Stale artifact: the saved model's feature names do not match the "
                "saved preprocessor."
            )
        # Warn with artifact-specific stale message.
        st.warning(message)
        # Show regeneration command for the selected model.
        st.code(command_for_path(model_path))
        return
    # Show raw error for other prediction failures.
    st.error(f"Prediction failed: {error}")
    # Still show the model's regeneration command.
    st.code(command_for_path(model_path))


def _first_failing_row(frame, model_path, limit=200):
    """Find the first uploaded row that predict_adr rejects, if possible."""
    # Try each row until prediction fails to identify a bad uploaded row.
    for index, row in frame.head(limit).iterrows():
        # Only inspect the first limit rows to keep feedback fast.
        try:
            # Call predict_adr with the same model path used for batch prediction.
            predict_adr(row.to_dict(), model_path=model_path)
        # Catch exceptions to locate the first failing row.
        except Exception:
            # Convert zero-based index to a 1-based file row including header.
            return index + 2
    # Return None when all inspected rows succeed.
    return None


SELECTED_MODEL_MISSING_MESSAGE = (
    "The selected-model file has not been created on this machine yet. "
    "Run this once in a terminal (it reads the test split once to report final "
    "metrics), then reload the page:"
)
SELECTED_MODEL_FALLBACK_NOTE = (
    "Until then you can predict with the tuned models listed below."
)


def _show_selected_model_missing(st):
    """Explain the missing selected-model bundle and the one-time command."""
    # Explain missing selected model and show the one-time command.
    st.info(SELECTED_MODEL_MISSING_MESSAGE)
    # Show compare command that creates the selected bundle.
    st.code("python main.py compare --task regression")
    # Mention tuned models available as fallback.
    st.info(SELECTED_MODEL_FALLBACK_NOTE)


def render_predict(st):
    """Predict ADR from a chosen saved artifact using the booking form or a CSV upload."""
    # Use the shared preprocessor artifact path.
    preprocessor_path = PREPROCESSOR_ARTIFACT
    # Without a preprocessor artifact prediction cannot run.
    if not preprocessor_path.exists():
        # Show preprocessor regeneration command.
        st.info(f"not generated yet, run `{command_for_path(preprocessor_path)}`")
        return
    # Check whether the selected-model bundle exists.
    selected_path = ARTIFACT_DIR / "regression_selected_model.joblib"
    # Build the list of models available in the selector.
    models = prediction_models(ARTIFACT_DIR)
    # If selected bundle is missing, explain and try selection fallback.
    if not selected_path.exists():
        _show_selected_model_missing(st)
        # Look for selection.json's chosen tuned model as fallback.
        fallback = selected_fallback_model(
            ARTIFACT_DIR, OUTPUT_DIR / "comparison" / "selection.json"
        )
        # Prepend fallback entry so it appears first in the selector.
        if fallback is not None:
            models = [fallback] + models
    # If no model artifacts are usable, show guidance.
    if not models:
        # Message explains how to create or train models.
        st.info(
            "No prediction model artifacts are present. Run "
            "`python main.py compare --task regression` or train the owner's models first."
        )
        return
    # Model selector drives which artifact predict_adr loads.
    choice = st.selectbox("Model", models, format_func=lambda item: item["label"])
    # Stale choices are disabled and show regeneration guidance.
    if choice.get("stale"):
        # Warn with stale status and compatibility details.
        st.warning(
            f"{choice['base_label']} is stale and cannot be used for prediction. "
            f"{choice['compatibility_message']} "
            f"Regenerate it with the command below; the page shows it as text only and does not run it."
        )
        # The command is shown as text only and never executed by the page.
        st.code(command_for_path(choice["path"]))
        return
    # Input can be the interactive form or an uploaded CSV.
    mode = st.radio("Input mode", ["Enter booking", "Upload CSV"], horizontal=True)
    # Load encoder category options for form inputs.
    try:
        options = preprocessor_options(preprocessor_path)
    # Handle malformed/unreadable preprocessor gracefully.
    except Exception as error:
        # Show the error and preprocessor regeneration command.
        st.error(f"Could not load the saved preprocessor artifact: {error}")
        st.code(command_for_path(preprocessor_path))
        return
    # No encoder categories means the form cannot be rendered.
    if options is None:
        # Explain missing category options.
        st.info("The saved preprocessor artifact has no encoder categories.")
        return

    # Enter booking mode uses the Streamlit form.
    if mode == "Enter booking":
        # _booking_form returns None until valid form submission.
        record = _booking_form(st, options)
        # Only predict when the form returned a validated record.
        if record is not None:
            try:
                # Predict and replace generic labels for bare tuned artifacts.
                result = apply_artifact_labels(
                    predict_adr(record, model_path=choice["path"]), choice["path"]
                )
            # Catch prediction errors and render friendly guidance.
            except Exception as error:
                _predict_error(st, error, choice["path"])
            # On success read the first result row.
            else:
                # Show three headline result metrics.
                row = result.iloc[0]
                columns = st.columns(3)
                # Format predicted ADR as currency.
                columns[0].metric("Predicted ADR", f"${row['PredictedADR']:,.2f}")
                # Show model name returned by predict_adr/labels.
                columns[1].metric("Model", str(row["Model"]))
                # Show config label returned by predict_adr/labels.
                columns[2].metric("Config", str(row["Config"]))
        # Form mode ends here.
        return

    # CSV mode offers a downloadable template first.
    st.download_button(
        # Template is generated from SAMPLE_BOOKING.
        "Download template CSV",
        booking_template().to_csv(index=False),
        # Template filename for download.
        file_name="booking_template.csv",
        # CSV MIME type.
        mime="text/csv",
    )
    # Explain accepted ID/flag schemas for uploads.
    st.caption(
        "CSV uploads may provide Agent/Company IDs or HasAgent/HasCompany flags "
        "(0/1); the two forms are accepted interchangeably."
    )
    # File uploader accepts CSV files.
    upload = st.file_uploader("Bookings CSV", type=["csv"])
    # Wait for an upload before reading.
    if upload is None:
        return
    # Read at most 20001 rows to detect oversized files.
    try:
        # Read uploaded stream directly with literal NULL support.
        frame = read_booking_csv(upload, max_rows=20001)
    # Catch CSV parsing failures for a clear error.
    except ValueError as error:
        st.error(f"Could not read the uploaded CSV: {error}")
        # Advice for fixing malformed CSV input.
        st.code("Check that the file is a valid CSV with a header row and consistent columns.")
        return
    # If more than 20k rows, truncate to a bounded prediction set.
    if len(frame) > 20000:
        # Keep prediction bounded for very large uploads.
        # Keep only the first 20,000 rows and copy before adding columns.
        frame = frame.head(20000).copy()
        # Tell user about the truncation.
        st.info("Only the first 20,000 rows are predicted.")
    # Check required columns accepting either schema.
    missing = missing_required_columns(frame)
    # Stop with a clear list when required columns are missing.
    if missing:
        st.error("Missing required columns: " + ", ".join(missing))
        return
    # Compute range warnings without blocking prediction.
    range_issues = booking_range_issues(frame)
    # Show range warning only when at least one issue exists.
    if range_issues:
        # Join range issue labels and row counts into one message.
        details = "; ".join(
            f"{label}: {count:,} row(s)" for label, count in range_issues.items()
        )
        # Warn that prediction proceeds despite out-of-range rows.
        st.warning(
            "Some uploaded rows fall outside the training ranges; predictions still run "
            "but may extrapolate. " + details
        )
    # Run batch prediction and label bare artifacts.
    try:
        result = apply_artifact_labels(
            predict_adr(frame, model_path=choice["path"]), choice["path"]
        )
    # Catch prediction errors, including feature-name mismatches.
    except Exception as error:
        # For non-feature-name errors, locate the first failing row.
        if "feature names" not in str(error).lower():
            # Report which uploaded row failed when known.
            bad_row = _first_failing_row(frame, choice["path"])
            if bad_row is not None:
                # 1-based row including header row.
                st.error(f"Prediction failed at uploaded row {bad_row} (including the header row).")
        # Show friendly error/regeneration guidance.
        _predict_error(st, error, choice["path"])
        # Stop after failed prediction.
        return

    # Success message reports number of predicted rows.
    st.success(f"Predicted {len(result):,} bookings.")
    # Preview first 200 uploaded rows with predictions.
    preview = frame.head(200).copy()
    # Attach predicted ADR values to preview copy.
    preview["PredictedADR"] = result["PredictedADR"].to_numpy()
    # Show preview table without index.
    st.dataframe(preview, width="stretch", hide_index=True)
    # Offer full predictions CSV for download.
    st.download_button(
        # Build download content from all results.
        "Download predictions CSV",
        # Predictions download filename.
        result.to_csv(index=False),
        # CSV MIME type.
        file_name="predictions.csv",
        mime="text/csv",
    )
    # If uploaded file has ADR, compute metrics on valid actual values.
    if "ADR" in frame.columns:
        # Coerce ADR values numerically; non-numeric become NaN.
        actual = pd.to_numeric(frame["ADR"], errors="coerce")
        # Mask identifies rows with usable actual ADR.
        valid = actual.notna()
        # Only compute metrics when at least one actual ADR exists.
        if valid.any():
            # Compare valid actual ADR rows with matching predictions.
            metrics = regression_metrics(actual[valid], result["PredictedADR"].to_numpy()[valid.to_numpy()])
            # Show three metric columns.
            columns = st.columns(3)
            # Show MAE formatted as currency.
            columns[0].metric("MAE", f"${metrics['MAE']:,.2f}")
            # Show RMSE formatted as currency.
            columns[1].metric("RMSE", f"${metrics['RMSE']:,.2f}")
            # Show R2 with four decimals.
            columns[2].metric("R2", f"{metrics['R2']:.4f}")
            # Clarify metrics are computed only for display.
            st.caption("Metrics computed on the uploaded file; the ADR column is ignored for prediction.")


def is_selected_value(value):
    """True when a comparison table's selected flag marks the chosen model."""
    # Accept common truthy flag encodings from CSVs.
    return str(value).strip().lower() in {"true", "1", "yes"}


def comparison_display(table):
    """Add a visible Selected marker column when the comparison CSV has a selected column."""
    # Copy so cached comparison DataFrame is not modified.
    out = table.copy()
    # Only add marker when the comparison table has a selected column.
    if "selected" in out.columns:
        # Build boolean mask of selected rows.
        mask = out["selected"].map(is_selected_value)
        # Insert marker as first column with checkmark for selected row.
        out.insert(0, "Selected", np.where(mask, "✓", ""))
    # Return display copy for rendering.
    return out


def highlight_selected_row(row):
    """Style only the selected row with a translucent green background, keeping text readable."""
    # Apply highlight only to the row whose selected flag is truthy.
    if "selected" in row.index and is_selected_value(row.get("selected")):
        # Return one style string per column for Styler.apply.
        return [SELECTED_ROW_STYLE] * len(row)
    # Unselected rows receive no inline background style.
    return [""] * len(row)


def render_selected(st, root):
    """Show selection.json's chosen model, final test outputs and full comparison table."""
    root = Path(root)
    # Read selection.json for chosen model metadata and metrics.
    chosen = selection(root)
    # Show missing-selection guidance if file is absent.
    if chosen is None:
        st.info(
            "comparison/selection.json is missing: not generated yet, run "
            "`python main.py compare --task regression`"
        )
    else:
        # Show chosen model, family and config as three metrics.
        columns = st.columns(3)
        # Selected model identifier from selection JSON.
        columns[0].metric("Selected model", str(chosen.get("selected_model", "")))
        # Model family from selection JSON.
        columns[1].metric("Family", str(chosen.get("family", "")))
        # Configuration label from selection JSON.
        columns[2].metric("Config", str(chosen.get("config", "")))
        # Selection criterion heading.
        st.markdown("**Selection criterion**")
        # Write human-readable criterion text.
        st.write(chosen.get("criterion", ""))
        # Flatten CV, validation and final-test metrics into rows.
        metrics = []
        # Iterate split/key pairs in display order.
        for split, key in (("CV", "cv_metrics"), ("Validation", "validation_metrics"),
                           ("Final test", "final_test_metrics")):
            # One row per metric in that split's dictionary.
            for metric, value in chosen.get(key, {}).items():
                # Collect split, metric name and value.
                metrics.append({"Split": split, "Metric": metric, "Value": value})
        # Show flattened selection metrics table.
        st.markdown("**Metrics from selection.json**")
        # Display metrics table.
        st.dataframe(pd.DataFrame(metrics), width="stretch", hide_index=True)
        # Caption points to selection.json source.
        _source(st, root / "comparison" / "selection.json")

    # Final test metrics table and source caption.
    _table(st, read_csv(root / "comparison" / "final_test_metrics.csv"),
           root / "comparison" / "final_test_metrics.csv", "Final test metrics")
    # Final test diagnostics figure.
    _image(st, root / "comparison" / "final_test_diagnostics.png",
           "Final test diagnostics")

    # Load full comparison table for styled display.
    comparison = read_csv(root / "comparison" / "model_comparison.csv")
    # Heading for full comparison section.
    st.markdown("**Full model comparison**")
    # Show guidance if comparison CSV is missing.
    if comparison is None:
        st.info(
            "comparison/model_comparison.csv is missing: not generated yet, run "
            "`python main.py compare --task regression`"
        )
    else:
        # Add Selected marker column to the comparison display.
        display = comparison_display(comparison)
        # Apply per-row highlight style with Styler when rendering dataframe.
        st.dataframe(
            display.style.apply(highlight_selected_row, axis=1),
            width="stretch",
            hide_index=True,
        )
        # Source caption for comparison CSV.
        _source(st, root / "comparison" / "model_comparison.csv")
    # Comparison diagnostic figure.
    _image(st, root / "comparison" / "model_comparison.png",
           "Model comparison")


def render():
    """Build the six-tab ADR regression dashboard."""
    # Use a wide layout for multi-column tables and metrics.
    set_page_config_once(page_title="ADR regression", layout="wide")
    # Page title identifies regression task and subteam.
    st.title("ADR regression - Task A / Subteam 1")
    # Short dataset context caption.
    st.caption("City Hotel (H2): predict ADR at booking creation time.")
    # Six main tabs mirror the required page sections.
    tabs = st.tabs(["Dataset", "Analysis results", "Train / artifacts",
                    "Tuning results", "Predict", "Selected model"])
    # Dataset tab shows data overview and cleaning stats.
    with tabs[0]:
        render_dataset(st)
    # Analysis results tab shows model outputs.
    with tabs[1]:
        render_analysis(st, OUTPUT_DIR, PCA_OUTPUT_DIR)
    # Train/artifacts tab shows status and confirmed commands.
    with tabs[2]:
        render_artifacts(st)
    # Tuning results tab shows saved tuning outputs.
    with tabs[3]:
        render_tuning(st, OUTPUT_DIR)
    # Predict tab shows form/upload inference.
    with tabs[4]:
        render_predict(st)
    # Selected model tab shows final comparison outputs.
    with tabs[5]:
        render_selected(st, OUTPUT_DIR)
