"""Streamlit page for Task A / Subteam 1: ADR regression.

The page reads saved outputs and artifacts only. It never trains on the page,
except through the explicit owner-only buttons in the Train / artifacts tab.
Hamzah's Random Forest files are displayed read-only and are never written.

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

MODEL_LABELS = {
    "linear_regression": "Linear Regression",
    "ridge": "Ridge",
    "lasso": "Lasso",
    "elasticnet": "ElasticNet",
    "xgboost": "XGBoost",
    "random_forest": "Random Forest (Hamzah)",
}
TUNING_MODELS = ("ridge", "lasso", "elasticnet", "xgboost", "random_forest")
OWNER_TUNING_MODELS = ("ridge", "lasso", "elasticnet", "xgboost")
EXPECTED_ARTIFACTS = (
    ("Preprocessor", "regression_preprocessor.joblib"),
    ("Selected model", "regression_selected_model.joblib"),
    ("Tuned XGBoost", "regression_xgboost_tuned.joblib"),
    ("Tuned Ridge", "regression_ridge_tuned.joblib"),
    ("Tuned Lasso", "regression_lasso_tuned.joblib"),
    ("Tuned ElasticNet", "regression_elasticnet_tuned.joblib"),
    ("Tuned Random Forest (Hamzah)", "regression_random_forest_tuned.joblib"),
    ("Linear Regression baseline", "regression_linear_regression.pkl"),
)
PREDICTION_ARTIFACTS = (
    ("Selected model", "regression_selected_model.joblib"),
    ("Linear Regression baseline", "regression_linear_regression.pkl"),
    ("Tuned Ridge", "regression_ridge_tuned.joblib"),
    ("Tuned XGBoost", "regression_xgboost_tuned.joblib"),
    ("Tuned Random Forest (Hamzah)", "regression_random_forest_tuned.joblib"),
)
ARTIFACT_MODEL_LABELS = {
    "regression_xgboost_tuned.joblib": ("xgboost", "tuned"),
    "regression_ridge_tuned.joblib": ("ridge", "tuned"),
    "regression_lasso_tuned.joblib": ("lasso", "tuned"),
    "regression_elasticnet_tuned.joblib": ("elasticnet", "tuned"),
    "regression_random_forest_tuned.joblib": ("random_forest", "tuned"),
}
MISSING_TEXT_VALUES = {"NULL", "NA", "NAN", ""}
AGENT_COMPANY_HELP = (
    "Agent/Company ID, or NULL when there is none. "
    "An agent ID vs NULL changes the prediction."
)
POST_CLEANING_FILES = (
    ("Regression cleaned", "regression_cleaned.csv"),
    ("Train", "train_regression.csv"),
    ("Validation", "val_regression.csv"),
)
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
DATE_FIELDS = ("ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth")
FORM_FIELDS = [name for name in SAMPLE_BOOKING if name not in DATE_FIELDS]


# ----------------------------------------------------------------------------- data access
def read_csv(path):
    """A saved CSV table, or None when the step that writes it has not been run."""
    path = Path(path)
    return pd.read_csv(path) if path.exists() else None


def read_json(path):
    """A saved JSON file as a dict, or None when it does not exist."""
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def selection(root):
    """The saved comparison selection, or None."""
    return read_json(Path(root) / "comparison" / "selection.json")


def gap_table(root):
    """Train/CV/validation RMSE and R2 gaps from model_comparison.csv."""
    table = read_csv(Path(root) / "comparison" / "model_comparison.csv")
    if table is None:
        return None
    needed = ["model", "config", "train_RMSE", "cv_RMSE_mean", "val_RMSE",
              "train_R2", "cv_R2_mean", "val_R2"]
    if not all(column in table.columns for column in needed):
        return None
    out = table[needed].copy()
    out["CV RMSE - Train RMSE"] = out["cv_RMSE_mean"] - out["train_RMSE"]
    out["Val RMSE - Train RMSE"] = out["val_RMSE"] - out["train_RMSE"]
    return out


def top_coefficients(root, n=15):
    """The largest absolute OLS coefficients, or None."""
    table = read_csv(Path(root) / "linear_regression_coefficients.csv")
    if table is None or "coefficient" not in table.columns:
        return None
    out = table.copy()
    out["abs_coefficient"] = out["coefficient"].abs()
    return out.sort_values("abs_coefficient", ascending=False).head(n).drop(columns="abs_coefficient")


def xgb_importance(root, kind="gain", n=15):
    """Top XGBoost gain or permutation importances, or None."""
    name = "xgboost_baseline_gain_importance.csv" if kind == "gain" else "xgboost_baseline_permutation_importance.csv"
    table = read_csv(Path(root) / name)
    return None if table is None else table.head(n)


def rf_importance(root, n=15):
    """Top Random Forest baseline importances, or None."""
    table = read_csv(Path(root) / "random_forest_baseline_feature_importances.csv")
    return None if table is None else table.head(n)


def tuning_best(root, model):
    """The saved tuning summary JSON for one model, or None."""
    return read_json(Path(root) / f"{model}_tuning_best.json")


def tuning_comparison(root, model):
    """The saved baseline-vs-tuned table for one model, or None."""
    return read_csv(Path(root) / f"{model}_baseline_vs_tuned.csv")


def tuning_cv_results(root, model):
    """The saved CV search results for one model, or None."""
    return read_csv(Path(root) / f"{model}_tuning_cv_results.csv")


def top_cv_results(table, n=10):
    """The first n CV candidates, best RMSE first when a rank column exists."""
    if table is None:
        return None
    out = table.copy()
    if "rank_test_RMSE" in out.columns:
        out = out.sort_values("rank_test_RMSE")
    elif "mean_test_RMSE" in out.columns:
        out = out.sort_values("mean_test_RMSE")
    return out.head(n)


def tuning_improvement(table):
    """A sentence comparing tuned and baseline rows in a baseline-vs-tuned table."""
    if table is None or "config" not in table.columns:
        return ""
    configs = table["config"].astype(str).str.lower()
    baseline = table[configs.str.startswith("baseline")]
    tuned = table[configs.str.startswith("tuned")]
    if baseline.empty or tuned.empty:
        return ""
    base, best = baseline.iloc[0], tuned.iloc[0]
    parts = []
    for label, column in (("CV RMSE", "cv_RMSE_mean"), ("validation RMSE", "val_RMSE")):
        if column in table.columns:
            delta = float(best[column]) - float(base[column])
            parts.append(f"{label} {delta:+.4f}")
    if not parts:
        return ""
    improved = all(float(best[column]) < float(base[column])
                   for column in ("cv_RMSE_mean", "val_RMSE") if column in table.columns)
    verdict = "improved on both CV and validation" if improved else "did not improve on both CV and validation"
    return f"Tuned {verdict}; " + ", ".join(parts) + "."


def search_space_table(best):
    """Search space as a table with setting, type, range and best value."""
    if not best or "search_space" not in best:
        return None
    rows = []
    for key, spec in best["search_space"].items():
        if "values" in spec:
            value_range = ", ".join(str(value) for value in spec["values"])
        elif "low" in spec and "high" in spec:
            value_range = f"{spec['low']} to {spec['high']}"
        else:
            value_range = ""
        rows.append({
            "Setting": key.removeprefix("model__"),
            "Type": spec.get("type", ""),
            "Range": value_range,
            "Log scale": bool(spec.get("log", False)),
            "Best": best.get("best_params", {}).get(key),
        })
    return pd.DataFrame(rows)


def best_params_table(best):
    """Best parameters as a two-column table."""
    if not best or "best_params" not in best:
        return None
    return pd.DataFrame(
        [{"Setting": key.removeprefix("model__"), "Value": value}
         for key, value in best["best_params"].items()]
    )


def artifact_model_labels(model_path):
    """(model_name, config) for a tuned bare-estimator artifact, or None for bundles."""
    return ARTIFACT_MODEL_LABELS.get(Path(model_path).name)


def apply_artifact_labels(result, model_path):
    """Replace predict_adr's generic labels for bare artifacts with page labels."""
    labels = artifact_model_labels(model_path)
    if labels is None or "Model" not in result.columns or "Config" not in result.columns:
        return result
    out = result.copy()
    generic = out["Model"].astype(str) == "loaded_regressor"
    if generic.any():
        out.loc[generic, "Model"] = labels[0]
        out.loc[generic, "Config"] = labels[1]
    return out


def expected_feature_columns(preprocessor_path):
    """Feature columns recorded in the saved preprocessor artifact, or None."""
    path = Path(preprocessor_path)
    if not path.exists():
        return None
    try:
        payload = joblib.load(path)
    except Exception:
        return None
    columns = payload.get("feature_columns") if isinstance(payload, dict) else None
    return list(columns) if columns is not None else None


def artifact_compatibility(path, expected_columns):
    """Compare a model's feature_names_in_ with expected preprocessor columns.

    Returns (status, message) with status "ok", "stale" or "unknown".
    "unknown" means the estimator stores no feature_names_in_ and is treated as ok.
    """
    path = Path(path)
    try:
        payload = joblib.load(path)
    except Exception as error:
        return "unknown", f"Could not inspect the artifact ({error}); treating it as ok."
    estimator = (
        payload["estimator"]
        if isinstance(payload, dict) and "estimator" in payload
        else payload
    )
    try:
        feature_names = getattr(estimator, "feature_names_in_", None)
    except Exception:
        feature_names = None
    if feature_names is None:
        return (
            "unknown",
            "The artifact stores no feature_names_in_; compatibility is unknown (treated as ok).",
        )
    model_features = {str(name) for name in feature_names}
    expected_features = {str(name) for name in (expected_columns or [])}
    missing = sorted(expected_features - model_features)
    extra = sorted(model_features - expected_features)
    if not missing and not extra:
        return "ok", f"Feature names match the preprocessor ({len(expected_features)} features)."
    missing_preview = ", ".join(missing[:3]) if missing else "none"
    extra_preview = ", ".join(extra[:3]) if extra else "none"
    message = (
        f"Stale artifact: trained on a different feature set. "
        f"{len(missing)} expected feature(s) missing from the model "
        f"(first 3: {missing_preview}); "
        f"{len(extra)} extra model feature(s) not in the preprocessor "
        f"(first 3: {extra_preview})."
    )
    return "stale", message


def selected_model_label(path):
    """Display label for the selected-model bundle."""
    try:
        payload = joblib.load(path)
    except Exception:
        return "Selected model"
    if isinstance(payload, dict) and payload.get("model_name") and payload.get("config"):
        return f"Selected model ({payload['model_name']}, {payload['config']})"
    return "Selected model"


def artifact_status(artifact_dir):
    """Present/missing status and compatibility for every expected regression artifact."""
    artifact_dir = Path(artifact_dir)
    expected = expected_feature_columns(artifact_dir / "regression_preprocessor.joblib")
    rows = []
    for label, name in EXPECTED_ARTIFACTS:
        path = artifact_dir / name
        present = path.exists()
        stat = path.stat() if present else None
        if not present:
            compatible = "missing"
        elif name == "regression_preprocessor.joblib":
            compatible = "ok"
        elif expected is None:
            compatible = "unknown"
        else:
            compatible, _ = artifact_compatibility(path, expected)
        rows.append({
            "Artifact": label,
            "File": name,
            "Status": "present" if present else "missing",
            "Compatible": compatible,
            "Size (KB)": round(stat.st_size / 1024, 1) if stat else None,
            "Modified": pd.to_datetime(stat.st_mtime, unit="s") if stat else None,
        })
    return pd.DataFrame(rows)


def selected_fallback_model(artifact_dir, selection_path):
    """Predict selector entry for selection.json's model when the bundle is absent."""
    artifact_dir = Path(artifact_dir)
    if (artifact_dir / "regression_selected_model.joblib").exists():
        return None
    chosen = read_json(selection_path)
    if not isinstance(chosen, dict):
        return None
    model = str(chosen.get("selected_model", "")).strip()
    config = str(chosen.get("config", "")).strip()
    if not model or not config:
        return None
    name = f"regression_{model}_{config}.joblib"
    path = artifact_dir / name
    if not path.exists():
        return None
    expected = expected_feature_columns(artifact_dir / "regression_preprocessor.joblib")
    if expected is None:
        return None
    compatibility, message = artifact_compatibility(path, expected)
    if compatibility == "stale":
        return None
    label = f"Selected per selection.json ({model}, {config}) - from {name}"
    return {
        "label": label,
        "base_label": label,
        "path": path,
        "name": name,
        "compatibility": compatibility,
        "compatibility_message": message,
        "stale": False,
        "fallback": True,
    }


def prediction_models(artifact_dir):
    """Saved models listed on the Predict tab; stale ones are marked "(stale)"."""
    artifact_dir = Path(artifact_dir)
    expected = expected_feature_columns(artifact_dir / "regression_preprocessor.joblib")
    models = []
    for label, name in PREDICTION_ARTIFACTS:
        path = artifact_dir / name
        if not path.exists():
            continue
        if name == "regression_selected_model.joblib":
            label = selected_model_label(path)
        if expected is None:
            compatibility, message = "unknown", "Preprocessor feature columns unavailable."
        else:
            compatibility, message = artifact_compatibility(path, expected)
        stale = compatibility == "stale"
        models.append({
            "label": f"{label} (stale)" if stale else label,
            "base_label": label,
            "path": path,
            "name": name,
            "compatibility": compatibility,
            "compatibility_message": message,
            "stale": stale,
        })
    return models


def missing_value_counts(frame):
    """Per-column missing counts, including NaN and NULL/NA/NAN/blank text."""
    rows = []
    for column in frame.columns:
        series = frame[column]
        text = series.astype(str).str.strip().str.upper()
        mask = series.isna() | text.isin(MISSING_TEXT_VALUES)
        rows.append({"column": column, "missing": int(mask.sum())})
    return pd.DataFrame(rows, columns=["column", "missing"])


def raw_overview(root):
    """Rows, columns, dtypes, missing values, duplicates and describe for All_models_data.csv."""
    path = Path(root) / "src" / "data" / "All_models_data.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    dtypes = frame.dtypes.astype(str).rename("dtype").rename_axis("column").reset_index()
    missing = missing_value_counts(frame)
    describe = frame.describe(include="all").transpose().rename_axis("column").reset_index()
    return {
        "rows": len(frame),
        "columns": frame.shape[1],
        "duplicates": int(frame.duplicated().sum()),
        "dtypes": dtypes,
        "missing": missing,
        "describe": describe,
    }


def raw_h2_shape(root):
    """Shape of the full raw H2 file, or None."""
    path = Path(root) / "data" / "H2.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    return {"rows": len(frame), "columns": frame.shape[1]}


def cleaning_summary(root):
    """Raw, cleaned and split row counts. The test split is read only for its row count."""
    root = Path(root)
    paths = {
        "Raw H2 (data/H2.csv)": root / "data" / "H2.csv",
        "Shared upstream-cleaned table (All_models_data.csv)": root / "src" / "data" / "All_models_data.csv",
        "Cleaned (regression_cleaned.csv)": root / "src" / "data" / "regression_data" / "Milestone 2" / "regression_cleaned.csv",
        "Train (train_regression.csv)": root / "src" / "data" / "regression_data" / "Milestone 2" / "train_regression.csv",
        "Validation (val_regression.csv)": root / "src" / "data" / "regression_data" / "Milestone 2" / "val_regression.csv",
        "Test (test_regression.csv, row count only)": root / "src" / "data" / "regression_data" / "Milestone 2" / "test_regression.csv",
    }
    if any(not path.exists() for path in paths.values()):
        return None
    rows = []
    for label, path in paths.items():
        # usecols=[0] reads only the first column; the test ADR column is never loaded.
        rows.append({"Dataset": label, "Rows": len(pd.read_csv(path, usecols=[0]))})
    return pd.DataFrame(rows)


def row_count_chain(root):
    """One-line row-count chain from raw H2 to the regression splits."""
    root = Path(root)
    data_dir = root / "src" / "data" / "regression_data" / "Milestone 2"
    paths = {
        "h2": root / "data" / "H2.csv",
        "shared": root / "src" / "data" / "All_models_data.csv",
        "cleaned": data_dir / "regression_cleaned.csv",
        "train": data_dir / "train_regression.csv",
        "val": data_dir / "val_regression.csv",
        "test": data_dir / "test_regression.csv",
    }
    if any(not path.exists() for path in paths.values()):
        return None

    def count(path):
        # Only the first column is read, so no test ADR values are loaded.
        return len(pd.read_csv(path, usecols=[0]))

    return (
        f"Raw H2 {count(paths['h2']):,} -> shared upstream-cleaned table "
        f"(All_models_data.csv) {count(paths['shared']):,} "
        f"(rows with ADR<=0, zero nights or zero guests removed in "
        f"src/Preprocessing/All models.py) -> regression cleaned {count(paths['cleaned']):,} "
        f"-> train {count(paths['train']):,} / validation {count(paths['val']):,} / "
        f"test {count(paths['test']):,} (test row count only; test values are never loaded)"
    )


def post_cleaning_missing(root):
    """Missing-cell counts for post-cleaning splits; the test split is never loaded."""
    data_dir = Path(root) / "src" / "data" / "regression_data" / "Milestone 2"
    if any(not (data_dir / name).exists() for _, name in POST_CLEANING_FILES):
        return None
    rows = []
    for label, name in POST_CLEANING_FILES:
        frame = pd.read_csv(data_dir / name)
        counts = missing_value_counts(frame)
        rows.append({
            "Dataset": label,
            "Rows": len(frame),
            "Columns": frame.shape[1],
            "Missing cells": int(counts["missing"].sum()),
        })
    return pd.DataFrame(rows)


def train_adr(root):
    """ADR summary and histogram from the training split only."""
    path = Path(root) / "src" / "data" / "regression_data" / "Milestone 2" / "train_regression.csv"
    if not path.exists():
        return None
    adr = pd.read_csv(path, usecols=["ADR"])["ADR"]
    summary = adr.describe().rename("value").rename_axis("statistic").reset_index()
    summary.loc[len(summary)] = {"statistic": "skew", "value": float(adr.skew())}
    counts, edges = np.histogram(adr, bins=30)
    histogram = pd.DataFrame({
        "ADR bin": [f"{edges[i]:.1f} to {edges[i + 1]:.1f}" for i in range(len(counts))],
        "Bookings": counts,
    })
    return {"summary": summary, "histogram": histogram}


def preprocessor_options(preprocessor_path):
    """Dropdown options from the saved encoder categories, or None."""
    path = Path(preprocessor_path)
    if not path.exists():
        return None
    payload = joblib.load(path)
    encoder = payload.get("encoder")
    if encoder is None:
        return None
    options = {column: list(values) for column, values in
               zip(encoder.feature_names_in_, encoder.categories_)}
    top_countries = list(payload.get("top_10_countries", []))
    if top_countries and "Country" in options:
        options["Country"] = list(dict.fromkeys(top_countries + options["Country"]))
    return options


def required_columns():
    """The 24 raw input fields required by predict_adr."""
    return list(SAMPLE_BOOKING)


def missing_required_columns(frame, required=None):
    """Required columns absent from an uploaded booking table."""
    required = required_columns() if required is None else list(required)
    return [column for column in required if column not in frame.columns]


def read_booking_csv(source, max_rows=20000):
    """Read a booking CSV without turning the literal text NULL into NaN."""
    return pd.read_csv(source, keep_default_na=False, dtype=str, nrows=max_rows)


def booking_template():
    """One-row CSV template built from SAMPLE_BOOKING."""
    return pd.DataFrame([SAMPLE_BOOKING])


def sample_arrival_date():
    """The sample booking's arrival date."""
    month = list(MONTH_MAP).index(SAMPLE_BOOKING["ArrivalDateMonth"]) + 1
    return date(int(SAMPLE_BOOKING["ArrivalDateYear"]), month,
                int(SAMPLE_BOOKING["ArrivalDateDayOfMonth"]))


def dataset_week_number(day):
    """The dataset's week rule: weeks start Sunday, week 1 contains Jan 1."""
    jan_1 = date(day.year, 1, 1)
    return ((day - jan_1).days + (jan_1.weekday() + 1) % 7) // 7 + 1


def default_booking(arrival=None):
    """The 24-field default booking, equal to SAMPLE_BOOKING for the sample date."""
    arrival = sample_arrival_date() if arrival is None else arrival
    record = dict(SAMPLE_BOOKING)
    record.update({
        "ArrivalDateYear": arrival.year,
        "ArrivalDateMonth": list(MONTH_MAP)[arrival.month - 1],
        "ArrivalDateWeekNumber": dataset_week_number(arrival),
        "ArrivalDateDayOfMonth": arrival.day,
    })
    return record


def source_label(path):
    """A repository-relative source path for captions."""
    path = Path(path)
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def command_for_path(path):
    """The command that creates a missing file."""
    path = Path(path)
    name = path.name
    text = path.as_posix().lower()
    if name == "regression_preprocessor.joblib":
        return "python src/Preprocessing/Regression/Regression_M2.py"
    if name == "regression_selected_model.joblib":
        return "python main.py compare --task regression"
    if name == "regression_linear_regression.pkl":
        return "python src/regression/save_linear_artifact.py"
    if name.startswith("regression_") and name.endswith("_tuned.joblib"):
        model = name.removeprefix("regression_").removesuffix("_tuned.joblib")
        return f"python main.py tune --task regression --model {model}"
    if "xgboost_feature_group_ablation" in name:
        return "python -m src.regression.xgboost_feature_ablation_M2"
    if "feature_set_confirmation" in name:
        return "python -m src.regression.feature_set_confirmation_M2"
    if "xgboost" in name and ("gain_importance" in name or "permutation_importance" in name):
        return "python -m src.regression.xgboost_importance_M2"
    if "random_forest_pca" in text:
        return "python main.py pca --task regression --model random_forest"
    if "linear_regression_pca" in text:
        return "python main.py pca --task regression"
    if name in {"selection.json", "final_test_metrics.csv", "final_test_diagnostics.png",
                "model_comparison.csv", "model_comparison.png"} or "comparison" in text:
        return "python main.py compare --task regression"
    if name in {"All_models_data.csv", "H2.csv"}:
        return "python src/Preprocessing/All models.py"
    if name.endswith("_baseline_vs_tuned.csv") or name.endswith("_tuned_coefficients.csv"):
        model = "random_forest" if name.startswith("random_forest_") else name.split("_", 1)[0]
        return f"python main.py tune --task regression --model {model}"
    if name.endswith("_tuning_best.json") or name.endswith("_tuning_cv_results.csv"):
        model = "random_forest" if name.startswith("random_forest_") else name.split("_", 1)[0]
        return f"python main.py tune --task regression --model {model}"
    if name in {"baseline_cv_metrics.csv"}:
        return "python main.py baseline --task regression --model linear_regression"
    if name in {"baseline_validation_metrics.csv", "linear_regression_coefficients.csv",
                "linear_regression_residuals.png", "linear_regression_predictions_val.csv"}:
        return "python main.py evaluate --task regression --model linear_regression"
    if name.startswith("xgboost_baseline_cv_metrics"):
        return "python main.py baseline --task regression --model xgboost"
    if name.startswith("xgboost_baseline_"):
        return "python main.py evaluate --task regression --model xgboost"
    if name.startswith("random_forest_baseline_cv_metrics"):
        return "python main.py baseline --task regression --model random_forest"
    if name.startswith("random_forest_baseline_"):
        return "python main.py evaluate --task regression --model random_forest"
    return "python main.py compare --task regression"


# ----------------------------------------------------------------------------- page helpers
def _source(st, path):
    st.caption(f"Source: `{source_label(path)}`")


def _table(st, table, path, label=None):
    """Show a table and its source, or a not-generated-yet note."""
    if label:
        st.markdown(f"**{label}**")
    if table is None:
        st.info(f"not generated yet, run `{command_for_path(path)}`")
    else:
        st.dataframe(table, width="stretch", hide_index=True)
        _source(st, path)


def _image(st, path, caption=None):
    """Show a saved figure, or a not-generated-yet note."""
    path = Path(path)
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
        _source(st, path)
    else:
        st.info(f"not generated yet, run `{command_for_path(path)}`")


def _run_command(st, label, command, key, confirm_text, warning=None):
    """A confirmed subprocess button whose output appears in an expander."""
    if warning:
        st.warning(warning)
    confirmed = st.checkbox(confirm_text, key=f"confirm_{key}")
    if st.button(label, key=f"button_{key}", disabled=not confirmed):
        with st.spinner(f"Running {label.lower()}..."):
            result = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True)
        with st.expander(f"{label} output", expanded=True):
            st.code(" ".join(str(part) for part in command))
            if result.stdout:
                st.code(result.stdout)
            if result.stderr:
                st.code(result.stderr)
            if result.returncode:
                st.error(f"{label} failed with exit code {result.returncode}.")
            else:
                st.success(f"{label} finished.")


def _run_preprocessor(st):
    """A confirmed button that rebuilds the saved preprocessor artifact."""
    confirmed = st.checkbox("Confirm rebuilding the preprocessor artifact",
                            key="confirm_preprocessor")
    if st.button("Rebuild preprocessor artifact", key="button_preprocessor",
                 disabled=not confirmed):
        with st.spinner("Rebuilding the preprocessor artifact..."):
            try:
                payload = ensure_preprocessor_artifact()
            except Exception as error:
                st.error(f"Could not rebuild the preprocessor artifact: {error}")
                st.code("python src/Preprocessing/Regression/Regression_M2.py")
            else:
                with st.expander("Preprocessor artifact output", expanded=True):
                    st.success("Preprocessor artifact rebuilt.")
                    st.write("Keys:", ", ".join(sorted(payload)))


# ----------------------------------------------------------------------------- tabs
def render_dataset(st):
    st.subheader("Shared upstream-cleaned table (All_models_data.csv)")
    overview = raw_overview(PROJECT_ROOT)
    h2 = raw_h2_shape(PROJECT_ROOT)
    if h2 is None:
        st.info(f"not generated yet, run `{command_for_path(RAW_H2)}`")
    else:
        st.markdown(
            f"**Raw H2 (`data/H2.csv`)**: {h2['rows']:,} rows x {h2['columns']} columns."
        )
    if overview is None:
        st.info(f"not generated yet, run `{command_for_path(RAW_ALL_MODELS)}`")
    else:
        columns = st.columns(3)
        columns[0].metric("Rows", f"{overview['rows']:,}")
        columns[1].metric("Columns", f"{overview['columns']:,}")
        columns[2].metric("Duplicate rows", f"{overview['duplicates']:,}")
        st.markdown("**Dtypes**")
        st.dataframe(overview["dtypes"], width="stretch", hide_index=True)
        st.markdown("**Missing values per column (including text placeholders)**")
        st.dataframe(overview["missing"], width="stretch", hide_index=True)
        st.caption(
            "Missing values include the text 'NULL' used in H2 for Agent/Company. "
            "Children (4 rows) and Country (24 rows) were already filled in the shared cleaning step."
        )
        st.markdown("**Describe**")
        st.dataframe(overview["describe"], width="stretch", hide_index=True)
        _source(st, RAW_ALL_MODELS)

    st.subheader("Cleaning summary")
    chain = row_count_chain(PROJECT_ROOT)
    if chain is not None:
        st.markdown(f"**Row-count chain:** {chain}")
    counts = cleaning_summary(PROJECT_ROOT)
    if counts is None:
        st.info("not generated yet, run `python src/Preprocessing/Regression/Regression_M2.py`")
    else:
        st.dataframe(counts, width="stretch", hide_index=True)
        st.caption("The test split is read only for its row count; its ADR values are never loaded.")
    post_missing = post_cleaning_missing(PROJECT_ROOT)
    if post_missing is not None:
        st.markdown("**Missing cells in post-cleaning splits**")
        st.dataframe(post_missing, width="stretch", hide_index=True)
        st.caption("Post-cleaning splits have 0 missing cells and the test split is read only for its row count.")

    st.subheader("Dropped leakage and ID columns")
    leakage = pd.DataFrame(
        [{"Column": column, "Reason": LEAKAGE_REASONS.get(column, "Excluded from booking-time inputs.")}
         for column in LEAKAGE_AND_ID_COLS]
    )
    st.dataframe(leakage, width="stretch", hide_index=True)
    st.caption("Source: `src/inference/regression_inference.py` (`LEAKAGE_AND_ID_COLS`).")

    st.subheader("ADR on the training split only")
    adr = train_adr(PROJECT_ROOT)
    if adr is None:
        st.info("not generated yet, run `python src/Preprocessing/Regression/Regression_M2.py`")
    else:
        st.dataframe(adr["summary"], width="stretch", hide_index=True)
        st.markdown("**Histogram**")
        st.bar_chart(adr["histogram"].set_index("ADR bin"))
        st.caption("Source: `src/data/regression_data/Milestone 2/train_regression.csv`.")


def render_lr(st, root):
    _table(st, read_csv(root / "baseline_cv_metrics.csv"),
           root / "baseline_cv_metrics.csv", "5-fold training CV")
    _table(st, read_csv(root / "baseline_validation_metrics.csv"),
           root / "baseline_validation_metrics.csv", "Validation metrics")
    _image(st, root / "linear_regression_residuals.png",
           "Linear Regression validation residuals")
    _table(st, top_coefficients(root), root / "linear_regression_coefficients.csv",
           "Top 15 coefficients by absolute size")
    st.caption(
        "OLS coefficients are unstable because several features are collinear "
        "(e.g. the arrival date features and the two 'Undefined' dummy columns); "
        "predictions are unaffected."
    )


def render_lr_pca(st, root):
    _table(st, read_csv(root / "linear_regression_pca_explained_variance.csv"),
           root / "linear_regression_pca_explained_variance.csv", "Explained variance")
    _image(st, root / "linear_regression_pca_explained_variance.png",
           "Linear Regression PCA explained variance")
    _table(st, read_csv(root / "linear_regression_pca_model_comparison.csv"),
           root / "linear_regression_pca_model_comparison.csv", "With vs without PCA")
    _image(st, root / "linear_regression_pca_2d_adr.png",
           "Validation bookings in PC1-PC2 space")
    _table(st, read_csv(root / "linear_regression_pca_top_loadings.csv"),
           root / "linear_regression_pca_top_loadings.csv", "Top loadings")


def render_xgboost(st, root):
    _table(st, read_csv(root / "xgboost_baseline_cv_metrics.csv"),
           root / "xgboost_baseline_cv_metrics.csv", "5-fold training CV")
    _table(st, read_csv(root / "xgboost_baseline_validation_metrics.csv"),
           root / "xgboost_baseline_validation_metrics.csv", "Validation metrics")
    _image(st, root / "xgboost_baseline_diagnostics.png",
           "Untuned XGBoost diagnostics")
    _table(st, xgb_importance(root, "gain"), root / "xgboost_baseline_gain_importance.csv",
           "Top 15 gain importances")
    _table(st, xgb_importance(root, "permutation"),
           root / "xgboost_baseline_permutation_importance.csv",
           "Top 15 validation permutation importances")


def render_random_forest(st, root):
    st.caption("Random Forest (Hamzah) - read-only. This page never writes these files.")
    _table(st, read_csv(root / "random_forest_baseline_cv_metrics.csv"),
           root / "random_forest_baseline_cv_metrics.csv", "5-fold training CV")
    _table(st, read_csv(root / "random_forest_baseline_validation_metrics.csv"),
           root / "random_forest_baseline_validation_metrics.csv", "Validation metrics")
    _image(st, root / "random_forest_baseline_diagnostics.png",
           "Random Forest baseline diagnostics")
    _table(st, rf_importance(root), root / "random_forest_baseline_feature_importances.csv",
           "Top 15 feature importances")
    _table(st, read_csv(root / "random_forest_baseline_vs_tuned.csv"),
           root / "random_forest_baseline_vs_tuned.csv", "Baseline vs tuned")


def render_rf_pca(st, root):
    st.caption("Random Forest + PCA (Hamzah) - read-only. This page never writes these files.")
    _table(st, read_csv(root / "random_forest_pca_comparison.csv"),
           root / "random_forest_pca_comparison.csv", "Original features vs PCA")
    _image(st, root / "random_forest_pca_comparison.png",
           "Random Forest PCA comparison")


def render_analysis(st, root, pca_root):
    tabs = st.tabs(["Linear Regression", "LR + PCA", "XGBoost",
                    "Random Forest (Hamzah)", "RF + PCA (Hamzah)"])
    with tabs[0]:
        render_lr(st, root)
    with tabs[1]:
        render_lr_pca(st, pca_root)
    with tabs[2]:
        render_xgboost(st, root)
    with tabs[3]:
        render_random_forest(st, root)
    with tabs[4]:
        render_rf_pca(st, root)

    st.subheader("Train vs CV vs validation gap")
    _table(st, gap_table(root), root / "comparison" / "model_comparison.csv",
           "Gap table from model_comparison.csv")
    st.caption("Positive CV/validation gaps mean the model scores worse out of sample than on train.")


def render_artifacts(st):
    st.subheader("Expected artifacts")
    st.dataframe(artifact_status(ARTIFACT_DIR), width="stretch", hide_index=True)
    st.caption(
        "Compatible compares each saved estimator's feature names with the saved "
        "preprocessor's feature_columns. Stale artifacts are marked in Predict and disabled."
    )

    st.subheader("Owner-only actions")
    st.caption("These buttons only touch the owner's models. Random Forest is read-only on this page.")
    st.warning("Hyperparameter tuning can take minutes; it runs on the training split only.")
    _run_preprocessor(st)
    _run_command(
        st,
        "Train Linear Regression baseline and save .pkl",
        [sys.executable, "src/regression/save_linear_artifact.py"],
        "linear_artifact",
        "Confirm training the Linear Regression baseline",
    )
    for model in OWNER_TUNING_MODELS:
        _run_command(
            st,
            f"Run {MODEL_LABELS[model]} tuning",
            [sys.executable, "main.py", "tune", "--task", "regression", "--model", model],
            f"tune_{model}",
            f"Confirm running {MODEL_LABELS[model]} tuning",
            warning=f"{MODEL_LABELS[model]} tuning can take minutes.",
        )

    st.subheader("Terminal commands for read-only / shared steps")
    st.markdown("**Unified comparison and locked test evaluation**")
    st.code("python main.py compare --task regression")
    st.markdown("**Random Forest (Hamzah, read-only)**")
    st.code("python main.py baseline --task regression --model random_forest")
    st.code("python main.py evaluate --task regression --model random_forest")
    st.code("python main.py tune --task regression --model random_forest")
    st.code("python main.py pca --task regression --model random_forest")
    st.caption("The page does not run these commands and never regenerates Random Forest files.")


def render_tuning(st, root):
    st.markdown(
        "Each model's saved baseline-vs-tuned table, best parameters, search space, "
        "optimisation metric and top 10 CV candidates are read from its own files."
    )
    for model in TUNING_MODELS:
        label = MODEL_LABELS[model]
        st.subheader(label)
        if model == "random_forest":
            st.caption("Random Forest (Hamzah) - read-only.")
        comparison = tuning_comparison(root, model)
        _table(st, comparison, root / f"{model}_baseline_vs_tuned.csv",
               "Baseline vs tuned")
        sentence = tuning_improvement(comparison)
        if sentence:
            st.info(sentence)
        best = tuning_best(root, model)
        if best is None:
            st.info(f"not generated yet, run `python main.py tune --task regression --model {model}`")
        else:
            st.caption(
                f"Optimisation metric: {best.get('optimisation_metric', '')}; "
                f"CV folds: {best.get('cv_folds', '')}; "
                f"method: {best.get('search', best.get('optimiser', ''))}."
            )
            st.markdown("**Best parameters**")
            st.dataframe(best_params_table(best), width="stretch", hide_index=True)
            _source(st, root / f"{model}_tuning_best.json")
            st.markdown("**Search space**")
            st.dataframe(search_space_table(best), width="stretch", hide_index=True)
        _table(st, top_cv_results(tuning_cv_results(root, model)),
               root / f"{model}_tuning_cv_results.csv", "Top 10 CV candidates")


def _booking_form(st, options):
    """The 24-field booking form; the four arrival-date fields come from one date input."""
    with st.form("booking_form"):
        arrival = st.date_input("Arrival date", value=sample_arrival_date())
        st.caption("Week number follows the dataset's convention")
        defaults = default_booking(arrival)
        record = {}
        columns = st.columns(3)
        for index, field in enumerate(FORM_FIELDS):
            box = columns[index % 3]
            default = defaults[field]
            if field in options:
                values = list(options[field])
                position = values.index(str(default)) if str(default) in values else 0
                record[field] = box.selectbox(field, values, index=position)
            elif field in {"Agent", "Company"}:
                record[field] = box.text_input(
                    field, value=str(default), help=AGENT_COMPANY_HELP
                )
            else:
                record[field] = box.number_input(
                    field, min_value=0, max_value=1_000_000, value=int(default), step=1
                )
        st.caption(AGENT_COMPANY_HELP)
        submitted = st.form_submit_button("Predict ADR")
    if not submitted:
        return None
    record.update({field: defaults[field] for field in DATE_FIELDS})
    return record


def _predict_error(st, error, model_path):
    if "feature names" in str(error).lower():
        status, message = artifact_compatibility(
            model_path, expected_feature_columns(PREPROCESSOR_ARTIFACT)
        )
        if status != "stale":
            message = (
                "Stale artifact: the saved model's feature names do not match the "
                "saved preprocessor."
            )
        st.warning(message)
        st.code(command_for_path(model_path))
        return
    st.error(f"Prediction failed: {error}")
    st.code(command_for_path(model_path))


def _first_failing_row(frame, model_path, limit=200):
    """Find the first uploaded row that predict_adr rejects, if possible."""
    for index, row in frame.head(limit).iterrows():
        try:
            predict_adr(row.to_dict(), model_path=model_path)
        except Exception:
            return index + 2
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
    st.info(SELECTED_MODEL_MISSING_MESSAGE)
    st.code("python main.py compare --task regression")
    st.info(SELECTED_MODEL_FALLBACK_NOTE)


def render_predict(st):
    preprocessor_path = PREPROCESSOR_ARTIFACT
    if not preprocessor_path.exists():
        st.info(f"not generated yet, run `{command_for_path(preprocessor_path)}`")
        return
    selected_path = ARTIFACT_DIR / "regression_selected_model.joblib"
    models = prediction_models(ARTIFACT_DIR)
    if not selected_path.exists():
        _show_selected_model_missing(st)
        fallback = selected_fallback_model(
            ARTIFACT_DIR, OUTPUT_DIR / "comparison" / "selection.json"
        )
        if fallback is not None:
            models = [fallback] + models
    if not models:
        st.info(
            "No prediction model artifacts are present. Run "
            "`python main.py compare --task regression` or train the owner's models first."
        )
        return
    choice = st.selectbox("Model", models, format_func=lambda item: item["label"])
    if choice.get("stale"):
        st.warning(
            f"{choice['base_label']} is stale and cannot be used for prediction. "
            f"{choice['compatibility_message']} "
            f"Regenerate it with the command below; the page shows it as text only and does not run it."
        )
        st.code(command_for_path(choice["path"]))
        return
    mode = st.radio("Input mode", ["Enter booking", "Upload CSV"], horizontal=True)
    try:
        options = preprocessor_options(preprocessor_path)
    except Exception as error:
        st.error(f"Could not load the saved preprocessor artifact: {error}")
        st.code(command_for_path(preprocessor_path))
        return
    if options is None:
        st.info("The saved preprocessor artifact has no encoder categories.")
        return

    if mode == "Enter booking":
        record = _booking_form(st, options)
        if record is not None:
            try:
                result = apply_artifact_labels(
                    predict_adr(record, model_path=choice["path"]), choice["path"]
                )
            except Exception as error:
                _predict_error(st, error, choice["path"])
            else:
                row = result.iloc[0]
                columns = st.columns(3)
                columns[0].metric("Predicted ADR", f"${row['PredictedADR']:,.2f}")
                columns[1].metric("Model", str(row["Model"]))
                columns[2].metric("Config", str(row["Config"]))
        return

    st.download_button(
        "Download template CSV",
        booking_template().to_csv(index=False),
        file_name="booking_template.csv",
        mime="text/csv",
    )
    upload = st.file_uploader("Bookings CSV", type=["csv"])
    if upload is None:
        return
    try:
        frame = read_booking_csv(upload, max_rows=20001)
    except ValueError as error:
        st.error(f"Could not read the uploaded CSV: {error}")
        st.code("Check that the file is a valid CSV with a header row and consistent columns.")
        return
    if len(frame) > 20000:
        frame = frame.head(20000).copy()
        st.info("Only the first 20,000 rows are predicted.")
    missing = missing_required_columns(frame)
    if missing:
        st.error("Missing required columns: " + ", ".join(missing))
        return
    try:
        result = apply_artifact_labels(
            predict_adr(frame, model_path=choice["path"]), choice["path"]
        )
    except Exception as error:
        if "feature names" not in str(error).lower():
            bad_row = _first_failing_row(frame, choice["path"])
            if bad_row is not None:
                st.error(f"Prediction failed at uploaded row {bad_row} (including the header row).")
        _predict_error(st, error, choice["path"])
        return

    st.success(f"Predicted {len(result):,} bookings.")
    preview = frame.head(200).copy()
    preview["PredictedADR"] = result["PredictedADR"].to_numpy()
    st.dataframe(preview, width="stretch", hide_index=True)
    st.download_button(
        "Download predictions CSV",
        result.to_csv(index=False),
        file_name="predictions.csv",
        mime="text/csv",
    )
    if "ADR" in frame.columns:
        actual = pd.to_numeric(frame["ADR"], errors="coerce")
        valid = actual.notna()
        if valid.any():
            metrics = regression_metrics(actual[valid], result["PredictedADR"].to_numpy()[valid.to_numpy()])
            columns = st.columns(3)
            columns[0].metric("MAE", f"${metrics['MAE']:,.2f}")
            columns[1].metric("RMSE", f"${metrics['RMSE']:,.2f}")
            columns[2].metric("R2", f"{metrics['R2']:.4f}")
            st.caption("Metrics computed on the uploaded file; the ADR column is ignored for prediction.")


def render_selected(st, root):
    root = Path(root)
    chosen = selection(root)
    if chosen is None:
        st.info(
            "comparison/selection.json is missing: not generated yet, run "
            "`python main.py compare --task regression`"
        )
    else:
        columns = st.columns(3)
        columns[0].metric("Selected model", str(chosen.get("selected_model", "")))
        columns[1].metric("Family", str(chosen.get("family", "")))
        columns[2].metric("Config", str(chosen.get("config", "")))
        st.markdown("**Selection criterion**")
        st.write(chosen.get("criterion", ""))
        metrics = []
        for split, key in (("CV", "cv_metrics"), ("Validation", "validation_metrics"),
                           ("Final test", "final_test_metrics")):
            for metric, value in chosen.get(key, {}).items():
                metrics.append({"Split": split, "Metric": metric, "Value": value})
        st.markdown("**Metrics from selection.json**")
        st.dataframe(pd.DataFrame(metrics), width="stretch", hide_index=True)
        _source(st, root / "comparison" / "selection.json")

    _table(st, read_csv(root / "comparison" / "final_test_metrics.csv"),
           root / "comparison" / "final_test_metrics.csv", "Final test metrics")
    _image(st, root / "comparison" / "final_test_diagnostics.png",
           "Final test diagnostics")

    comparison = read_csv(root / "comparison" / "model_comparison.csv")
    st.markdown("**Full model comparison**")
    if comparison is None:
        st.info(
            "comparison/model_comparison.csv is missing: not generated yet, run "
            "`python main.py compare --task regression`"
        )
    else:
        def highlight(row):
            colour = "#d9ead3" if str(row.get("selected", "")).lower() == "true" else ""
            return [f"background-color: {colour}" for _ in row]
        st.dataframe(comparison.style.apply(highlight, axis=1),
                     width="stretch", hide_index=True)
        _source(st, root / "comparison" / "model_comparison.csv")
    _image(st, root / "comparison" / "model_comparison.png",
           "Model comparison")


def render():
    """Build the page."""
    import streamlit as st

    st.set_page_config(page_title="ADR regression", layout="wide")
    st.title("ADR regression - Task A / Subteam 1")
    st.caption("City Hotel (H2): predict ADR at booking creation time.")
    tabs = st.tabs(["Dataset", "Analysis results", "Train / artifacts",
                    "Tuning results", "Predict", "Selected model"])
    with tabs[0]:
        render_dataset(st)
    with tabs[1]:
        render_analysis(st, OUTPUT_DIR, PCA_OUTPUT_DIR)
    with tabs[2]:
        render_artifacts(st)
    with tabs[3]:
        render_tuning(st, OUTPUT_DIR)
    with tabs[4]:
        render_predict(st)
    with tabs[5]:
        render_selected(st, OUTPUT_DIR)
