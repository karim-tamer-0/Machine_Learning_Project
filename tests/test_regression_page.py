import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import joblib
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, Ridge

from src.app.regression_page import (
    AGENT_COMPANY_HELP,
    ARTIFACT_DIR,
    PREPROCESSOR_ARTIFACT,
    RAW_ALL_MODELS,
    apply_artifact_labels,
    artifact_compatibility,
    artifact_model_labels,
    artifact_status,
    booking_template,
    cleaning_summary,
    dataset_week_number,
    default_booking,
    gap_table,
    missing_required_columns,
    missing_value_counts,
    post_cleaning_missing,
    prediction_models,
    preprocessor_options,
    raw_overview,
    read_booking_csv,
    read_csv,
    read_json,
    row_count_chain,
    search_space_table,
    selected_model_label,
    selected_fallback_model,
    selection,
    top_coefficients,
    top_cv_results,
    train_adr,
    tuning_best,
    tuning_comparison,
    tuning_cv_results,
    tuning_improvement,
)
from src.data.loader import PROJECT_ROOT
from src.inference.regression_inference import MONTH_MAP, SAMPLE_BOOKING, predict_adr


def _write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, pd.DataFrame):
        content.to_csv(path, index=False)
    else:
        path.write_text(json.dumps(content), encoding="utf-8")


def _fitted_model(columns):
    frame = pd.DataFrame(
        [[float(i + j) for j in range(len(columns))] for i in range(4)],
        columns=columns,
    )
    return LinearRegression().fit(frame, [1.0, 2.0, 3.0, 4.0])


def test_missing_results_give_none_or_empty(tmp_path):
    assert read_csv(tmp_path / "missing.csv") is None
    assert read_json(tmp_path / "missing.json") is None
    assert selection(tmp_path) is None
    assert gap_table(tmp_path) is None
    assert top_coefficients(tmp_path) is None
    assert tuning_best(tmp_path, "ridge") is None
    assert tuning_comparison(tmp_path, "ridge") is None
    assert tuning_cv_results(tmp_path, "ridge") is None
    assert top_cv_results(None) is None
    assert preprocessor_options(tmp_path / "missing.joblib") is None
    assert prediction_models(tmp_path) == []
    assert raw_overview(tmp_path) is None
    assert cleaning_summary(tmp_path) is None
    assert row_count_chain(tmp_path) is None
    assert post_cleaning_missing(tmp_path) is None
    assert train_adr(tmp_path) is None


def test_csv_reader_keeps_null_text_in_agent_and_company(tmp_path):
    path = tmp_path / "bookings.csv"
    pd.DataFrame([SAMPLE_BOOKING]).to_csv(path, index=False)
    frame = read_booking_csv(path)
    assert frame.loc[0, "Agent"] == "9"
    assert frame.loc[0, "Company"] == "NULL"


def test_preprocessor_options_reads_categories_and_top_countries(tmp_path):
    encoder = SimpleNamespace(
        feature_names_in_=["Country", "Meal"],
        categories_=[["Other"], ["BB", "HB"]],
    )
    path = tmp_path / "regression_preprocessor.joblib"
    joblib.dump({"encoder": encoder, "top_10_countries": ["PRT", "FRA"]}, path)
    options = preprocessor_options(path)
    assert options["Country"] == ["PRT", "FRA", "Other"]
    assert options["Meal"] == ["BB", "HB"]


def test_required_column_validation_lists_missing_fields():
    frame = pd.DataFrame([SAMPLE_BOOKING]).drop(columns=["Agent", "Company"])
    missing = missing_required_columns(frame)
    assert missing == ["Agent", "Company"]


def test_search_space_table_reads_grid_and_range_specs(tmp_path):
    best = {
        "search_space": {
            "model__alpha": {"type": "grid", "values": [0.1, 1.0]},
            "max_depth": {"type": "int", "low": 3, "high": 10},
        },
        "best_params": {"model__alpha": 0.1, "max_depth": 5},
    }
    table = search_space_table(best).set_index("Setting")
    assert table.loc["alpha", "Range"] == "0.1, 1.0"
    assert table.loc["max_depth", "Range"] == "3 to 10"
    assert table.loc["max_depth", "Best"] == 5


def test_tuning_improvement_reads_baseline_and_tuned_rows():
    improved = pd.DataFrame([
        {"config": "baseline (untuned)", "cv_RMSE_mean": 10.0, "val_RMSE": 11.0},
        {"config": "tuned", "cv_RMSE_mean": 9.0, "val_RMSE": 10.0},
    ])
    assert "improved on both" in tuning_improvement(improved)
    worse = improved.copy()
    worse.loc[1, "val_RMSE"] = 12.0
    assert "did not improve" in tuning_improvement(worse)


def test_gap_table_computes_train_to_cv_and_validation_gaps(tmp_path):
    frame = pd.DataFrame([{
        "model": "xgboost", "config": "tuned", "train_RMSE": 9.0,
        "cv_RMSE_mean": 15.0, "val_RMSE": 16.0, "train_R2": 0.95,
        "cv_R2_mean": 0.84, "val_R2": 0.83,
    }])
    _write(tmp_path / "comparison" / "model_comparison.csv", frame)
    table = gap_table(tmp_path)
    assert table.loc[0, "CV RMSE - Train RMSE"] == 6.0
    assert table.loc[0, "Val RMSE - Train RMSE"] == 7.0


def test_artifact_status_and_prediction_models_read_artifact_folder(tmp_path):
    (tmp_path / "regression_preprocessor.joblib").write_bytes(b"x")
    (tmp_path / "regression_linear_regression.pkl").write_bytes(b"y")
    status = artifact_status(tmp_path).set_index("File")
    assert "Compatible" in status.columns
    assert status.loc["regression_preprocessor.joblib", "Status"] == "present"
    assert status.loc["regression_selected_model.joblib", "Status"] == "missing"
    assert status.loc["regression_selected_model.joblib", "Compatible"] == "missing"
    labels = [model["label"] for model in prediction_models(tmp_path)]
    assert labels == ["Linear Regression baseline"]


# ------------------------------------------------------------------- Fix 1: compatibility
def test_artifact_compatibility_ok_stale_and_unknown(tmp_path):
    expected = ["a", "b", "c"]
    ok_path = tmp_path / "ok.joblib"
    joblib.dump(_fitted_model(expected), ok_path)
    status, message = artifact_compatibility(ok_path, expected)
    assert status == "ok"
    assert "match" in message

    bundle_path = tmp_path / "bundle.joblib"
    joblib.dump(
        {"model_name": "ridge", "config": "tuned", "estimator": _fitted_model(expected)},
        bundle_path,
    )
    assert artifact_compatibility(bundle_path, expected)[0] == "ok"

    stale_path = tmp_path / "stale.joblib"
    joblib.dump(_fitted_model(["e", "w", "x", "y", "z"]), stale_path)
    status, message = artifact_compatibility(
        stale_path, ["a", "b", "c", "d", "e"]
    )
    assert status == "stale"
    assert "4 expected feature(s) missing from the model" in message
    assert "first 3: a, b, c" in message
    assert "4 extra model feature(s)" in message
    assert "first 3: w, x, y" in message

    unknown_path = tmp_path / "unknown.joblib"
    no_names_frame = pd.DataFrame(
        [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]], columns=[0, 1]
    )
    unknown_model = Ridge().fit(no_names_frame, [1.0, 2.0, 3.0])
    joblib.dump(unknown_model, unknown_path)
    status, message = artifact_compatibility(unknown_path, ["a", "b"])
    assert status == "unknown"
    assert "feature_names_in_" in message


def test_prediction_models_marks_stale_and_selected_label(tmp_path):
    joblib.dump({"feature_columns": ["a", "b"]}, tmp_path / "regression_preprocessor.joblib")
    joblib.dump(
        {"model_name": "linear_regression", "config": "baseline",
         "estimator": _fitted_model(["a", "b"])},
        tmp_path / "regression_linear_regression.pkl",
    )
    joblib.dump(_fitted_model(["a", "b"]), tmp_path / "regression_ridge_tuned.joblib")
    joblib.dump(_fitted_model(["a"]), tmp_path / "regression_random_forest_tuned.joblib")
    joblib.dump(
        {"model_name": "xgboost", "config": "tuned", "estimator": _fitted_model(["a", "b"])},
        tmp_path / "regression_selected_model.joblib",
    )
    models = {model["name"]: model for model in prediction_models(tmp_path)}
    assert models["regression_selected_model.joblib"]["label"] == "Selected model (xgboost, tuned)"
    assert models["regression_ridge_tuned.joblib"]["label"] == "Tuned Ridge"
    assert models["regression_ridge_tuned.joblib"]["compatibility"] == "ok"
    assert models["regression_random_forest_tuned.joblib"]["label"].endswith("(stale)")
    assert models["regression_random_forest_tuned.joblib"]["stale"] is True
    assert models["regression_random_forest_tuned.joblib"]["compatibility"] == "stale"

    status = artifact_status(tmp_path).set_index("File")
    assert status.loc["regression_ridge_tuned.joblib", "Compatible"] == "ok"
    assert status.loc["regression_random_forest_tuned.joblib", "Compatible"] == "stale"
    assert status.loc["regression_selected_model.joblib", "Compatible"] == "ok"


def test_selected_model_label_reads_bundle_names(tmp_path):
    path = tmp_path / "regression_selected_model.joblib"
    joblib.dump(
        {"model_name": "xgboost", "config": "tuned", "estimator": _fitted_model(["a"])},
        path,
    )
    assert selected_model_label(path) == "Selected model (xgboost, tuned)"


def _fallback_fixture(tmp_path, columns=("a", "b")):
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    selection_path = tmp_path / "comparison" / "selection.json"
    _write(selection_path, {"selected_model": "xgboost", "config": "tuned"})
    joblib.dump(
        {"feature_columns": list(columns)},
        artifact_dir / "regression_preprocessor.joblib",
    )
    model_path = artifact_dir / "regression_xgboost_tuned.joblib"
    joblib.dump(_fitted_model(list(columns)), model_path)
    return artifact_dir, selection_path, model_path


def test_selected_fallback_model_uses_selection_json_and_compatible_artifact(tmp_path):
    artifact_dir, selection_path, model_path = _fallback_fixture(tmp_path)
    entry = selected_fallback_model(artifact_dir, selection_path)
    assert entry is not None
    expected_label = (
        "Selected per selection.json (xgboost, tuned) - "
        "from regression_xgboost_tuned.joblib"
    )
    assert entry["label"] == expected_label
    assert entry["path"] == model_path
    assert entry["stale"] is False
    assert entry["compatibility"] == "ok"
    assert entry["fallback"] is True
    assert artifact_model_labels(entry["path"]) == ("xgboost", "tuned")
    # Normal selector path: the fallback is only used when the bundle is absent.
    assert selected_fallback_model(artifact_dir, selection_path) is not None


def test_selected_fallback_model_absent_when_bundle_present(tmp_path):
    artifact_dir, selection_path, _ = _fallback_fixture(tmp_path)
    joblib.dump(
        {"model_name": "xgboost", "config": "tuned", "estimator": _fitted_model(["a", "b"])},
        artifact_dir / "regression_selected_model.joblib",
    )
    assert selected_fallback_model(artifact_dir, selection_path) is None


def test_selected_fallback_model_absent_when_artifact_stale_or_missing(tmp_path):
    artifact_dir, selection_path, model_path = _fallback_fixture(tmp_path)
    joblib.dump(_fitted_model(["a", "c"]), model_path)
    assert selected_fallback_model(artifact_dir, selection_path) is None

    model_path.unlink()
    assert selected_fallback_model(artifact_dir, selection_path) is None


def test_selected_fallback_model_absent_without_selection_json(tmp_path):
    artifact_dir, selection_path, _ = _fallback_fixture(tmp_path)
    selection_path.unlink()
    assert selected_fallback_model(artifact_dir, selection_path) is None

    _write(selection_path, {"selected_model": "xgboost"})
    assert selected_fallback_model(artifact_dir, selection_path) is None


# ------------------------------------------------------------------- Fix 2: bare labels
def test_artifact_model_labels_mapping():
    mapping = {
        "regression_xgboost_tuned.joblib": ("xgboost", "tuned"),
        "regression_ridge_tuned.joblib": ("ridge", "tuned"),
        "regression_lasso_tuned.joblib": ("lasso", "tuned"),
        "regression_elasticnet_tuned.joblib": ("elasticnet", "tuned"),
        "regression_random_forest_tuned.joblib": ("random_forest", "tuned"),
    }
    for filename, expected in mapping.items():
        assert artifact_model_labels(filename) == expected
        assert artifact_model_labels(Path("artifacts") / filename) == expected
    assert artifact_model_labels("regression_linear_regression.pkl") is None
    assert artifact_model_labels("regression_selected_model.joblib") is None


def test_apply_artifact_labels_replaces_generic_bare_labels_only():
    raw = pd.DataFrame({
        "PredictedADR": [141.0, 142.0],
        "Model": ["loaded_regressor", "loaded_regressor"],
        "Config": ["saved", "saved"],
    })
    labelled = apply_artifact_labels(raw, "artifacts/regression_xgboost_tuned.joblib")
    assert labelled["Model"].tolist() == ["xgboost", "xgboost"]
    assert labelled["Config"].tolist() == ["tuned", "tuned"]
    assert raw.loc[0, "Model"] == "loaded_regressor"

    bundle = pd.DataFrame({
        "PredictedADR": [1.0],
        "Model": ["linear_regression"],
        "Config": ["baseline"],
    })
    unchanged = apply_artifact_labels(bundle, "artifacts/regression_linear_regression.pkl")
    assert unchanged.loc[0, "Model"] == "linear_regression"
    assert unchanged.loc[0, "Config"] == "baseline"


# ------------------------------------------------------------------- Fix 3: form == CSV
def test_dataset_week_number_matches_sample_and_csv_rows():
    assert dataset_week_number(date(2016, 7, 15)) == 29
    if not RAW_ALL_MODELS.exists():
        pytest.skip("All_models_data.csv is missing")
    frame = pd.read_csv(
        RAW_ALL_MODELS,
        usecols=["ArrivalDateYear", "ArrivalDateMonth",
                 "ArrivalDateDayOfMonth", "ArrivalDateWeekNumber"],
    ).dropna().head(500)
    for row in frame.itertuples(index=False):
        arrival = date(
            int(row.ArrivalDateYear),
            MONTH_MAP[str(row.ArrivalDateMonth).strip()],
            int(row.ArrivalDateDayOfMonth),
        )
        assert dataset_week_number(arrival) == int(row.ArrivalDateWeekNumber)


def test_default_booking_equals_sample_booking_field_by_field():
    record = default_booking()
    assert set(record) == set(SAMPLE_BOOKING)
    for field in SAMPLE_BOOKING:
        assert record[field] == SAMPLE_BOOKING[field], field
    assert record["ArrivalDateWeekNumber"] == 29
    assert record["Agent"] == "9"
    assert record["Company"] == "NULL"


def test_agent_company_help_text_is_exact():
    assert AGENT_COMPANY_HELP == (
        "Agent/Company ID, or NULL when there is none. "
        "An agent ID vs NULL changes the prediction."
    )


def test_form_default_and_template_csv_predict_the_same(tmp_path):
    model_path = ARTIFACT_DIR / "regression_linear_regression.pkl"
    if not PREPROCESSOR_ARTIFACT.exists() or not model_path.exists():
        pytest.skip("saved preprocessor or Linear Regression artifact is missing")
    template_path = tmp_path / "booking_template.csv"
    booking_template().to_csv(template_path, index=False)
    csv_frame = read_booking_csv(template_path)
    csv_record = csv_frame.iloc[0].to_dict()
    form_prediction = float(
        predict_adr(default_booking(), model_path=model_path).iloc[0]["PredictedADR"]
    )
    csv_prediction = float(
        predict_adr(csv_record, model_path=model_path).iloc[0]["PredictedADR"]
    )
    assert round(form_prediction, 2) == round(csv_prediction, 2)
    assert form_prediction == pytest.approx(csv_prediction, abs=1e-9)


class _FakeSt:
    def __init__(self):
        self.warnings = []
        self.errors = []
        self.codes = []
        self.infos = []

    def warning(self, message):
        self.warnings.append(message)

    def error(self, message):
        self.errors.append(message)

    def code(self, text):
        self.codes.append(text)

    def info(self, message):
        self.infos.append(message)


def test_show_selected_model_missing_message_and_command():
    import src.app.regression_page as page

    fake = _FakeSt()
    page._show_selected_model_missing(fake)
    assert fake.infos == [
        "The selected-model file has not been created on this machine yet. "
        "Run this once in a terminal (it reads the test split once to report "
        "final metrics), then reload the page:",
        "Until then you can predict with the tuned models listed below.",
    ]
    assert fake.codes == ["python main.py compare --task regression"]


def test_feature_names_error_shows_friendly_stale_message(tmp_path, monkeypatch):
    import src.app.regression_page as page

    pre_path = tmp_path / "regression_preprocessor.joblib"
    joblib.dump({"feature_columns": ["a", "b"]}, pre_path)
    model_path = tmp_path / "regression_random_forest_tuned.joblib"
    joblib.dump(_fitted_model(["a"]), model_path)
    monkeypatch.setattr(page, "PREPROCESSOR_ARTIFACT", pre_path)

    fake = _FakeSt()
    error = ValueError(
        "The feature names should match those that were passed during fit. "
        "Feature names unseen at fit time: b"
    )
    page._predict_error(fake, error, model_path)
    assert not fake.errors
    assert any(
        "Stale artifact" in message and "1 expected feature(s) missing" in message
        for message in fake.warnings
    )
    assert all("should match those" not in message for message in fake.warnings)
    assert "python main.py tune --task regression --model random_forest" in fake.codes


# ------------------------------------------------------------------- Fix 4: missing values
def test_missing_value_counts_include_padded_null_and_text_tokens():
    frame = pd.DataFrame({
        "Agent": ["       NULL", "9", None, "  9 "],
        "Company": ["NULL", " NULL ", "na", ""],
        "Other": [float("nan"), "x", "NaN", "value"],
    })
    counts = missing_value_counts(frame).set_index("column")["missing"]
    assert counts["Agent"] == 2
    assert counts["Company"] == 4
    assert counts["Other"] == 2


def test_shared_table_missing_counts_match_expected_null_placeholders():
    if not RAW_ALL_MODELS.exists():
        pytest.skip("All_models_data.csv is missing")
    overview = raw_overview(PROJECT_ROOT)
    missing = overview["missing"].set_index("column")["missing"]
    assert missing["Agent"] == 7520
    assert missing["Company"] == 74727


def test_post_cleaning_splits_have_zero_missing():
    table = post_cleaning_missing(PROJECT_ROOT)
    if table is None:
        pytest.skip("post-cleaning splits are missing")
    assert (table["Missing cells"] == 0).all()


def test_dataset_labels_and_row_count_chain():
    table = cleaning_summary(PROJECT_ROOT)
    chain = row_count_chain(PROJECT_ROOT)
    if table is None or chain is None:
        pytest.skip("dataset files are missing")
    assert "Shared upstream-cleaned table (All_models_data.csv)" in table["Dataset"].tolist()
    assert "Raw H2 79,330" in chain
    assert "shared upstream-cleaned table (All_models_data.csv) 78,092" in chain
    assert "rows with ADR<=0, zero nights or zero guests removed in src/Preprocessing/All models.py" in chain
    assert "regression cleaned 50,473" in chain
    assert "train 35,329 / validation 7,573 / test 7,571" in chain
