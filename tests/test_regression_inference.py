import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

import src.inference.regression_inference as reg_inf


def _build_tiny_artifacts(tmp_path):
    rows = []
    countries = ["PRT", "FRA", "GBR", "DEU", "ESP", "ITA", "BEL", "BRA", "NLD", "USA", "Other"]
    for idx in range(40):
        b = dict(reg_inf.SAMPLE_BOOKING)
        b["LeadTime"] = 10 + idx * 3
        b["ArrivalDateMonth"] = (idx % 12) + 1
        b["Country"] = countries[idx % len(countries)]
        b["Meal"] = ["BB", "HB", "SC"][idx % 3]
        b["ReservedRoomType"] = ["A", "D", "E"][idx % 3]
        b["DepositType"] = ["No Deposit", "Non Refund"][idx % 2]
        b["CustomerType"] = ["Transient", "Transient-Party"][idx % 2]
        b["HasAgent"] = idx % 2
        b["HasCompany"] = (idx + 1) % 2
        b.pop("Agent", None)
        b.pop("Company", None)
        b["ADR"] = 75.0 + 0.5 * b["LeadTime"] + 15.0 * b["HasAgent"]
        rows.append(b)
    cleaned = pd.DataFrame(rows)
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(data_dir / "regression_cleaned.csv", index=False)

    prep_path = tmp_path / "artifacts" / "regression_preprocessor.joblib"
    preprocessor = reg_inf.ensure_preprocessor_artifact(data_dir=data_dir, artifact_path=prep_path)

    X_mat = reg_inf.transform_raw_bookings(cleaned.drop(columns=["ADR"]), preprocessor)
    estimator = Ridge(alpha=1.0, random_state=42).fit(X_mat, cleaned["ADR"])
    model_path = tmp_path / "artifacts" / "regression_selected_model.joblib"
    joblib.dump(
        {
            "model_name": "ridge",
            "config": "tuned",
            "params": {"alpha": 1.0},
            "feature_columns": list(X_mat.columns),
            "estimator": estimator,
        },
        model_path,
    )
    return prep_path, model_path


def test_inference_loads_saved_artifacts_without_retraining_and_strips_leakage(tmp_path, monkeypatch):
    prep_path, model_path = _build_tiny_artifacts(tmp_path)

    def forbidden_fit(*args, **kwargs):
        raise AssertionError("Inference must load saved artifacts, never call fit()")

    monkeypatch.setattr(Ridge, "fit", forbidden_fit)

    raw_with_leakage = dict(reg_inf.SAMPLE_BOOKING)
    raw_with_leakage["Agent"] = "   9   "
    raw_with_leakage["Company"] = "   NULL  "
    raw_with_leakage["Country"] = "JPN"  # unseen rare country -> mapped to Other
    raw_with_leakage["IsCanceled"] = 1
    raw_with_leakage["ReservationStatus"] = "Canceled"
    raw_with_leakage["AssignedRoomType"] = "G"

    preds = reg_inf.predict_adr(raw_with_leakage, preprocessor_path=prep_path, model_path=model_path)
    assert len(preds) == 1
    assert np.isfinite(preds["PredictedADR"].iloc[0])
    assert preds["Model"].iloc[0] == "ridge"


def test_cli_prediction_reads_json_and_writes_csv(tmp_path):
    prep_path, model_path = _build_tiny_artifacts(tmp_path)
    json_input = tmp_path / "bookings.json"
    json_input.write_text(json.dumps([reg_inf.SAMPLE_BOOKING]), encoding="utf-8")
    csv_output = tmp_path / "predictions.csv"

    out = reg_inf.run_cli_prediction(
        input_path=json_input,
        output_path=csv_output,
        preprocessor_path=prep_path,
        model_path=model_path,
    )
    assert csv_output.exists()
    assert len(out) == 1
    assert np.isfinite(out["PredictedADR"].iloc[0])


def test_missing_required_field_raises_clear_error(tmp_path):
    prep_path, _ = _build_tiny_artifacts(tmp_path)
    preprocessor = joblib.load(prep_path)
    incomplete = {"LeadTime": 10}
    with pytest.raises(ValueError, match="missing required pre-booking fields"):
        reg_inf.transform_raw_bookings(incomplete, preprocessor)


def test_preprocessor_reproduces_milestone_2_validation_features_exactly(tmp_path):
    """Verify ensure_preprocessor_artifact matches the committed Milestone 2 val_regression.csv."""
    prep_path = tmp_path / "prep.joblib"
    preprocessor = reg_inf.ensure_preprocessor_artifact(artifact_path=prep_path)
    cleaned = pd.read_csv(reg_inf.DATA_DIR / "regression_cleaned.csv")
    val_committed = pd.read_csv(reg_inf.DATA_DIR / "val_regression.csv")

    from sklearn.model_selection import train_test_split
    X = cleaned.drop(columns=["ADR"])
    y = cleaned["ADR"]
    X_temp, _, y_temp, _ = train_test_split(X, y, test_size=0.15, random_state=42)
    _, X_val_raw, _, y_val_raw = train_test_split(X_temp, y_temp, test_size=0.1765, random_state=42)

    transformed = reg_inf.transform_raw_bookings(X_val_raw, preprocessor)
    assert list(transformed.columns) == list(val_committed.drop(columns=["ADR"]).columns)
    np.testing.assert_allclose(
        transformed.to_numpy(),
        val_committed.drop(columns=["ADR"]).to_numpy(),
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(y_val_raw.to_numpy(), val_committed["ADR"].to_numpy())
# M2 - Separate the new inference scaling test from the parity test.
# M2 - Verify inference applies the saved scaler to engineered columns.
def test_inference_applies_saved_scaler_to_engineered_columns(tmp_path):
    # M2 - Build the real preprocessor from the active cleaned table.
    preprocessor = reg_inf.ensure_preprocessor_artifact(artifact_path=tmp_path / "prep.joblib")
    # M2 - Transform one raw booking through the inference path.
    transformed = reg_inf.transform_raw_bookings(reg_inf.SAMPLE_BOOKING, preprocessor)
    # M2 - Rebuild the same raw engineered values before scaling.
    raw = pd.DataFrame([reg_inf.SAMPLE_BOOKING])
    # M2 - Apply the existing month mapping used by inference.
    raw["ArrivalDateMonth"] = raw["ArrivalDateMonth"].map(reg_inf.MONTH_MAP)
    # M2 - Compute only the selected row-wise groups from source fields.
    raw = reg_inf.add_engineered_features(raw, ("B", "D"))
    # M2 - Read the saved scaler for expected values.
    scaler = preprocessor["scaler"]
    # M2 - Confirm the artifact stores the final feature-name order.
    assert preprocessor["feature_columns"] == list(transformed.columns)
    # M2 - Get the saved scaler feature order.
    scaler_columns = list(scaler.feature_names_in_)
    # M2 - Check every selected engineered column.
    for column in (
        # M2 - Group B engineered columns.
        "arrival_dow", "arrival_dayofyear", "arrival_is_weekend",
        # M2 - Group D engineered columns.
        "booking_month", "booking_dow",
    # M2 - Close the engineered column tuple.
    ):
        # M2 - Find the saved scaler position for this column.
        index = scaler_columns.index(column)
        # M2 - Compute the expected standardized value.
        expected = (float(raw[column].iloc[0]) - scaler.mean_[index]) / scaler.scale_[index]
        # M2 - Inference output must match the train-fitted scaler.
        assert transformed[column].iloc[0] == pytest.approx(expected, rel=1e-10, abs=1e-10)

# M2 - Verify inference rejects a mismatched saved feature-name order.
# M2 - Use the real artifact and corrupt only the expected feature list.
def test_inference_rejects_mismatched_saved_feature_names(tmp_path):
    # M2 - Build the real preprocessor from the active cleaned table.
    preprocessor = reg_inf.ensure_preprocessor_artifact(artifact_path=tmp_path / "prep.joblib")
    # M2 - Copy the stored feature names before corrupting one name.
    preprocessor["feature_columns"] = list(preprocessor["feature_columns"])
    # M2 - Replace one expected feature with a name inference does not build.
    preprocessor["feature_columns"][0] = "not_a_real_feature"
    # M2 - Require a clear feature mismatch error.
    with pytest.raises(ValueError, match="Inference feature columns do not match saved preprocessor feature columns"):
        # M2 - Transform one raw booking with the corrupted feature-name order.
        reg_inf.transform_raw_bookings(reg_inf.SAMPLE_BOOKING, preprocessor)
