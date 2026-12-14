"""Saved-artifact inference pipeline for Task A (ADR Regression).

Compliance with CSE382 Sections 5, 13, 17, 21
---------------------------------------------
* Loads pre-fitted preprocessing objects (`artifacts/regression_preprocessor.joblib`)
  and the selected trained regression model (`artifacts/regression_selected_model.joblib`).
* Never retrains the model during inference.
* Accepts raw booking records (dict, JSON file, CSV file, or built-in sample booking),
  applies the exact booking-creation-time preprocessing (whitespace stripping, NULL
  handling, HasAgent/HasCompany flags, post-booking column exclusion, month mapping,
  top-10 country grouping, train-fitted StandardScaler and OneHotEncoder), and returns
  predicted ADR values in dollars.

Run from the repository root:

    python main.py predict --task regression
    python main.py predict --task regression --input path/to/bookings.json
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.regression.baseline_M2 import DATA_DIR, PROJECT_ROOT
# M2 - Import additive row-wise features so inference matches the training pipeline.
from src.Preprocessing.Regression.features_M2 import ALL_FEATURE_GROUPS, ENGINEERED_COLUMNS, FEATURE_GROUP_COLUMNS, add_engineered_features

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
PREPROCESSOR_ARTIFACT = ARTIFACT_DIR / "regression_preprocessor.joblib"
MODEL_ARTIFACT = ARTIFACT_DIR / "regression_selected_model.joblib"

MONTH_MAP = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}

CATEGORICAL_COLS = [
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "DepositType",
    "CustomerType",
]

NUMERICAL_COLS = [
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateMonth",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
    "HasAgent",
    "HasCompany",
]

LEAKAGE_AND_ID_COLS = [
    "IsCanceled",
    "ReservationStatus",
    "ReservationStatusDate",
    "AssignedRoomType",
    "BookingChanges",
    "DaysInWaitingList",
    "Agent",
    "Company",
    "ADR",
]

SAMPLE_BOOKING = {
    "LeadTime": 45,
    "ArrivalDateYear": 2016,
    "ArrivalDateMonth": "July",
    "ArrivalDateWeekNumber": 29,
    "ArrivalDateDayOfMonth": 15,
    "StaysInWeekendNights": 2,
    "StaysInWeekNights": 3,
    "Adults": 2,
    "Children": 1,
    "Babies": 0,
    "Meal": "BB",
    "Country": "FRA",
    "MarketSegment": "Online TA",
    "DistributionChannel": "TA/TO",
    "IsRepeatedGuest": 0,
    "PreviousCancellations": 0,
    "PreviousBookingsNotCanceled": 0,
    "ReservedRoomType": "D",
    "DepositType": "No Deposit",
    "Agent": "9",
    "Company": "NULL",
    "CustomerType": "Transient",
    "RequiredCarParkingSpaces": 0,
    "TotalOfSpecialRequests": 2,
}


def ensure_preprocessor_artifact(data_dir=None, artifact_path=None):
    """Build `regression_preprocessor.joblib` from the Milestone 2 cleaned table without touching split CSVs.

    Used once during artifact setup when `.joblib` files were excluded from Git.
    """
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    artifact_path = Path(artifact_path) if artifact_path is not None else PREPROCESSOR_ARTIFACT
    cleaned_path = data_dir / "regression_cleaned.csv"
    if not cleaned_path.exists():
        raise SystemExit(
            f"Cleaned Milestone 2 dataset not found at {cleaned_path}. "
            "Run: python src/Preprocessing/Regression/Regression_M2.py"
        )

    df = pd.read_csv(cleaned_path)
    X = df.drop(columns=["ADR"])
    y = df["ADR"]
    X_temp, _, y_temp, _ = train_test_split(X, y, test_size=0.15, random_state=42)
    X_train, _, _, _ = train_test_split(X_temp, y_temp, test_size=0.1765, random_state=42)

    categorical_cols = list(CATEGORICAL_COLS)
    numerical_cols = [col for col in X_train.columns if col not in categorical_cols]

    encoder = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
    encoder.fit(X_train[categorical_cols])

    scaler = StandardScaler()
    scaler.fit(X_train[numerical_cols])

    top_10_countries = sorted(c for c in df["Country"].unique() if c != "Other")
    country_mode = str(X_train["Country"].mode()[0])

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    # M2 - Compute the exact final model input order for inference validation.
    feature_columns = numerical_cols + list(encoder.get_feature_names_out(categorical_cols))
    payload = {
        "scaler": scaler,
        "encoder": encoder,
        "top_10_countries": top_10_countries,
        "country_mode": country_mode,
        "numerical_cols": numerical_cols,
        "categorical_cols": categorical_cols,
        # M2 - Store the final feature-name order in the saved artifact.
        "feature_columns": feature_columns,
    }
    joblib.dump(payload, artifact_path)
    return payload


def load_regression_artifacts(preprocessor_path=None, model_path=None):
    """Load saved preprocessing and selected regression model artifacts without retraining."""
    preprocessor_path = Path(preprocessor_path) if preprocessor_path is not None else PREPROCESSOR_ARTIFACT
    model_path = Path(model_path) if model_path is not None else MODEL_ARTIFACT

    if not preprocessor_path.exists():
        raise SystemExit(
            f"Preprocessor artifact not found at {preprocessor_path}. "
            "Generate artifacts first with `python src/Preprocessing/Regression/Regression_M2.py` "
            "or `python -m src.inference.regression_inference --prepare-artifacts`."
        )
    if not model_path.exists():
        raise SystemExit(
            f"Selected regression model artifact not found at {model_path}. "
            "Run `python main.py compare --task regression` first."
        )

    preprocessor = joblib.load(preprocessor_path)
    model_bundle = joblib.load(model_path)
    if not isinstance(model_bundle, dict) or "estimator" not in model_bundle:
        model_bundle = {
            "model_name": "loaded_regressor",
            "config": "saved",
            "params": {},
            "feature_columns": None,
            "estimator": model_bundle,
        }
    return preprocessor, model_bundle


def transform_raw_bookings(records, preprocessor):
    # M2 - Describe the feature matrix without a stale fixed feature count.
    """Transform raw booking record(s) into the Milestone 2 feature matrix using saved artifacts."""
    if isinstance(records, dict):
        df = pd.DataFrame([records])
    elif isinstance(records, pd.DataFrame):
        df = records.copy()
    else:
        df = pd.DataFrame(list(records))

    df.columns = df.columns.astype(str).str.strip()
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip()

    df = df.replace(["NULL", " NULL", "nan", "None", ""], pd.NA)

    if "HasAgent" not in df.columns:
        if "Agent" in df.columns:
            df["HasAgent"] = df["Agent"].notna().astype(int)
        else:
            df["HasAgent"] = 0
    else:
        df["HasAgent"] = pd.to_numeric(df["HasAgent"], errors="coerce").fillna(0).astype(int)

    if "HasCompany" not in df.columns:
        if "Company" in df.columns:
            df["HasCompany"] = df["Company"].notna().astype(int)
        else:
            df["HasCompany"] = 0
    else:
        df["HasCompany"] = pd.to_numeric(df["HasCompany"], errors="coerce").fillna(0).astype(int)

    df = df.drop(columns=[c for c in LEAKAGE_AND_ID_COLS if c in df.columns])

    if "Children" in df.columns:
        df["Children"] = pd.to_numeric(df["Children"], errors="coerce").fillna(0)

    if "ArrivalDateMonth" in df.columns:
        mapped = df["ArrivalDateMonth"].map(MONTH_MAP)
        numeric_month = pd.to_numeric(df["ArrivalDateMonth"], errors="coerce")
        df["ArrivalDateMonth"] = mapped.where(mapped.notna(), numeric_month)

    scaler = preprocessor["scaler"]
    encoder = preprocessor["encoder"]
    top_10 = set(preprocessor["top_10_countries"])
    country_mode = preprocessor.get("country_mode", "PRT")

    numerical_cols = list(getattr(scaler, "feature_names_in_", NUMERICAL_COLS))
    categorical_cols = list(getattr(encoder, "feature_names_in_", CATEGORICAL_COLS))
    # M2 - Keep derived engineered fields out of the raw required-field list.
    source_numerical_cols = [col for col in numerical_cols if col not in ENGINEERED_COLUMNS]
    # M2 - Identify the engineered columns that the saved scaler expects.
    selected_engineered_cols = [col for col in numerical_cols if col in ENGINEERED_COLUMNS]
    # M2 - Compute only complete groups whose columns are all selected.
    selected_groups = tuple(
        # M2 - Keep group order deterministic.
        group for group in ALL_FEATURE_GROUPS
        # M2 - Require every column in the group to be selected.
        if set(FEATURE_GROUP_COLUMNS[group]).issubset(selected_engineered_cols)
    # M2 - Close the selected-group expression.
    )

    # M2 - Validate only source fields that callers must provide directly.
    missing_required = [
        # M2 - Use source fields plus categorical fields for the missing check.
        c for c in (source_numerical_cols + categorical_cols) if c not in df.columns
    ]
    if missing_required:
        raise ValueError(
            f"Booking input is missing required pre-booking fields: {', '.join(missing_required)}"
        )

    df["Country"] = df["Country"].fillna(country_mode).astype(str).str.strip()
    df["Country"] = df["Country"].where(df["Country"].isin(top_10), "Other")

    for col in categorical_cols:
        df[col] = df[col].astype(str).str.strip()
    # M2 - Convert source numeric fields before deriving engineered features.
    for col in source_numerical_cols:
        # M2 - Keep source conversion identical to the training pipeline.
        df[col] = pd.to_numeric(df[col], errors="raise")
    # M2 - Build only the engineered fields selected by the saved scaler.
    df = add_engineered_features(df, selected_groups)
    for col in numerical_cols:
        df[col] = pd.to_numeric(df[col], errors="raise")

    num_df = pd.DataFrame(
        scaler.transform(df[numerical_cols]),
        columns=numerical_cols,
        index=df.index,
    )
    cat_df = pd.DataFrame(
        encoder.transform(df[categorical_cols]),
        columns=encoder.get_feature_names_out(categorical_cols),
        index=df.index,
    )
    features = pd.concat([num_df, cat_df], axis=1)
    # M2 - Read the final feature order saved with the preprocessor artifact.
    expected_feature_columns = preprocessor.get("feature_columns")
    # M2 - Fail clearly when the artifact predates the feature-name contract.
    if expected_feature_columns is None:
        # M2 - Tell the user how to regenerate the missing feature names.
        raise ValueError("Saved preprocessor artifact is missing feature_columns. Regenerate it with: python src/Preprocessing/Regression/Regression_M2.py")
    # M2 - Fail clearly when inference builds a different model input matrix.
    if list(features.columns) != list(expected_feature_columns):
        # M2 - Report expected columns that inference did not build.
        missing = [column for column in expected_feature_columns if column not in features.columns]
        # M2 - Report inference columns that the saved artifact does not expect.
        unexpected = [column for column in features.columns if column not in expected_feature_columns]
        # M2 - Raise a clear error instead of letting the model fail later.
        raise ValueError(f"Inference feature columns do not match saved preprocessor feature columns. Missing: {missing}. Unexpected: {unexpected}.")
    return features


def predict_adr(records, preprocessor_path=None, model_path=None):
    """Load saved artifacts and return a DataFrame with predicted ADR for raw booking inputs."""
    preprocessor, model_bundle = load_regression_artifacts(preprocessor_path, model_path)
    X = transform_raw_bookings(records, preprocessor)
    expected_cols = model_bundle.get("feature_columns")
    if expected_cols is not None:
        X = X[expected_cols]
    preds = np.asarray(model_bundle["estimator"].predict(X), dtype=float)
    return pd.DataFrame({
        "PredictedADR": preds,
        "Model": model_bundle.get("model_name", "selected"),
        "Config": model_bundle.get("config", "tuned"),
    })


def load_input_records(input_path=None):
    """Read booking records from a JSON or CSV file, or return the default sample booking."""
    if input_path is None:
        return [SAMPLE_BOOKING]
    path = Path(input_path)
    if not path.exists():
        raise SystemExit(f"Input booking file not found: {path}")
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, list) else [payload]
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise SystemExit(f"Unsupported input format '{path.suffix}'. Use .json or .csv.")


def run_cli_prediction(input_path=None, output_path=None, preprocessor_path=None, model_path=None):
    """CLI entry point for `python main.py predict --task regression`."""
    records = load_input_records(input_path)
    result = predict_adr(records, preprocessor_path=preprocessor_path, model_path=model_path)
    if input_path is None:
        print("Using sample City Hotel booking (pass --input bookings.json or .csv for custom inputs):")
        print(json.dumps(SAMPLE_BOOKING, indent=2))
    print("\nPredicted ADR ($):")
    print(result.round(2).to_string(index=False))
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(out, index=False)
        print("saved:", out)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Saved-artifact ADR regression inference")
    parser.add_argument("--prepare-artifacts", action="store_true",
                        help="Build regression_preprocessor.joblib from Milestone 2 cleaned table")
    parser.add_argument("--input", default=None, help="Path to .json or .csv booking records")
    parser.add_argument("--output", default=None, help="Optional CSV path to write predictions")
    cli_args = parser.parse_args()
    if cli_args.prepare_artifacts:
        ensure_preprocessor_artifact()
        print("saved:", PREPROCESSOR_ARTIFACT)
    else:
        run_cli_prediction(input_path=cli_args.input, output_path=cli_args.output)
