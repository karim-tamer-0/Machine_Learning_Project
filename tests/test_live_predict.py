import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.classification.live_predict import (booking_inputs, clean_category, predict_dataframe,
                                             prepare_new_data, saved_models)
from src.classification.pipeline import build_pipeline
from src.data.loader import get_features
from src.data.split import load_classification_split


@pytest.fixture(scope="module")
def small_model(tmp_path_factory):
    """A small Logistic Regression saved in the same format as `live_predict save`."""
    X_train, X_val, _, y_train, y_val, _ = load_classification_split("strict")
    numeric, categorical = get_features("strict")
    pipeline = build_pipeline(LogisticRegression(max_iter=1000), "strict", scale=True)
    pipeline.fit(X_train.head(3000), y_train.head(3000))
    folder = tmp_path_factory.mktemp("models")
    joblib.dump(pipeline, folder / "logistic_regression.pkl")
    metadata = {"model": "Logistic Regression", "threshold": 0.3,
                "feature_columns": numeric + categorical,
                "inputs": booking_inputs(X_train.head(3000), numeric, categorical)}
    (folder / "logistic_regression.json").write_text(json.dumps(metadata), encoding="utf-8")
    return folder, X_val.head(200), y_val.head(200)


def test_clean_category_matches_the_training_form():
    assert clean_category("  BB   ") == "BB"
    assert clean_category(9) == "9"
    assert clean_category(9.0) == "9"          # an ID read as a decimal number
    assert pd.isna(clean_category(np.nan))     # left for the imputer


def test_prepare_new_data_handles_raw_values(small_model):
    folder, X_val, _ = small_model
    metadata = json.loads((folder / "logistic_regression.json").read_text(encoding="utf-8"))
    raw = X_val.head(3).copy().astype(object)
    raw["Agent"] = [9, "NULL", None]
    raw["Company"] = ["  NULL ", None, "40"]
    raw["ADR"] = ["abc", 100, 120.5]
    raw["Extra"] = 1                            # extra columns are ignored
    X = prepare_new_data(raw, metadata)
    assert list(X.columns) == metadata["feature_columns"]
    assert list(X["Agent"]) == ["9", "NoAgent", "NoAgent"]
    assert list(X["Company"]) == ["NoCompany", "NoCompany", "40"]
    assert np.isnan(X["ADR"].iloc[0])           # text in a number column -> missing -> imputer


def test_missing_columns_are_named(small_model):
    folder, X_val, _ = small_model
    metadata = json.loads((folder / "logistic_regression.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="LeadTime, Meal"):
        prepare_new_data(X_val.drop(columns=["LeadTime", "Meal"]), metadata)


def test_predict_dataframe_with_and_without_answers(small_model):
    folder, X_val, y_val = small_model
    assert saved_models(folder) == ["logistic_regression"]

    with_answers = X_val.assign(IsCanceled=y_val.values)
    predictions, table = predict_dataframe(with_answers, folder)
    assert len(predictions) == len(X_val)       # no row is dropped
    assert predictions["logistic_regression_probability"].between(0, 1).all()
    assert set(predictions["logistic_regression_prediction"]) <= {0, 1}
    row = table.iloc[0]
    assert row["tp"] + row["fp"] + row["fn"] + row["tn"] == len(X_val)
    assert 0 <= row["pr_auc"] <= 1

    _, table = predict_dataframe(X_val, folder)
    assert table is None                        # no IsCanceled column, so no scores


def test_no_saved_models_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="live_predict save"):
        predict_dataframe(pd.DataFrame({"LeadTime": [1]}), tmp_path)
