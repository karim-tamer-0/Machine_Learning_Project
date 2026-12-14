import json

import pytest

from src.classification.predict import (ask_for_booking, format_result, load_artifacts,
                                        predict_booking, run_predict, validate_booking)
from tests.test_final_model import fitted_artifacts

GOOD = {
    "LeadTime": 120, "ArrivalDateWeekNumber": 29, "ArrivalDateDayOfMonth": 15,
    "StaysInWeekendNights": 1, "StaysInWeekNights": 3, "Adults": 2, "Children": 0, "Babies": 0,
    "IsRepeatedGuest": 0, "PreviousCancellations": 0, "PreviousBookingsNotCanceled": 0,
    "ADR": 110.0, "ArrivalDateMonth": "July", "Meal": "BB", "MarketSegment": "Online TA",
    "DistributionChannel": "TA/TO", "ReservedRoomType": "A", "CustomerType": "Transient",
    "Agent": "9", "Company": "NoCompany",
}


def artifacts(tmp_path):
    fitted_artifacts(tmp_path)
    return load_artifacts(tmp_path)


def test_missing_artifacts_give_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError) as error:
        load_artifacts(tmp_path)
    assert "main.py train" in str(error.value)


def test_prediction_is_a_probability_and_the_label_follows_the_threshold(tmp_path):
    result = predict_booking(GOOD, artifacts(tmp_path))
    assert 0.0 <= result["cancel_probability"] <= 1.0
    assert result["predicted_canceled"] == (result["cancel_probability"] >= result["threshold"])
    assert result["label"] in ("Canceled", "Not canceled")
    assert result["warnings"] == [] and result["defaults_used"] == []


def test_prediction_matches_the_saved_pipeline_directly(tmp_path):
    import pandas as pd
    pipeline, metadata = artifacts(tmp_path)
    frame = pd.DataFrame([GOOD], columns=metadata["feature_columns"])
    expected = pipeline.predict_proba(frame)[0, 1]
    assert predict_booking(GOOD, (pipeline, metadata))["cancel_probability"] == pytest.approx(expected)


def test_missing_fields_are_filled_with_defaults_and_reported(tmp_path):
    arts = artifacts(tmp_path)
    result = predict_booking({"LeadTime": 30}, arts)
    assert "Adults" in result["defaults_used"] and "LeadTime" not in result["defaults_used"]


def test_invalid_values_are_rejected_with_every_problem_listed(tmp_path):
    _, metadata = artifacts(tmp_path)
    bad = dict(GOOD, ADR=900, LeadTime=-5, Adults=0, Babies=5, StaysInWeekendNights=0, StaysInWeekNights=0)
    errors = validate_booking(bad, metadata)["errors"]
    joined = " | ".join(errors)
    for expected in ("ADR is above", "LeadTime cannot be negative", "Adults must be at least 1",
                     "Babies is above", "at least 1 night"):
        assert expected in joined
    with pytest.raises(ValueError):
        predict_booking(bad, (None, metadata))


def test_text_in_a_number_field_is_an_error(tmp_path):
    _, metadata = artifacts(tmp_path)
    assert any("must be a number" in e for e in validate_booking(dict(GOOD, ADR="cheap"), metadata)["errors"])


def test_text_matching_ignores_case_and_returns_the_canonical_value(tmp_path):
    _, metadata = artifacts(tmp_path)
    checked = validate_booking(dict(GOOD, ArrivalDateMonth="july", Meal="bb", CustomerType="TRANSIENT"), metadata)
    assert checked["errors"] == [] and checked["warnings"] == []
    assert checked["record"]["ArrivalDateMonth"] == "July" and checked["record"]["Meal"] == "BB"


def test_invalid_value_in_a_fixed_field_is_an_error_with_suggestions(tmp_path):
    _, metadata = artifacts(tmp_path)
    errors = validate_booking(dict(GOOD, MarketSegment="Onlin TA"), metadata)["errors"]
    assert len(errors) == 1 and "MarketSegment" in errors[0] and "Did you mean: Online TA" in errors[0]
    with pytest.raises(ValueError):
        predict_booking(dict(GOOD, MarketSegment="Space Tourism"), artifacts(tmp_path))


def test_unseen_agent_or_company_and_unknown_field_only_warn(tmp_path):
    arts = artifacts(tmp_path)
    result = predict_booking(dict(GOOD, Agent="777", Colour="red"), arts)
    assert any("Agent = '777'" in w for w in result["warnings"])
    assert any("Colour" in w for w in result["warnings"])


def test_ask_for_booking_keeps_defaults_when_the_user_presses_enter(tmp_path):
    _, metadata = artifacts(tmp_path)
    prompts = []
    record = ask_for_booking(metadata, ask=lambda text: prompts.append(text) or "")
    assert record == {} and len(prompts) == len(metadata["feature_columns"])
    answers = iter(["45"] + [""] * (len(prompts) - 1))
    assert ask_for_booking(metadata, ask=lambda text: next(answers)) == {"LeadTime": "45"}


def test_run_predict_reads_a_json_file_and_prints_the_result(tmp_path, monkeypatch, capsys):
    import src.classification.predict as predict_module
    arts = artifacts(tmp_path)
    monkeypatch.setattr(predict_module, "load_artifacts", lambda: arts)
    path = tmp_path / "booking.json"
    path.write_text(json.dumps(GOOD), encoding="utf-8")
    result = run_predict(str(path))
    output = capsys.readouterr().out
    assert "Prediction:" in output and "Cancellation probability" in output
    assert result["model"] == "logistic_regression"
    assert format_result(result).startswith("Prediction:")


def test_run_predict_exits_with_a_message_for_an_invalid_booking(tmp_path, monkeypatch):
    import src.classification.predict as predict_module
    arts = artifacts(tmp_path)
    monkeypatch.setattr(predict_module, "load_artifacts", lambda: arts)
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(dict(GOOD, Adults=0)), encoding="utf-8")
    with pytest.raises(SystemExit):
        run_predict(str(path))