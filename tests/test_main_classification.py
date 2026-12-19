import pytest

from main import build_parser, main


def test_predict_accepts_an_input_file_and_other_commands_do_not():
    args = build_parser().parse_args(["predict", "--task", "classification", "--input", "b.json"])
    assert args.command == "predict" and args.input == "b.json"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["train", "--input", "b.json"])


def test_new_classification_commands_exist():
    for command in ("train", "predict", "threshold", "lda", "tune"):
        assert build_parser().parse_args([command]).command == command


def test_classification_only_commands_refuse_other_tasks():
    # predict is not listed: it also supports regression (ADR) since the regression team added it
    for command in ("train", "threshold", "lda"):
        with pytest.raises(SystemExit):
            main([command, "--task", "regression"])


def test_classification_tune_is_dispatched(monkeypatch):
    import src.classification.tuning as tuning
    called = {}
    monkeypatch.setattr(tuning, "run_tuning", lambda model: called.update(model=model))
    main(["tune", "--task", "classification", "--model", "random_forest"])
    assert called["model"] == "random_forest"


def test_train_uses_the_configured_model_unless_one_is_named(monkeypatch):
    import src.classification.final_model as final_model
    called = []
    monkeypatch.setattr(final_model, "train_final", lambda model=None: called.append(model))
    main(["train", "--task", "classification"])
    main(["train", "--task", "classification", "--model", "random_forest"])
    assert called == [None, "random_forest"]


def test_predict_is_dispatched_with_the_input_path(monkeypatch):
    import src.classification.predict as predict
    called = {}
    monkeypatch.setattr(predict, "run_predict", lambda path: called.update(path=path))
    main(["predict", "--task", "classification", "--input", "b.json"])
    assert called["path"] == "b.json"