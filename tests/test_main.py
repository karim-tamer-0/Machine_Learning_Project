import pytest

from main import build_parser, main
from src.classification.baseline import baseline_models, select_models


def test_parser_reads_command_task_and_model():
    args = build_parser().parse_args(
        ["baseline", "--task", "classification", "--model", "random_forest"])
    assert args.command == "baseline"
    assert args.task == "classification"
    assert args.model == "random_forest"


def test_parser_reads_regression_task_and_model():
    args = build_parser().parse_args(
        ["evaluate", "--task", "regression", "--model", "linear_regression"])
    assert args.command == "evaluate"
    assert args.task == "regression"
    assert args.model == "linear_regression"


def test_defaults_are_classification_and_all_models():
    args = build_parser().parse_args(["evaluate"])
    assert args.task == "classification" and args.model == "all"


def test_unimplemented_task_exits_with_a_message():
    with pytest.raises(SystemExit):
        main(["baseline", "--task", "clustering"])


def test_regression_baseline_is_dispatched(monkeypatch):
    import src.regression.baseline_M2 as baseline_M2

    called = {}
    monkeypatch.setattr(baseline_M2, "run_baseline_cv", lambda model: called.update(model=model))
    main(["baseline", "--task", "regression", "--model", "linear_regression"])
    assert called["model"] == "linear_regression"


def test_regression_evaluate_is_dispatched(monkeypatch):
    import src.regression.baseline_M2 as baseline_M2

    called = {}
    monkeypatch.setattr(
        baseline_M2, "run_validation_report", lambda model: called.update(model=model))
    main(["evaluate", "--task", "regression", "--model", "linear_regression"])
    assert called["model"] == "linear_regression"


def test_regression_pca_is_dispatched(monkeypatch):
    import src.regression.pca_regression as pca_regression

    called = {}
    monkeypatch.setattr(
        pca_regression,
        "run_pca_experiment",
        lambda *args, **kwargs: called.update(ran=True, **kwargs),
    )
    main(["pca", "--task", "regression"])
    assert called["ran"]
    assert called["model_name"] == "linear_regression"


def test_regression_pca_model_is_dispatched(monkeypatch):
    import src.regression.pca_regression as pca_regression

    called = {}
    monkeypatch.setattr(
        pca_regression,
        "run_pca_experiment",
        lambda *args, **kwargs: called.update(ran=True, **kwargs),
    )
    main(["pca", "--task", "regression", "--model", "ridge"])
    assert called == {"ran": True, "model_name": "ridge"}


def test_regression_random_forest_pca_is_dispatched(monkeypatch):
    import src.regression.random_forest_pca as random_forest_pca

    called = {}
    monkeypatch.setattr(
        random_forest_pca, "run_pca_comparison", lambda: called.update(ran=True))
    main(["pca", "--task", "regression", "--model", "random_forest"])
    assert called["ran"]


def test_classification_pca_is_dispatched(monkeypatch):
    import src.classification.pca as classification_pca

    called = {}
    monkeypatch.setattr(
        classification_pca, "run_pca_analysis", lambda: called.update(ran=True))
    main(["pca", "--task", "classification"])
    assert called["ran"]


def test_pca_rejects_clustering():
    with pytest.raises(SystemExit):
        main(["pca", "--task", "clustering"])


def test_unknown_model_exits_with_a_message():
    with pytest.raises(SystemExit):
        select_models(baseline_models(42), "not_a_model")


def test_select_models_all_and_single():
    models = baseline_models(42)
    assert set(select_models(models, "all")) == set(models)
    assert list(select_models(models, "random_forest")) == ["random_forest"]


@pytest.mark.parametrize("model_name", ["ridge", "lasso", "elasticnet"])
def test_regression_tune_ridge_is_dispatched(monkeypatch, model_name):
    import src.regression.linear_tuning as linear_tuning

    called = []
    monkeypatch.setattr(linear_tuning, "run_tuning", lambda name: called.append(name))
    main(["tune", "--task", "regression", "--model", model_name])
    assert called == [model_name]


def test_regression_tune_random_forest_is_dispatched(monkeypatch):
    import src.regression.random_forest_tuning as random_forest_tuning

    called = []
    monkeypatch.setattr(random_forest_tuning, "run_tuning", lambda: called.append("random_forest"))
    main(["tune", "--task", "regression", "--model", "random_forest"])
    assert called == ["random_forest"]


def test_regression_tune_xgboost_is_dispatched(monkeypatch):
    import src.regression.xgboost_tuning as xgboost_tuning

    called = []
    monkeypatch.setattr(xgboost_tuning, "run_tuning", lambda: called.append("xgboost"))
    main(["tune", "--task", "regression", "--model", "xgboost"])
    assert called == ["xgboost"]


def test_regression_tune_all_runs_linear_random_forest_and_xgboost(monkeypatch):
    import src.regression.linear_tuning as linear_tuning
    import src.regression.random_forest_tuning as random_forest_tuning
    import src.regression.xgboost_tuning as xgboost_tuning

    called = []
    monkeypatch.setattr(linear_tuning, "run_all_tuning", lambda: called.append("linear"))
    monkeypatch.setattr(random_forest_tuning, "run_tuning", lambda: called.append("random_forest"))
    monkeypatch.setattr(xgboost_tuning, "run_tuning", lambda: called.append("xgboost"))
    main(["tune", "--task", "regression", "--model", "all"])
    assert called == ["linear", "random_forest", "xgboost"]


def test_regression_tune_rejects_unknown_model(monkeypatch):
    import src.regression.linear_tuning as linear_tuning
    import src.regression.random_forest_tuning as random_forest_tuning

    called = []
    monkeypatch.setattr(linear_tuning, "run_tuning", lambda name: called.append(name))
    monkeypatch.setattr(linear_tuning, "run_all_tuning", lambda: called.append("linear"))
    monkeypatch.setattr(random_forest_tuning, "run_tuning", lambda: called.append("random_forest"))
    with pytest.raises(SystemExit, match="Regression tuning supports"):
        main(["tune", "--task", "regression", "--model", "svr"])
    assert called == []


def test_regression_compare_is_dispatched(monkeypatch):
    import src.regression.comparison as reg_comp

    called = {}
    monkeypatch.setattr(reg_comp, "run_comparison", lambda: called.update(ran=True))
    main(["compare", "--task", "regression"])
    assert called["ran"]


def test_regression_predict_is_dispatched(monkeypatch):
    import src.inference.regression_inference as reg_inf

    called = {}
    monkeypatch.setattr(
        reg_inf,
        "run_cli_prediction",
        lambda input_path=None, output_path=None: called.update(inp=input_path, out=output_path),
    )
    main(["predict", "--task", "regression", "--input", "sample.json", "--output", "pred.csv"])
    assert called == {"inp": "sample.json", "out": "pred.csv"}
