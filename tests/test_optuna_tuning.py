import numpy as np
import optuna
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src.classification.optuna_tuning import (first_trial_reaching, make_objective, search_space, suggest,
                                              trials_for, trials_table)
from src.classification.pipeline import build_pipeline
from src.data.loader import load_config
from tests.test_pipeline import _data


def test_suggest_maps_every_space_type():
    trial = optuna.trial.FixedTrial({"a": 4, "b": 0.01})
    assert suggest(trial, "a", {"type": "int", "low": 2, "high": 5}) == 4
    assert suggest(trial, "b", {"type": "float", "low": 1e-4, "high": 1.0, "log": True}) == 0.01
    with pytest.raises(ValueError):
        suggest(trial, "a", {"type": "banana"})


def test_member_a_spaces_in_config_work_with_optuna():
    config = load_config()
    spaces = config["classification"]["tuning"]["search_spaces"]
    for name in config["classification"]["optuna"]["models"]:
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
        trial = study.ask()
        params = {k: suggest(trial, k, spec) for k, spec in spaces[name].items()}
        assert set(params) == set(spaces[name])


def test_trial_count_per_model_or_overridden():
    assert trials_for("xgboost", {"n_trials": 30}) == 30
    per_model = {"n_trials": {"logistic_regression": 15, "xgboost": 50}}
    assert trials_for("logistic_regression", per_model) == 15
    assert trials_for("xgboost", per_model) == 50
    assert trials_for("xgboost", per_model, override=5) == 5
    config = load_config()["classification"]["optuna"]
    assert trials_for("logistic_regression", config) == 15


def test_overrides_widen_only_the_named_settings():
    config = load_config()
    shared = config["classification"]["tuning"]["search_spaces"]["xgboost"]
    space = search_space("xgboost", config)
    assert space["model__max_depth"]["high"] == 14
    assert space["model__n_estimators"]["high"] == 1000
    assert space["model__learning_rate"] == shared["model__learning_rate"]
    assert shared["model__max_depth"]["high"] == 10          # the shared space is not changed
    assert search_space("logistic_regression", config) == config["classification"]["tuning"]["search_spaces"]["logistic_regression"]


def test_small_study_runs_and_records_trials():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X, y = _data(n=600)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    space = {"model__C": {"type": "float", "low": 0.01, "high": 10, "log": True}}
    pipeline = build_pipeline(LogisticRegression(max_iter=500))
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(make_objective(pipeline, space, X, y, cv), n_trials=4)
    table = trials_table(study)
    assert len(table) == 4
    assert np.all(np.diff(table["best_so_far"]) >= 0)
    assert 0.01 <= study.best_params["model__C"] <= 10


def test_first_trial_reaching_a_score():
    assert first_trial_reaching([0.50, 0.55, 0.61, 0.62], 0.60) == 3
    assert first_trial_reaching([0.50, 0.55], 0.60) is None
