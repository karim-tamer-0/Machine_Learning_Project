import json

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.classification.pipeline import build_pipeline
from src.classification.threshold import (best_f1_threshold, evaluate_variant, load_tuned_pipeline,
                                          metrics_at_threshold, save_threshold_curves,
                                          threshold_for_recall)
from src.data.loader import load_config
from tests.test_pipeline import _data


def test_best_f1_threshold_on_a_separable_case():
    y = np.array([0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.8, 0.9])
    thr, f1 = best_f1_threshold(y, proba)
    assert f1 == pytest.approx(1.0)
    assert 0.2 < thr <= 0.8


def test_threshold_for_recall_returns_highest_threshold_reaching_the_target():
    y = np.array([0, 0, 1, 1, 1])
    proba = np.array([0.2, 0.6, 0.5, 0.7, 0.9])
    thr, precision, recall = threshold_for_recall(y, proba, 0.66)
    assert thr == pytest.approx(0.7)
    assert recall >= 0.66 and precision == pytest.approx(1.0)


def test_threshold_for_recall_raises_when_impossible():
    with pytest.raises(ValueError):
        threshold_for_recall(np.array([0, 1]), np.array([0.9, 0.1]), 1.1)


def test_lower_threshold_never_lowers_recall_and_counts_add_up():
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    proba = np.array([0.1, 0.4, 0.35, 0.8, 0.55, 0.6, 0.3, 0.2])
    high, low = metrics_at_threshold(y, proba, 0.7), metrics_at_threshold(y, proba, 0.3)
    assert low["recall"] >= high["recall"]
    for m in (high, low):
        assert m["tn"] + m["fp"] + m["fn"] + m["tp"] == len(y)
    assert high["roc_auc"] == pytest.approx(low["roc_auc"])  # threshold-free metric


def test_load_tuned_pipeline_applies_saved_and_extra_parameters(tmp_path):
    (tmp_path / "random_forest_best.json").write_text(
        json.dumps({"best_params": {"model__max_depth": 7}}), encoding="utf-8")
    pipe = load_tuned_pipeline("random_forest", load_config(),
                               {"model__class_weight": "balanced"}, tuning_dir=tmp_path)
    params = pipe.get_params()
    assert params["model__max_depth"] == 7
    assert params["model__class_weight"] == "balanced"


def test_evaluate_variant_returns_three_rules_and_best_f1_is_not_worse_than_default(tmp_path):
    X, y = _data(n=2000)
    X_tr, X_va, y_tr, y_va = X.iloc[:1500], X.iloc[1500:], y.iloc[:1500], y.iloc[1500:]
    pipe = build_pipeline(LogisticRegression(max_iter=1000))
    rows, proba, best_thr = evaluate_variant("lr", "tuned", pipe, X_tr, y_tr, X_va, y_va)
    by_rule = {r["rule"]: r for r in rows}
    assert {"default 0.5", "max F1 on validation"} <= set(by_rule)
    assert by_rule["max F1 on validation"]["f1"] >= by_rule["default 0.5"]["f1"] - 1e-9
    save_threshold_curves(y_va, proba, best_thr, "test", tmp_path / "curve.png")
    assert (tmp_path / "curve.png").exists()