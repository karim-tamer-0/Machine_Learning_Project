import json

import pandas as pd

from src.app.classification_page import (comparison_table, cv_metrics, final_metrics, form_fields,
                                         search_space, selection, tuning_summary)


def _write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, pd.DataFrame):
        content.to_csv(path, index=False)
    else:
        path.write_text(json.dumps(content), encoding="utf-8")


def test_missing_results_give_none(tmp_path):
    assert selection(tmp_path) is None
    assert comparison_table(tmp_path) is None
    assert final_metrics(tmp_path, "xgboost") is None
    assert cv_metrics(tmp_path, "xgboost") is None
    assert tuning_summary(tmp_path).empty


def test_optuna_selection_wins_over_random_search(tmp_path):
    _write(tmp_path / "comparison" / "selection.json", {"selected_model": "old"})
    assert selection(tmp_path)["selected_model"] == "old"
    _write(tmp_path / "comparison_optuna" / "selection.json", {"selected_model": "new"})
    assert selection(tmp_path)["selected_model"] == "new"


def test_tuning_summary_uses_optuna_for_a_and_random_search_for_the_rest(tmp_path):
    space = {"model__C": {"type": "float", "low": 0.001, "high": 100, "log": True}}
    _write(tmp_path / "tuning_optuna" / "logistic_regression_best.json",
           {"best_params": {"model__C": 56.7}, "best_cv_score": 0.555, "n_trials": 15, "search_space": space})
    _write(tmp_path / "tuning" / "random_forest_best.json",
           {"best_params": {"model__max_depth": 33}, "best_cv_score": 0.605, "n_iter": 25})
    table = tuning_summary(tmp_path).set_index("Model")
    assert table.loc["Logistic Regression", "Method"] == "Optuna (TPE)"
    assert table.loc["Logistic Regression", "Trials"] == 15
    assert table.loc["Random Forest", "Method"] == "random search"
    assert table.loc["Random Forest", "Best settings"] == "max_depth=33"
    row = search_space(tmp_path, "logistic_regression").iloc[0]
    assert row["Setting"] == "C" and row["Range"] == "0.001 to 100" and bool(row["Log scale"])


def test_final_and_cv_metric_tables(tmp_path):
    metrics = pd.DataFrame([{"split": "test", "version": "tuned", "cutoff": "chosen", "threshold": 0.31,
                             "accuracy": 0.7, "precision": 0.5, "recall": 0.77, "f1": 0.62,
                             "roc_auc": 0.79, "pr_auc": 0.64, "tn": 1, "fp": 2, "fn": 3, "tp": 4}])
    _write(tmp_path / "final_optuna" / "xgboost" / "metrics.csv", metrics)
    table = final_metrics(tmp_path, "xgboost")
    assert list(table.columns[:3]) == ["Split", "Version", "Cutoff"] and table.iloc[0]["tp"] == 4
    cv = pd.DataFrame([{"config": c, "metric": m, "mean": 0.5, "std": 0.01}
                       for c in ("untuned", "tuned") for m in
                       ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]])
    _write(tmp_path / "final_optuna" / "xgboost" / "cv_metrics.csv", cv)
    pivot = cv_metrics(tmp_path, "xgboost")
    assert pivot.loc["pr_auc", "tuned"] == "0.500 +/- 0.010"


def test_comparison_table_has_readable_columns(tmp_path):
    _write(tmp_path / "comparison_optuna" / "model_comparison.csv",
           pd.DataFrame([{"cv_rank": 1, "model": "xgboost", "cv_pr_auc_mean": 0.62, "other": 1}]))
    table = comparison_table(tmp_path)
    assert list(table.columns) == ["Rank", "Model", "CV PR-AUC"]


def test_form_fields_follow_the_saved_metadata():
    metadata = {"feature_columns": ["Meal", "LeadTime"],
                "inputs": {"numeric": {"LeadTime": {"default": 50, "min": 0, "max": 500}},
                           "categorical": {"Meal": {"categories": ["BB", "HB", "SC"], "default": "HB"}}}}
    fields = form_fields(metadata)
    assert [f["name"] for f in fields] == ["LeadTime", "Meal"]  # numbers first
    assert fields[0] == {"name": "LeadTime", "kind": "number", "default": 50.0, "min": 0.0, "max": 500.0}
    assert fields[1]["options"] == ["BB", "HB", "SC"] and fields[1]["index"] == 1
