import pandas as pd

from src.classification.comparison import OWNERS, describe_params, select_model


def _table(rows):
    return pd.DataFrame(rows, columns=["model", "config", "cv_pr_auc_mean", "cv_pr_auc_std",
                                       "val_pr_auc", "fit_time_per_fold_s"])


def test_highest_cv_pr_auc_wins_when_nothing_is_tied():
    table = _table([("a", "tuned", 0.60, 0.005, 0.60, 1.0),
                    ("b", "tuned", 0.55, 0.005, 0.70, 0.1)])
    selected, ranked = select_model(table)
    assert selected["model"] == "a"
    assert list(ranked["cv_rank"]) == [1, 2]
    assert ranked["selected"].sum() == 1


def test_tie_within_one_std_goes_to_validation_pr_auc():
    table = _table([("a", "tuned", 0.612, 0.007, 0.630, 1.0),
                    ("b", "tuned", 0.607, 0.005, 0.640, 2.0),
                    ("c", "tuned", 0.590, 0.006, 0.700, 0.1)])
    selected, ranked = select_model(table)
    assert selected["model"] == "b"
    assert set(ranked.loc[ranked["tied_with_best"], "model"]) == {"a", "b"}


def test_full_tie_goes_to_the_faster_model():
    table = _table([("a", "tuned", 0.60, 0.01, 0.62, 3.0),
                    ("b", "baseline", 0.60, 0.01, 0.62, 1.0)])
    selected, _ = select_model(table)
    assert selected["model"] == "b"


def test_describe_params_is_readable():
    assert describe_params({}) == "library defaults"
    text = describe_params({"model__max_depth": 8, "model__learning_rate": 0.0347664915})
    assert text == "max_depth=8, learning_rate=0.03477"


def test_every_model_has_an_owner():
    from src.classification.baseline import baseline_models
    assert set(baseline_models(42)) == set(OWNERS)
