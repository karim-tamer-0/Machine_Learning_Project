import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from src.classification.lda import (KINDS, build_variant, compare_representations,
                                    make_reducer, n_features_into_model, representation_label)
from src.data.loader import load_config
from tests.test_pipeline import _data


def test_each_representation_has_the_right_reducer():
    assert make_reducer("original", 5, 42) is None
    assert make_reducer("pca", 5, 42).n_components == 5
    assert make_reducer("lda", 5, 42).n_components == 1
    nested = make_reducer("pca_lda", 5, 42)
    assert [name for name, _ in nested.steps] == ["pca", "lda"]
    with pytest.raises(ValueError):
        make_reducer("banana", 5, 42)


def test_labels_name_the_component_counts():
    assert [representation_label(k, 23) for k in KINDS] == [
        "original", "pca_23", "lda_1", "pca_23_lda_1"]


def test_every_variant_uses_scaled_preprocessing_and_the_reducer_slot():
    config = load_config()
    for kind in KINDS:
        pipe = build_variant(kind, 5, 42, config)
        steps = [name for name, _ in pipe.steps]
        assert steps == (["features", "prep", "model"] if kind == "original"
                         else ["features", "prep", "reducer", "model"])


def test_lda_gives_one_feature_and_pca_lda_also_gives_one():
    X, y = _data()
    config = load_config()
    assert n_features_into_model(build_variant("lda", 5, 42, config).fit(X, y), X) == 1
    assert n_features_into_model(build_variant("pca_lda", 5, 42, config).fit(X, y), X) == 1
    assert n_features_into_model(build_variant("pca", 5, 42, config).fit(X, y), X) == 5


def test_comparison_returns_one_row_per_representation():
    X, y = _data(n=2000)
    X_tr, X_va, y_tr, y_va = X.iloc[:1500], X.iloc[1500:], y.iloc[:1500], y.iloc[1500:]
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    cv_table, val_table, fitted = compare_representations(
        5, X_tr, y_tr, X_va, y_va, cv, load_config())
    labels = [representation_label(k, 5) for k in KINDS]
    assert list(cv_table["representation"]) == labels
    assert list(val_table["representation"]) == labels
    assert list(val_table["n_features_into_model"]) == list(cv_table["n_features_into_model"])
    assert (val_table["f1_at_best"] >= val_table["f1_at_0.5"] - 1e-9).all()
    assert set(fitted) == set(labels)