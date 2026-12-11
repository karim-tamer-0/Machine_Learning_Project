import json

import numpy as np
import pandas as pd
import pytest

import src.regression.random_forest_pca as rfpca
from tests.test_regression_random_forest import make_splits

SMALL_PARAMS = {"n_estimators": 8, "max_depth": 4, "min_samples_leaf": 2}


def test_pipeline_without_pca_has_only_the_forest():
    pipeline = rfpca.build_pipeline(SMALL_PARAMS, None)
    assert list(pipeline.named_steps) == ["model"]
    assert pipeline.named_steps["model"].max_depth == 4


def test_pipeline_with_pca_scales_then_projects_then_fits():
    pipeline = rfpca.build_pipeline(SMALL_PARAMS, 0.95)
    assert list(pipeline.named_steps) == ["variance", "scaler", "pca", "model"]
    assert pipeline.named_steps["pca"].n_components == 0.95


def test_load_tuned_params_reads_the_tuning_json(tmp_path):
    (tmp_path / "random_forest_tuning_best.json").write_text(json.dumps({"best_params": SMALL_PARAMS}))
    assert rfpca.load_tuned_params(tmp_path) == SMALL_PARAMS


def test_load_tuned_params_explains_how_to_create_missing_file(tmp_path):
    with pytest.raises(SystemExit, match="tune"):
        rfpca.load_tuned_params(tmp_path)


def test_comparison_covers_both_configs_and_all_representations(tmp_path):
    data = make_splits(tmp_path / "data")
    out = tmp_path / "out"
    table = rfpca.run_pca_comparison(
        variance_targets=(0.80, 0.95), tuned_params=SMALL_PARAMS, data_dir=data, output_dir=out
    )
    assert len(table) == 6  # 2 configs x (original + 2 PCA targets)
    assert set(table["config"]) == {"baseline (untuned)", "tuned"}
    assert (out / "random_forest_pca_comparison.csv").exists()
    assert (out / "random_forest_pca_comparison.png").exists()

    original = table[table["representation"] == "original features"]
    assert (original["n_components"] == 4).all()
    assert (original["val_R2_change_vs_original"] == 0).all()

    for _, group in table[table["representation"] != "original features"].groupby("config"):
        ordered = group.sort_values("retained_variance")
        assert ordered["n_components"].is_monotonic_increasing
        assert (group["retained_variance"] >= 0.80).all()
        assert (group["n_components"] <= 4).all()


def test_pca_is_fitted_on_training_data_only(tmp_path):
    """Changing the validation rows must not change the fitted PCA."""
    data = make_splits(tmp_path / "data")
    X_train, X_val, y_train, _ = rfpca.load_regression_splits(data)
    first = rfpca.build_pipeline(SMALL_PARAMS, 0.9).fit(X_train, y_train)
    shifted_val = X_val + 1000.0
    first.predict(shifted_val)  # transform only; must not refit anything
    second = rfpca.build_pipeline(SMALL_PARAMS, 0.9).fit(X_train, y_train)
    np.testing.assert_allclose(
        first.named_steps["pca"].components_, second.named_steps["pca"].components_
    )


def test_plot_title_uses_actual_feature_count(tmp_path, monkeypatch):
    """Plot suptitle must report X_train.shape[1], not a hard-coded feature count."""
    data = make_splits(tmp_path / "data")
    out = tmp_path / "out"
    titles = []
    real_suptitle = rfpca.plt.Figure.suptitle

    def capture_suptitle(self, t, *args, **kwargs):
        titles.append(t)
        return real_suptitle(self, t, *args, **kwargs)

    monkeypatch.setattr(rfpca.plt.Figure, "suptitle", capture_suptitle)
    rfpca.run_pca_comparison(
        variance_targets=(0.80,), tuned_params=SMALL_PARAMS, data_dir=data, output_dir=out
    )
    assert any("original 4 features" in title for title in titles)

