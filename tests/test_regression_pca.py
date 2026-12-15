import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, Ridge

import src.regression.pca_regression as pca_regression


def make_splits(directory, n_train=120, n_val=40, n_features=8, seed=0):
    """Write small synthetic train/validation/test CSVs shaped like the real splits."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    def frame(n):
        X = pd.DataFrame(
            rng.normal(size=(n, n_features)),
            columns=[f"feature_{index}" for index in range(n_features)],
        )
        X["ADR"] = (
            50
            + 10 * X["feature_0"]
            - 5 * X["feature_1"]
            + 2 * X["feature_2"]
            + rng.normal(scale=1.0, size=n)
        )
        return X

    frame(n_train).to_csv(directory / "train_regression.csv", index=False)
    frame(n_val).to_csv(directory / "val_regression.csv", index=False)
    # This file must never be read by the PCA module.
    (directory / "test_regression.csv").write_text("this is not a csv the code may open\n")
    return directory


def test_pca_pipeline_contains_pca_and_model_without_second_scaling():
    pipeline = pca_regression.build_pca_pipeline(
        LinearRegression(), 0.95, random_state=42
    )
    assert list(pipeline.named_steps) == ["pca", "model"]
    assert pipeline.named_steps["pca"].n_components == 0.95

    comparison = pca_regression.build_no_pca_pipeline(LinearRegression())
    assert list(comparison.named_steps) == ["model"]


def test_pca_is_fitted_on_training_only_and_not_refit_on_validation(tmp_path):
    data = make_splits(tmp_path / "data")
    X_train, X_val, y_train, _ = pca_regression.load_regression_splits(data)
    pipeline = pca_regression.build_pca_pipeline(
        LinearRegression(), 0.90, random_state=42
    ).fit(X_train, y_train)
    components = pipeline.named_steps["pca"].components_.copy()

    pipeline.predict(X_val + 1000.0)

    np.testing.assert_allclose(
        pipeline.named_steps["pca"].components_, components
    )


def test_cross_validation_refits_pca_on_fold_training_subsets(tmp_path, monkeypatch):
    data = make_splits(tmp_path / "data")
    X_train, _, _, _ = pca_regression.load_regression_splits(data)
    fit_sizes = []

    class RecordingPCA(pca_regression.PCA):
        def fit_transform(self, X, y=None):
            fit_sizes.append(len(X))
            return super().fit_transform(X, y)

    monkeypatch.setattr(pca_regression, "PCA", RecordingPCA)
    pca_regression.run_pca_experiment(
        estimator=LinearRegression(),
        model_name="linear_regression",
        data_dir=data,
        output_dir=tmp_path / "out",
        variance_targets=(0.80,),
        component_counts=(),
        cv_folds=3,
    )

    assert fit_sizes
    assert min(fit_sizes) < len(X_train)
    assert max(fit_sizes) == len(X_train)
    assert all(size <= len(X_train) for size in fit_sizes)


def test_explained_variance_table_shape_and_monotonic_cumulative(tmp_path):
    data = make_splits(tmp_path / "data")
    X_train, _, _, _ = pca_regression.load_regression_splits(data)
    pipeline = pca_regression.build_projection_pipeline(random_state=42).fit(X_train)
    explained = pca_regression.explained_variance_table(pipeline)

    assert len(explained) == X_train.shape[1]
    assert list(explained.columns) == [
        "component",
        "eigenvalue",
        "explained_variance_ratio",
        "cumulative_variance_ratio",
    ]
    assert explained["cumulative_variance_ratio"].is_monotonic_increasing
    assert explained["cumulative_variance_ratio"].iloc[-1] == pytest.approx(1.0)


def test_component_count_selection_matches_each_variance_target(tmp_path):
    data = make_splits(tmp_path / "data")
    X_train, _, _, _ = pca_regression.load_regression_splits(data)
    explained = pca_regression.explained_variance_table(
        pca_regression.build_projection_pipeline(random_state=42).fit(X_train)
    )
    targets = (0.80, 0.90, 0.95)
    table = pca_regression.run_pca_experiment(
        estimator=LinearRegression(),
        model_name="linear_regression",
        data_dir=data,
        output_dir=tmp_path / "out",
        variance_targets=targets,
        component_counts=(),
        cv_folds=3,
    )

    counts = []
    for target in targets:
        row = table[table["representation"] == f"PCA {int(round(target * 100))}% variance"].iloc[0]
        expected = pca_regression.minimum_components_for(explained, target)
        assert row["n_components"] == expected
        assert row["cumulative_explained_variance"] >= target - 1e-9
        assert row["n_components"] <= X_train.shape[1]
        counts.append(row["n_components"])
    assert counts == sorted(counts)


def test_different_estimator_is_supported_and_named_in_outputs(tmp_path):
    data = make_splits(tmp_path / "data")
    out = tmp_path / "out"
    table = pca_regression.run_pca_experiment(
        estimator=Ridge(alpha=1.0),
        model_name="ridge",
        data_dir=data,
        output_dir=out,
        variance_targets=(0.95,),
        component_counts=(2,),
        cv_folds=3,
    )

    assert len(table) == 3
    assert set(table["model"]) == {"ridge"}
    assert (out / "ridge_pca_model_comparison.csv").exists()
    assert not (out / "linear_regression_pca_model_comparison.csv").exists()


def test_run_pca_experiment_writes_all_tables_and_figures(tmp_path):
    data = make_splits(tmp_path / "data")
    out = tmp_path / "out"
    table = pca_regression.run_pca_experiment(
        estimator=LinearRegression(),
        model_name="linear_regression",
        data_dir=data,
        output_dir=out,
        variance_targets=(0.80, 0.95),
        component_counts=(2, 3),
        cv_folds=3,
    )

    assert len(table) == 5  # no PCA + 2 variance targets + 2 fixed component runs
    expected = [
        "linear_regression_pca_explained_variance.csv",
        "linear_regression_pca_explained_variance.png",
        "linear_regression_pca_component_loadings.csv",
        "linear_regression_pca_top_loadings.csv",
        "linear_regression_pca_validation_projections.csv",
        "linear_regression_pca_adr_quartile_summary.csv",
        "linear_regression_pca_model_comparison.csv",
        "linear_regression_pca_loadings_pc1_pc2.png",
        "linear_regression_pca_2d_adr.png",
        "linear_regression_pca_3d_adr.png",
        "linear_regression_pca_2d_adr_quartiles.png",
    ]
    for name in expected:
        assert (out / name).exists(), name

    explained = pd.read_csv(out / "linear_regression_pca_explained_variance.csv")
    assert len(explained) == 8
    assert explained["cumulative_variance_ratio"].is_monotonic_increasing
