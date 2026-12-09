import json

import joblib
import numpy as np
import pandas as pd
import pytest

import src.regression.linear_tuning as tuning

SMALL_SPACES = {
    "ridge": {"model__alpha": [0.1, 1.0, 10.0]},
    "lasso": {"model__alpha": [0.01, 0.1]},
    "elasticnet": {"model__alpha": [0.01, 0.1], "model__l1_ratio": [0.5, 0.9]},
}


def make_splits(path, n_train=300, n_val=80, seed=0):
    """Write tiny train/val CSVs (no test file) with an ADR column and a constant column."""
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    def frame(n):
        X = pd.DataFrame(rng.normal(size=(n, 5)), columns=list("abcde"))
        X["constant"] = 0.0
        X["ADR"] = 100 + 20 * X["a"] - 10 * X["b"] + rng.normal(scale=5, size=n)
        return X

    frame(n_train).to_csv(path / "train_regression.csv", index=False)
    frame(n_val).to_csv(path / "val_regression.csv", index=False)
    return path


def test_search_spaces_are_documented_for_every_model():
    assert set(tuning.MODEL_NAMES) == set(tuning.SEARCH_SPACE)
    for name in tuning.MODEL_NAMES:
        described = tuning.describe_search_space(name)
        assert described["model__alpha"]["type"] == "grid"
        assert min(described["model__alpha"]["values"]) > 0
    assert "model__l1_ratio" in tuning.describe_search_space("elasticnet")


def test_build_pipeline_has_variance_step_and_rejects_unknown_model():
    pipe = tuning.build_pipeline("ridge", alpha=2.0)
    assert [name for name, _ in pipe.steps] == ["variance", "model"]
    assert pipe.named_steps["model"].alpha == 2.0
    with pytest.raises(SystemExit):
        tuning.build_pipeline("svr")


@pytest.mark.parametrize("model_name", tuning.MODEL_NAMES)
def test_run_tuning_writes_outputs_and_never_reads_the_test_split(tmp_path, monkeypatch, model_name):
    data = make_splits(tmp_path / "data")
    real_read_csv = pd.read_csv

    def guarded_read_csv(path, *args, **kwargs):
        if "test_regression" in str(path):
            raise AssertionError("Tuning must not read the test split")
        return real_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guarded_read_csv)
    out, art = tmp_path / "out", tmp_path / "art"
    comparison = tuning.run_tuning(
        model_name, data_dir=data, output_dir=out, artifact_dir=art, space=SMALL_SPACES[model_name]
    )
    for name in (
        f"{model_name}_tuning_cv_results.csv",
        f"{model_name}_tuning_best.json",
        f"{model_name}_baseline_vs_tuned.csv",
        f"{model_name}_tuned_coefficients.csv",
    ):
        assert (out / name).exists(), name
    assert (art / f"regression_{model_name}_tuned.joblib").exists()

    best = json.loads((out / f"{model_name}_tuning_best.json").read_text())
    assert best["optimisation_metric"] == "RMSE"
    assert best["cv_folds"] == 5
    assert set(best["best_params"]) == set(SMALL_SPACES[model_name])
    assert list(comparison["config"]) == ["baseline (untuned OLS)", f"tuned {model_name}"]
    assert (comparison["val_RMSE"] > 0).all()
    assert comparison["cv_RMSE_mean"].notna().all()  # baseline row gets CV metrics even with no earlier output file
    assert comparison["cv_RMSE_std"].notna().all()
    cv_results = pd.read_csv(out / f"{model_name}_tuning_cv_results.csv")
    assert cv_results["rank_test_RMSE"].iloc[0] == 1
    assert (cv_results["mean_test_RMSE"] > 0).all()


@pytest.mark.parametrize("model_name", tuning.MODEL_NAMES)
def test_tuned_artifact_predicts_and_uses_saved_params(tmp_path, model_name):
    data = make_splits(tmp_path / "data")
    tuning.run_tuning(
        model_name, data_dir=data, output_dir=tmp_path / "out",
        artifact_dir=tmp_path / "art", space=SMALL_SPACES[model_name],
    )
    model = joblib.load(tmp_path / "art" / f"regression_{model_name}_tuned.joblib")
    best = json.loads((tmp_path / "out" / f"{model_name}_tuning_best.json").read_text())["best_params"]
    saved = {f"model__{k}": v for k, v in model.named_steps["model"].get_params().items()}
    assert {k: saved[k] for k in best} == best
    X = pd.read_csv(data / "val_regression.csv").drop(columns="ADR")
    assert np.isfinite(model.predict(X)).all()
    assert model.predict(X).shape == (len(X),)


def test_unknown_model_name_is_rejected(tmp_path):
    with pytest.raises(SystemExit):
        tuning.run_tuning("svr", data_dir=tmp_path)
