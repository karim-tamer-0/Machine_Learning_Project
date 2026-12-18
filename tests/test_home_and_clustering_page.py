import json

import pandas as pd

from src.app import clustering_page as cp
from src.app import home_page as hp

KMEANS_BASELINE = """K-MEANS BASELINE
Rows: 53,055
Features used: 40
Selected K: 6
Held-out test metrics:
  Silhouette: 0.1654
  Davies-Bouldin: 1.5411
"""
KMEANS_TUNED = """K-MEANS TUNED
Rows: 53,055
Features used: 40
Selected K: 6
Selected parameters: {'init': 'random', 'n_init': 20}
Held-out test comparison:
   model  silhouette      dbi  distortion
baseline    0.165439 1.541126    1.745302
   tuned    0.168731 1.516572    1.749830
"""


def test_kmeans_summary_baseline():
    info = cp.parse_kmeans_summary(KMEANS_BASELINE)
    assert info["k"] == 6 and info["rows"] == 53055 and info["features"] == 40
    assert info["silhouette"] == 0.1654 and info["davies_bouldin"] == 1.5411


def test_kmeans_summary_tuned_uses_the_tuned_row():
    info = cp.parse_kmeans_summary(KMEANS_TUNED)
    assert info["silhouette"] == 0.168731 and info["davies_bouldin"] == 1.516572
    assert info["params"].startswith("{'init': 'random'")


def test_missing_files_give_none(tmp_path, monkeypatch):
    monkeypatch.setattr(cp, "KMEANS_DIR", tmp_path / "kmeans")
    monkeypatch.setattr(cp, "GMM_DIR", tmp_path / "gmm")
    monkeypatch.setattr(cp, "AGGLO_DIR", tmp_path / "agglomerative")
    assert cp.parse_kmeans_summary(None) is None
    assert cp.gmm_summary(tmp_path) is None
    assert cp.overview_table() is None
    assert cp.agglomerative_profile() is None
    assert cp.agglomerative_candidates() is None
    assert cp.kmeans_profile(tmp_path) is None


def test_overview_table_has_baseline_and_tuned_for_each_algorithm(tmp_path, monkeypatch):
    monkeypatch.setattr(cp, "KMEANS_DIR", tmp_path / "kmeans")
    monkeypatch.setattr(cp, "GMM_DIR", tmp_path / "gmm")
    monkeypatch.setattr(cp, "AGGLO_DIR", tmp_path / "agglomerative")
    for folder, text in (("baseline", KMEANS_BASELINE), ("tuned", KMEANS_TUNED)):
        (tmp_path / "kmeans" / folder).mkdir(parents=True)
        (tmp_path / "kmeans" / folder / "summary.txt").write_text(text, encoding="utf-8")
        (tmp_path / "gmm" / folder).mkdir(parents=True)
        pd.DataFrame([{"components": 9, "covariance": "full", "silhouette": 0.15,
                       "davies_bouldin": 1.8}]).to_csv(tmp_path / "gmm" / folder / "results_summary.csv",
                                                       index=False)
    agglo = tmp_path / "agglomerative"
    (agglo / "baseline").mkdir(parents=True)
    (agglo / "final").mkdir(parents=True)
    (agglo / "final" / "model_summary.json").write_text(json.dumps({"selected_weighting": "w"}))
    pd.DataFrame([{"weighting": "w", "k": 8, "linkage": "ward", "metric": "euclidean",
                   "silhouette": 0.12, "davies_bouldin": 2.1}]).to_csv(
        agglo / "baseline" / "baseline_metrics.csv", index=False)
    pd.DataFrame([{"k": 4, "linkage": "complete", "metric": "manhattan", "silhouette": 0.17,
                   "davies_bouldin": 2.3, "n_assigned_full": 100}]).to_csv(
        agglo / "final" / "final_metrics.csv", index=False)
    table = cp.overview_table()
    assert set(table["Algorithm"]) == {"K-Means", "GMM", "Agglomerative"}
    assert len(table) == 6
    assert set(table["Version"]) == {"Baseline", "Tuned"}


def test_headline_is_none_without_results(tmp_path, monkeypatch):
    monkeypatch.setattr(hp, "REGRESSION_SELECTION", tmp_path / "nope.json")
    monkeypatch.setattr(hp, "CLASSIFICATION_SELECTIONS", (tmp_path / "nope.json",))
    assert hp.headline("regression") is None
    assert hp.headline("classification") is None


def test_every_task_has_a_card():
    assert set(hp.TASKS) == {"regression", "classification", "clustering"}
    assert all(info["question"] and info["contents"] for info in hp.TASKS.values())
