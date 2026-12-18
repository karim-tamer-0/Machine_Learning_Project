"""Tests for the clustering page: it only reads saved results, so these check the readers."""
import pandas as pd

from src.app import clustering_page as page


def test_comparison_table_has_three_algorithms_baseline_and_tuned():
    table = page.comparison_table()
    assert table is not None
    assert set(table["Algorithm"]) == {"Agglomerative", "K-Means", "GMM"}
    for _, group in table.groupby("Algorithm"):
        assert set(group["Version"]) == {"Baseline", "Tuned"}


def test_cluster_descriptions_cover_every_cluster():
    profiles = page.read_csv(page.AGG / "final" / "cluster_profiles.csv")
    descriptions = page.cluster_descriptions(profiles)
    assert len(descriptions) == (profiles["row_type"] == "cluster").sum()
    assert all("of bookings" in text for _, text in descriptions)


def test_missing_file_returns_none(tmp_path):
    assert page.read_csv(tmp_path / "nope.csv") is None
    assert page.read_json(tmp_path / "nope.json") is None


def test_page_renders_without_errors():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(page.PROJECT_ROOT / "app" / "clustering.py"), default_timeout=60).run()
    assert not app.exception
    assert len(app.tabs) == 6
