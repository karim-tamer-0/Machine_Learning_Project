import numpy as np

from src.classification.final_evaluation import (LABELS, METRICS, format_report, plot_confusion_matrices,
                                                 plot_curves, split_rows)


def _scores(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    proba = np.clip(0.3 * y + rng.random(n) * 0.7, 0, 1)
    return y, proba


def test_split_rows_cover_untuned_tuned_and_the_chosen_cutoff():
    y, proba = _scores()
    rows = split_rows("test", y, proba * 0.9, proba, 0.31)
    assert [(r["version"], r["cutoff"]) for r in rows] == [
        ("untuned", "default 0.5"), ("tuned", "default 0.5"), ("tuned", "chosen on validation")]
    assert [r["threshold"] for r in rows] == [0.5, 0.5, 0.31]
    for r in rows:
        assert set(METRICS) <= set(r)
        assert r["tn"] + r["fp"] + r["fn"] + r["tp"] == len(y)


def test_report_contains_every_required_item_for_both_versions():
    y, proba = _scores()
    rows = split_rows("validation", y, proba, proba, 0.4) + split_rows("test", y, proba, proba, 0.4)
    stats = {m: (0.5, 0.01) for m in METRICS}
    report = format_report("XGBoost", "max_depth=8", "unscaled", stats, stats, rows, True)
    for label in LABELS.values():
        assert label in report
    assert "Cross-validation" in report and "FINAL TEST SET" in report
    assert report.count("Confusion matrix") == 2
    assert report.count("untuned @ 0.50 (default 0.5)") == 2
    assert "SELECTED MODEL" in report


def test_plots_are_written(tmp_path):
    y, proba = _scores()
    rows = split_rows("test", y, proba * 0.9, proba, 0.4)
    plot_confusion_matrices(rows, "test", tmp_path / "cm.png")
    plot_curves(y, proba * 0.9, proba, "test", tmp_path / "curves.png")
    assert (tmp_path / "cm.png").exists() and (tmp_path / "curves.png").exists()


def test_selection_is_read_from_the_matching_comparison(tmp_path):
    import json
    from src.classification.final_evaluation import DEFAULT_SELECTED, selected_model
    assert selected_model(tmp_path, "optuna") == DEFAULT_SELECTED
    (tmp_path / "comparison").mkdir()
    (tmp_path / "comparison" / "selection.json").write_text(json.dumps({"selected_model": "a"}))
    assert selected_model(tmp_path, "optuna") == "a"  # falls back to comparison/
    (tmp_path / "comparison_optuna").mkdir()
    (tmp_path / "comparison_optuna" / "selection.json").write_text(json.dumps({"selected_model": "b"}))
    assert selected_model(tmp_path, "optuna") == "b"
    assert selected_model(tmp_path, "random") == "a"
