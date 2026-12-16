"""Streamlit page for the classification task (Member A, Milestone 2, T13).

It shows the saved classification results and predicts IsCanceled for a new booking:
    Overview      prediction point, features, data cleaning, the selected model
    Comparison    all six models, untuned and tuned (T8)
    Tuning        search spaces and best settings, Optuna vs random search
    Final test    per-model metrics, confusion matrices, ROC and PR curves (T9)
    Insights      feature importance and error analysis (T9), strict vs relaxed, PCA, LDA
    Predict       a booking form that uses Member B's saved pipeline (src/classification/predict.py)

Nothing is trained here: every table and figure is read from outputs/classification/, and the
prediction uses the saved artifacts, as the specification requires.

Run from the repo root:   streamlit run app/classification.py
"""
import json
from pathlib import Path

import pandas as pd

from src.data.loader import PROJECT_ROOT, load_config

MODELS = {"logistic_regression": "Logistic Regression", "gaussian_nb": "Gaussian Naive Bayes",
          "xgboost": "XGBoost"}
OWNER_MODELS = {"random_forest": "Random Forest", "decision_tree": "Decision Tree", "mlp": "MLP"}
COMPARISON_COLUMNS = {"cv_rank": "Rank", "model": "Model", "owner": "Member", "config": "Config",
                      "tuning_method": "Tuning", "cv_pr_auc_mean": "CV PR-AUC", "cv_pr_auc_std": "CV std",
                      "cv_roc_auc_mean": "CV ROC-AUC", "cv_f1_mean": "CV F1 @0.5",
                      "train_f1_mean": "Train F1", "val_pr_auc": "Val PR-AUC", "val_f1": "Val F1 @0.5",
                      "fit_time_per_fold_s": "Fit s/fold", "selected": "Selected"}
METRIC_COLUMNS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]


# ----------------------------------------------------------------------------- data access
def output_root(config=None):
    config = config or load_config()
    return PROJECT_ROOT / config["classification"]["output_dir"]


def read_csv(path):
    """A saved table, or None when the step that writes it has not been run yet."""
    path = Path(path)
    return pd.read_csv(path) if path.exists() else None


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def selection(root):
    """T8 selection: the Optuna comparison when it exists, else the random-search one."""
    return read_json(root / "comparison_optuna" / "selection.json") or read_json(
        root / "comparison" / "selection.json")


def comparison_table(root):
    """T8 table with readable column names, best first."""
    table = read_csv(root / "comparison_optuna" / "model_comparison.csv")
    if table is None:
        table = read_csv(root / "comparison" / "model_comparison.csv")
    if table is None:
        return None
    keep = [c for c in COMPARISON_COLUMNS if c in table]
    return table[keep].rename(columns=COMPARISON_COLUMNS)


def tuning_summary(root):
    """One row per model: method, trials, best CV PR-AUC and best settings.
    Member A's models come from tuning_optuna/, the other models from tuning/."""
    rows = []
    for name, label in {**MODELS, **OWNER_MODELS}.items():
        best = read_json(root / "tuning_optuna" / f"{name}_best.json")
        method = "Optuna (TPE)"
        if best is None:
            best, method = read_json(root / "tuning" / f"{name}_best.json"), "random search"
        if best is None:
            continue
        trials = best.get("n_trials", best.get("n_iter"))
        rows.append({"Model": label, "Method": method, "Trials": trials,
                     "Best CV PR-AUC": best["best_cv_score"],
                     "Best settings": ", ".join(f"{k.removeprefix('model__')}={_fmt(v)}"
                                                for k, v in best["best_params"].items())})
    return pd.DataFrame(rows)


def search_space(root, name):
    """Search space of one model as a table (range, log scale)."""
    best = read_json(root / "tuning_optuna" / f"{name}_best.json") or read_json(
        root / "tuning" / f"{name}_best.json")
    if best is None or "search_space" not in best:
        return None
    rows = []
    for key, spec in best["search_space"].items():
        values = spec.get("values")
        rows.append({"Setting": key.removeprefix("model__"), "Type": spec.get("type", ""),
                     "Range": ", ".join(map(str, values)) if values else f"{spec['low']} to {spec['high']}",
                     "Log scale": bool(spec.get("log", False)),
                     "Best": _fmt(best["best_params"].get(key))})
    return pd.DataFrame(rows)


def final_metrics(root, name):
    """T9 metrics of one model: validation and test, untuned and tuned, at each cutoff."""
    table = read_csv(root / "final_optuna" / name / "metrics.csv")
    if table is None:
        return None
    table = table.rename(columns={"split": "Split", "version": "Version", "threshold": "Cutoff"})
    return table[["Split", "Version", "Cutoff", *METRIC_COLUMNS, "tn", "fp", "fn", "tp"]]


def cv_metrics(root, name):
    """Mean +/- std of every metric over the 5 CV folds, untuned vs tuned."""
    table = read_csv(root / "final_optuna" / name / "cv_metrics.csv")
    if table is None:
        return None
    table["value"] = table.apply(lambda r: f"{r['mean']:.3f} +/- {r['std']:.3f}", axis=1)
    table = table.pivot(index="metric", columns="config", values="value").reindex(METRIC_COLUMNS)
    return table[[c for c in ("untuned", "tuned") if c in table]]


def form_fields(metadata):
    """Booking form layout from the saved metadata: one entry per input column with its
    widget kind, default and allowed values. Numbers first, then categories."""
    fields = []
    for col in metadata["feature_columns"]:
        if col in metadata["inputs"]["numeric"]:
            info = metadata["inputs"]["numeric"][col]
            fields.append({"name": col, "kind": "number", "default": float(info["default"]),
                           "min": float(info.get("min", 0)), "max": float(info.get("max", 1e6))})
        else:
            info = metadata["inputs"]["categorical"][col]
            categories = list(info["categories"])
            default = str(info["default"])
            fields.append({"name": col, "kind": "choice", "options": categories,
                           "index": categories.index(default) if default in categories else 0})
    return sorted(fields, key=lambda f: f["kind"] != "number")


def load_prediction_artifacts():
    """(pipeline, metadata) saved by Member B's final-model step, or (None, reason)."""
    from src.classification.predict import load_artifacts
    try:
        return load_artifacts(), None
    except (FileNotFoundError, KeyError):
        return None, ("The final classification model has not been saved yet, so predictions are not "
                      "available. Once the saved pipeline is in artifacts/classification/, reload this page. "
                      "All the other tabs work without it.")


def _fmt(value):
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


# ----------------------------------------------------------------------------- page
def _image(st, path, caption=None):
    if Path(path).exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.caption(f"Not generated yet: {Path(path).relative_to(PROJECT_ROOT)}")


def _table(st, table, missing):
    if table is None:
        st.info(missing)
    else:
        st.dataframe(table, width="stretch", hide_index=True)


def render_overview(st, root, config):
    chosen = selection(root)
    st.subheader("Task")
    st.markdown(
        "Predict **IsCanceled** for a City Hotel (H2) booking. The prediction is made **when the "
        "booking is created**, so only fields known at that moment are used (the *strict* list). "
        "Fields that change later or record the outcome (ReservationStatus, AssignedRoomType, "
        "BookingChanges, DaysInWaitingList, ...) are never used.")
    if chosen:
        st.subheader("Selected model")
        cols = st.columns(4)
        cols[0].metric("Model", MODELS.get(chosen["selected_model"], chosen["selected_model"]))
        cols[1].metric(f"CV PR-AUC (+/- {chosen['cv_pr_auc_std']:.3f})", f"{chosen['cv_pr_auc_mean']:.3f}")
        cols[2].metric("Validation PR-AUC", f"{chosen['val_pr_auc']:.3f}")
        cols[3].metric("Decision cutoff", f"{chosen['threshold']:.3f}")
        st.caption("Selection rule: " + chosen["criterion"])
        st.caption("Cutoff rule: " + chosen["threshold_rule"])
    strict = config["classification"]["features"]["strict"]
    st.subheader("Input features (strict)")
    c1, c2 = st.columns(2)
    c1.markdown("**Numeric**\n\n" + "\n".join(f"- {c}" for c in strict["numeric"]))
    c2.markdown("**Categorical**\n\n" + "\n".join(f"- {c}" for c in strict["categorical"]))
    st.caption("Added by the pipeline: total_nights, total_guests, has_company.")
    st.subheader("Data cleaning")
    _table(st, read_csv(root / "cleaning_report.csv"), "Run the cleaning step to see this table.")
    st.caption("Split: 70% train / 20% validation / 10% test, stratified, seed 42. "
               "5-fold stratified CV on the training set.")


def render_comparison(st, root):
    st.markdown("Six models, untuned and tuned, under the same protocol (strict features, "
                "same split, same 5-fold CV). The test set is not used here.")
    _table(st, comparison_table(root), "Run `python -m src.classification.comparison --tuning optuna`.")
    folder = "comparison_optuna" if (root / "comparison_optuna").exists() else "comparison"
    _image(st, root / folder / "model_comparison.png")


def render_tuning(st, root):
    st.markdown("Member A's models were tuned with **Optuna** (TPE sampler, seed 42); the others "
                "with **random search**. Every trial is scored by 5-fold CV PR-AUC on the training set.")
    _table(st, tuning_summary(root), "No tuning results found.")
    labels = {**MODELS, **OWNER_MODELS}
    name = st.selectbox("Search space of", list(labels), format_func=labels.get, key="tuning_model")
    _table(st, search_space(root, name), "No search space saved for this model.")
    trials = read_csv(root / "tuning_optuna" / f"{name}_trials.csv")
    if trials is not None:
        import altair as alt
        st.markdown("**Optuna trials**: CV PR-AUC of each trial and the best so far")
        long = trials.melt(id_vars="trial", value_vars=["cv_pr_auc_mean", "best_so_far"],
                           var_name="series", value_name="CV PR-AUC")
        chart = alt.Chart(long).mark_line(point=True).encode(
            x=alt.X("trial:Q", title="trial"),
            y=alt.Y("CV PR-AUC:Q", scale=alt.Scale(zero=False)),
            color=alt.Color("series:N", title=None))
        st.altair_chart(chart, width="stretch")
    st.markdown("**Optuna vs random search**")
    _image(st, root / "tuning_optuna" / "optuna_vs_random.png")


def render_final(st, root, chosen):
    name = st.selectbox("Model", list(MODELS), format_func=MODELS.get,
                        index=list(MODELS).index(chosen["selected_model"]) if chosen
                        and chosen["selected_model"] in MODELS else 0, key="final_model")
    st.markdown("Fitted on the training set; the cutoff was chosen on the validation set; the test "
                "set was used once, after the model was selected.")
    st.markdown("**Validation and test**")
    _table(st, final_metrics(root, name), "Run `python -m src.classification.final_evaluation --tuning optuna`.")
    st.markdown("**Cross-validation (5 folds, cutoff 0.5)**")
    cv = cv_metrics(root, name)
    if cv is not None:
        st.dataframe(cv, width="stretch")
    _image(st, root / "final_optuna" / name / "confusion_matrix_test.png")
    _image(st, root / "final_optuna" / name / "roc_pr_curves_test.png")


def render_insights(st, root):
    folder = root / "error_analysis"
    st.markdown("**Feature importance** (selected XGBoost)")
    _image(st, folder / "feature_importance.png")
    st.markdown("**Where the model makes mistakes** (test set, at the chosen cutoff)")
    c1, c2 = st.columns(2)
    with c1:
        _image(st, folder / "error_by_segment.png")
    with c2:
        _image(st, folder / "probability_distribution_test.png")
    with st.expander("Error table by segment"):
        _table(st, read_csv(folder / "error_by_segment.csv"), "Run `python -m src.classification.error_analysis`.")
    st.markdown("**Strict vs relaxed features**: how much the borderline columns would inflate the score")
    _image(st, root / "feature_sets" / "strict_vs_relaxed.png")
    st.markdown("**PCA**")
    c1, c2 = st.columns(2)
    with c1:
        _image(st, root / "pca" / "explained_variance.png")
    with c2:
        _image(st, root / "pca" / "pca_comparison.png")
    st.markdown("**LDA**")
    _image(st, root / "lda" / "representation_comparison.png")


def render_predict(st):
    artifacts, reason = load_prediction_artifacts()
    if artifacts is None:
        st.info(reason)
        return
    from src.classification.predict import predict_booking
    pipeline, metadata = artifacts
    st.markdown(f"Model: **{metadata['model']}**, decision cutoff **{metadata['threshold']:.3f}**. "
                "Defaults are the training median (numbers) or most common value (categories).")
    with st.form("booking"):
        record = {}
        columns = st.columns(3)
        for i, field in enumerate(form_fields(metadata)):
            box = columns[i % 3]
            if field["kind"] == "number":
                record[field["name"]] = box.number_input(
                    field["name"], min_value=field["min"], max_value=field["max"], value=field["default"])
            else:
                record[field["name"]] = box.selectbox(field["name"], field["options"], index=field["index"])
        submitted = st.form_submit_button("Predict")
    if not submitted:
        return
    try:
        result = predict_booking(record, artifacts)
    except ValueError as error:
        st.error(f"Invalid booking: {error}")
        return
    c1, c2 = st.columns(2)
    c1.metric("Prediction", result["label"])
    c2.metric(f"Cancellation probability (cutoff {result['threshold']:.1%})",
              f"{result['cancel_probability']:.1%}")
    st.progress(min(max(result["cancel_probability"], 0.0), 1.0))
    for warning in result["warnings"]:
        st.warning(warning)


def render():
    import streamlit as st

    st.set_page_config(page_title="Booking cancellation", layout="wide")
    config = load_config()
    root = output_root(config)
    chosen = selection(root)
    st.title("Will this booking be canceled?")
    st.caption("City Hotel (H2) classification: IsCanceled, predicted when the booking is created")
    tabs = st.tabs(["Overview", "Model comparison", "Tuning", "Final test", "Insights", "Predict"])
    with tabs[0]:
        render_overview(st, root, config)
    with tabs[1]:
        render_comparison(st, root)
    with tabs[2]:
        render_tuning(st, root)
    with tabs[3]:
        render_final(st, root, chosen)
    with tabs[4]:
        render_insights(st, root)
    with tabs[5]:
        render_predict(st)
