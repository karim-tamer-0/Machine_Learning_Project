"""Streamlit page for the classification task (Member A, Milestone 2, T13).

It shows the saved classification results and predicts IsCanceled for a new booking:
    Overview      prediction point, features, data cleaning, the selected model
    Comparison    all six models, untuned and tuned (T8)
    Tuning        search spaces and best settings, Optuna vs random search
    Final test    per-model metrics, confusion matrices, ROC and PR curves (T9), all six models
    Insights      feature importance and error analysis (T9), strict vs relaxed, PCA, LDA
    Predict       one booking (a form) or a whole new dataset (CSV / Excel upload), with any of
                  the six saved models (src/classification/live_predict.py)

Nothing is trained here: every table and figure is read from outputs/classification/, and the
prediction uses the saved artifacts, as the specification requires.

Run from the repo root:   streamlit run app/classification.py
"""
import json
from pathlib import Path

import pandas as pd

from src.data.loader import PROJECT_ROOT, load_config

# Member A's models, then Member B's, with the names shown on the page
MODELS = {"logistic_regression": "Logistic Regression", "gaussian_nb": "Gaussian Naive Bayes",
          "xgboost": "XGBoost"}
OWNER_MODELS = {"random_forest": "Random Forest", "decision_tree": "Decision Tree", "mlp": "MLP"}
# column in model_comparison.csv -> heading shown on the page
COMPARISON_COLUMNS = {"cv_rank": "Rank", "model": "Model", "owner": "Member", "config": "Config",
                      "tuning_method": "Tuning", "cv_pr_auc_mean": "CV PR-AUC", "cv_pr_auc_std": "CV std",
                      "cv_roc_auc_mean": "CV ROC-AUC", "cv_f1_mean": "CV F1 @0.5",
                      "train_f1_mean": "Train F1", "val_pr_auc": "Val PR-AUC", "val_f1": "Val F1 @0.5",
                      "fit_time_per_fold_s": "Fit s/fold", "selected": "Selected"}
METRIC_COLUMNS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]


# ----------------------------------------------------------------------------- data access
def output_root(config=None):
    """The folder where every classification result is saved (outputs/classification)."""
    config = config or load_config()
    return PROJECT_ROOT / config["classification"]["output_dir"]


def read_csv(path):
    """A saved table, or None when the step that writes it has not been run yet."""
    path = Path(path)
    return pd.read_csv(path) if path.exists() else None


def read_json(path):
    """A saved JSON file as a dict, or None when it doesn't exist yet."""
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def selection(root):
    """T8 selection: the Optuna comparison when it exists, else the random-search one."""
    chosen = read_json(root / "comparison_optuna" / "selection.json")
    if chosen is None:
        chosen = read_json(root / "comparison" / "selection.json")
    return chosen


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
        # Optuna saves the trial count as n_trials, random search as n_iter
        trials = best.get("n_trials", best.get("n_iter"))
        settings = []
        for key, value in best["best_params"].items():
            settings.append(f"{key.removeprefix('model__')}={_fmt(value)}")
        rows.append({"Model": label, "Method": method, "Trials": trials,
                     "Best CV PR-AUC": best["best_cv_score"], "Best settings": ", ".join(settings)})
    return pd.DataFrame(rows)


def search_space(root, name):
    """Search space of one model as a table (range, log scale)."""
    best = read_json(root / "tuning_optuna" / f"{name}_best.json")
    if best is None:
        best = read_json(root / "tuning" / f"{name}_best.json")
    if best is None or "search_space" not in best:
        return None
    rows = []
    for key, spec in best["search_space"].items():
        if "values" in spec:            # a list of options (Member B's MLP layer sizes)
            value_range = ", ".join(str(v) for v in spec["values"])
        else:                           # a number range
            value_range = f"{spec['low']} to {spec['high']}"
        rows.append({"Setting": key.removeprefix("model__"), "Type": spec.get("type", ""),
                     "Range": value_range,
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
    # one text cell per row, e.g. "0.620 +/- 0.008"
    table["value"] = [f"{m:.3f} +/- {s:.3f}" for m, s in zip(table["mean"], table["std"])]
    # one row per metric, one column per version (untuned, tuned)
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
            if default in categories:
                index = categories.index(default)     # position of the default in the list
            else:
                index = 0
            fields.append({"name": col, "kind": "choice", "options": categories, "index": index})
    numbers = [f for f in fields if f["kind"] == "number"]
    choices = [f for f in fields if f["kind"] == "choice"]
    return numbers + choices


NO_MODEL_MESSAGE = ("No saved classification model yet, so predictions are not available. Save the "
                    "models with `python -m src.classification.live_predict save`, then reload this "
                    "page. All the other tabs work without it.")


def load_prediction_artifacts(model_name=None):
    """(pipeline, metadata) for the Predict tab, or (None, reason).
    First choice: the six saved models (live_predict.py), the model named here or the
    selected XGBoost. Otherwise Member B's final pipeline, if it has been saved."""
    from src.classification.live_predict import SELECTED, load_model, saved_models
    names = saved_models()
    if names:
        if model_name not in names:
            model_name = SELECTED if SELECTED in names else names[0]
        return load_model(model_name), None
    from src.classification.predict import load_artifacts
    try:
        return load_artifacts(), None
    except (FileNotFoundError, KeyError):
        return None, NO_MODEL_MESSAGE


def _fmt(value):
    """Short text for a setting: 4 significant digits for decimals (0.010437 -> 0.01044)."""
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


# ----------------------------------------------------------------------------- page
def _image(st, path, caption=None):
    """Show a saved figure, or a note when it hasn't been generated yet."""
    if Path(path).exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.caption(f"Not generated yet: {Path(path).relative_to(PROJECT_ROOT)}")


def _table(st, table, missing):
    """Show a table, or the `missing` message when it hasn't been generated yet."""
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
        # melt: two score columns -> one "CV PR-AUC" column plus a "series" column naming the line
        long = trials.melt(id_vars="trial", value_vars=["cv_pr_auc_mean", "best_so_far"],
                           var_name="series", value_name="CV PR-AUC")
        # Altair is used instead of st.line_chart only so the y-axis doesn't start at 0
        # (zero=False); otherwise the small differences between trials look flat
        chart = alt.Chart(long).mark_line(point=True).encode(
            x=alt.X("trial:Q", title="trial"),
            y=alt.Y("CV PR-AUC:Q", scale=alt.Scale(zero=False)),
            color=alt.Color("series:N", title=None))
        st.altair_chart(chart, width="stretch")
    st.markdown("**Optuna vs random search**")
    _image(st, root / "tuning_optuna" / "optuna_vs_random.png")


def render_final(st, root, chosen):
    # open on the selected model (XGBoost) when there is one
    labels = {**MODELS, **OWNER_MODELS}           # all six models
    start = 0
    if chosen and chosen["selected_model"] in labels:
        start = list(labels).index(chosen["selected_model"])
    name = st.selectbox("Model", list(labels), format_func=labels.get, index=start, key="final_model")
    tuning = "Optuna" if name in MODELS else "random search"
    st.markdown("Fitted on the training set; the cutoff was chosen on the validation set; the test "
                "set was used once, after the model was selected. "
                f"Tuned settings: {tuning} (5-fold CV on the training set).")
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
    from src.classification.live_predict import MODELS, SELECTED, saved_models
    names = saved_models()
    choice = None
    if names:
        # pick one of the three saved models; the selected XGBoost is the default
        index = names.index(SELECTED) if SELECTED in names else 0
        choice = st.selectbox("Model", names, index=index,
                              format_func=lambda n: MODELS[n] + (" (selected)" if n == SELECTED else ""))
    artifacts, reason = load_prediction_artifacts(choice)
    if artifacts is None:
        st.info(reason)
        return
    from src.classification.predict import predict_booking
    pipeline, metadata = artifacts
    st.markdown(f"Model: **{metadata['model']}**, decision cutoff **{metadata['threshold']:.3f}**. "
                "Defaults are the training median (numbers) or most common value (categories).")
    st.markdown("**One booking**")
    with st.form("booking"):
        record = {}
        columns = st.columns(3)
        for i, field in enumerate(form_fields(metadata)):
            box = columns[i % 3]          # fill the three columns in turn
            if field["kind"] == "number":
                record[field["name"]] = box.number_input(
                    field["name"], min_value=field["min"], max_value=field["max"], value=field["default"])
            else:
                record[field["name"]] = box.selectbox(field["name"], field["options"], index=field["index"])
        submitted = st.form_submit_button("Predict")
    if submitted:
        try:
            result = predict_booking(record, artifacts)
        except ValueError as error:
            st.error(f"Invalid booking: {error}")
        else:
            c1, c2 = st.columns(2)
            c1.metric("Prediction", result["label"])
            c2.metric(f"Cancellation probability (cutoff {result['threshold']:.1%})",
                      f"{result['cancel_probability']:.1%}")
            st.progress(min(max(result["cancel_probability"], 0.0), 1.0))   # a bar from 0% to 100%
            for warning in result["warnings"]:
                st.warning(warning)
    if names:
        render_predict_file(st)


def render_predict_file(st):
    """A whole new dataset (CSV or Excel): predictions from all saved models, and their
    scores if the file has an IsCanceled column. Nothing is retrained."""
    from src.classification.live_predict import predict_dataframe
    st.markdown("**A new dataset** (CSV or Excel, with the same columns as the hotel data)")
    upload = st.file_uploader("Bookings file", type=["csv", "xlsx", "xls"])
    if upload is None:
        return
    try:
        df = read_upload(upload)
        predictions, table = predict_dataframe(df)
    except ValueError as error:
        st.error(str(error))
        return
    st.success(f"Predicted {len(df):,} bookings with every saved model.")
    if table is not None:
        st.markdown("Scores against the file's **IsCanceled** column (each model at its own cutoff):")
        st.dataframe(table.round(3), hide_index=True)
    st.dataframe(predictions.head(200), hide_index=True)
    st.download_button("Download all predictions (CSV)", predictions.to_csv(index=False),
                       file_name="predictions.csv", mime="text/csv")


def read_upload(upload):
    """The uploaded file -> a table. Excel by its name, CSV otherwise."""
    if upload.name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(upload)
    return pd.read_csv(upload)


def render():
    """Build the whole page: title, then one tab per section."""
    import streamlit as st

    from src.app.common import set_page_config_once

    set_page_config_once(page_title="Booking cancellation", layout="wide")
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
