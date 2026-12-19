"""Landing page of the project app: the user picks a task and is sent to its page.

    Regression       predict the ADR (average daily rate) of a booking
    Classification   predict whether a booking will be canceled
    Clustering       discover booking segments

Each task page is the existing page of that task (src/app/regression_page.py,
src/app/classification_page.py, src/app/clustering_page.py). This file only builds the
home page and the navigation between them; app/home.py is the entry point.

Run from the repo root:   streamlit run app/home.py
"""
import json
from pathlib import Path

from src.data.loader import PROJECT_ROOT

REGRESSION_SELECTION = PROJECT_ROOT / "outputs" / "regression" / "Milestone 2" / "comparison" / "selection.json"
# Checked in order: use the Optuna comparison selection when present, otherwise the original one.
CLASSIFICATION_SELECTIONS = (
    PROJECT_ROOT / "outputs" / "classification" / "comparison_optuna" / "selection.json",
    PROJECT_ROOT / "outputs" / "classification" / "comparison" / "selection.json",
)

# One entry per task: id (also the URL path), title, icon, question it answers, what the page holds
TASKS = {
    "regression": {
        "title": "Regression", "icon": ":material/trending_up:", "target": "ADR",
        "question": "What nightly rate will this booking pay?",
        "contents": ["Dataset and cleaning summary", "Model comparison and tuning results",
                     "Train or load saved artifacts", "Predict the ADR of a new booking"],
    },
    "classification": {
        "title": "Classification", "icon": ":material/event_busy:", "target": "IsCanceled",
        "question": "Will this booking be canceled?",
        "contents": ["Six models, untuned and tuned", "Final test results, PCA and LDA",
                     "Leakage-aware feature choice", "Predict one booking or a whole file"],
    },
    "clustering": {
        "title": "Clustering", "icon": ":material/hub:", "target": "no target (unsupervised)",
        "question": "Which kinds of bookings does the hotel receive?",
        "contents": ["K-Means, GMM and Agglomerative", "Baseline vs tuned for each algorithm",
                     "Dendrogram and PCA cluster plots", "Cluster profiles in plain booking terms"],
    },
}


def _read_json(path):
    """A saved JSON file as a dict, or None when it is missing or unreadable."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def headline(task):
    """One short line with the selected model and its main score, read from the saved results.

    Returns None when the results are not there, so the home page never fails on a missing file.
    """
    if task == "regression":
        chosen = _read_json(REGRESSION_SELECTION)
        if chosen and "final_test_metrics" in chosen:
            test = chosen["final_test_metrics"]
            return (f"Selected: {chosen['selected_model']} ({chosen['config']}), "
                    f"test RMSE {test['RMSE']:.2f}, R² {test['R2']:.3f}")
    elif task == "classification":
        for path in CLASSIFICATION_SELECTIONS:
            chosen = _read_json(path)
            if chosen:
                return (f"Selected: {chosen['selected_model']} ({chosen['config']}), "
                        f"CV PR-AUC {chosen['cv_pr_auc_mean']:.3f}")
    elif task == "clustering":
        try:
            from src.app.clustering_page import comparison_table

            table = comparison_table()
            if table is not None and table["Silhouette"].notna().any():
                # Landing-page summary only: this table mixes algorithms and baseline/tuned
                # versions (which can use different feature spaces or metrics), so the highest
                # silhouette is not a formal like-for-like cross-algorithm ranking.
                best = table.sort_values("Silhouette", ascending=False).iloc[0]
                return (f"{table['Algorithm'].nunique()} algorithms, best silhouette "
                        f"{best['Silhouette']:.3f} ({best['Algorithm']}, {best['Version'].lower()})")
        except Exception:  # noqa: BLE001  (a missing or changed result file must not break the home page)
            return None


# ----------------------------------------------------------------------------- pages
# Populated once by build_navigation(); _back_link and card buttons rely on these IDs existing.
_PAGES = {}  # task id -> st.Page, filled by build_navigation() so pages can link to each other


def _back_link(st):
    """A link at the top of every task page that returns to the task selection."""
    st.page_link(_PAGES["home"], label="Back to task selection", icon=":material/arrow_back:")


def _run_task(task, module_name):
    """Show the back link, then the task's own page; a broken page never takes the app down."""
    import importlib

    import streamlit as st

    _back_link(st)
    # Import the task page lazily inside the try below so an import error can be shown
    # on screen without taking down the rest of the app.
    try:
        page = importlib.import_module(module_name)
    except Exception as error:  # noqa: BLE001  (show any import problem on screen)
        st.error(f"The {TASKS[task]['title'].lower()} page could not be loaded: {error}")
        st.stop()
    page.render()


def home():
    """The page the user sees first: three cards, one per task."""
    import streamlit as st

    st.title("City Hotel booking demand")
    st.markdown(
        "**CSE382 end-to-end machine learning project.** The City Hotel (H2) dataset holds 79,330 "
        "bookings. Choose a task to explore its results and try its model.")
    columns = st.columns(len(TASKS))
    for column, (task, info) in zip(columns, TASKS.items()):
        with column, st.container(border=True):
            st.subheader(f"{info['icon']} {info['title']}")
            st.markdown(f"*{info['question']}*")
            st.caption(f"Target: {info['target']}")
            st.markdown("\n".join(f"- {line}" for line in info["contents"]))
            line = headline(task)
            if line:
                st.info(line)
            if st.button(f"Open {info['title'].lower()}", key=f"open_{task}", type="primary",
                         width="stretch"):
                st.switch_page(_PAGES[task])
    st.caption("Everything shown here is read from the saved results in outputs/ and the saved models in "
               "artifacts/; opening a page does not retrain anything.")


def regression():
    _run_task("regression", "src.app.regression_page")


def classification():
    _run_task("classification", "src.app.classification_page")


def clustering():
    _run_task("clustering", "src.app.clustering_page")


def build_navigation():
    """Create the pages and the (hidden) navigation; the home page is the default one."""
    import streamlit as st

    _PAGES["home"] = st.Page(home, title="Home", icon=":material/home:", url_path="home", default=True)
    for task, function in (("regression", regression), ("classification", classification),
                           ("clustering", clustering)):
        info = TASKS[task]
        _PAGES[task] = st.Page(function, title=info["title"], icon=info["icon"], url_path=task)
    # position="hidden": no sidebar menu, so the cards on the home page are the way in
    return st.navigation(list(_PAGES.values()), position="hidden")
