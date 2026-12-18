"""Streamlit page for Task C: clustering (K-Means, GMM, Agglomerative).

It shows the saved clustering results; nothing is trained here:
    Overview         every algorithm, baseline vs tuned, in one table
    K-Means          K selection, Optuna tuning, cluster sizes, PCA plots
    GMM              component search, multi-objective tuning, PCA plots
    Agglomerative    grid search, dendrogram, PCA plot, final model
    Cluster profiles what the clusters look like (booking characteristics)
    Method & leakage which features were used and why, and how to regenerate everything

Run from the repo root:   streamlit run app/clustering.py   (or open it from app/home.py)
"""
import json
import re
from pathlib import Path

import pandas as pd

from src.data.loader import PROJECT_ROOT

CLUSTER_ROOT = PROJECT_ROOT / "outputs" / "Clustering"
KMEANS_DIR = CLUSTER_ROOT / "kmeans"
GMM_DIR = CLUSTER_ROOT / "gmm"
AGGLO_DIR = CLUSTER_ROOT / "agglomerative"

# Columns of agglomerative/final/cluster_profiles.csv shown on the profile tab, with headings
AGGLO_PROFILE_COLUMNS = {
    "cluster": "Cluster", "n_rows": "Bookings", "share": "Share",
    "mean_LeadTime": "Mean lead time (days)", "mean_ADR": "Mean ADR",
    "mean_Adults": "Mean adults", "mean_TotalNights": "Mean nights",
    "share_HasChildren": "Share with children", "share_HasWeekendNight": "Share with a weekend night",
    "share_IsPRT": "Share from Portugal", "top_ArrivalDateMonth": "Top arrival month",
    "top_Meal": "Top meal", "top_MarketSegment": "Top market segment",
    "top_ReservedRoomType": "Top room type", "top_CustomerType": "Top customer type",
    "top_Country": "Top country",
}
# Features of the K-Means reference profile worth showing (the file holds all 31 source columns)
KMEANS_PROFILE_FEATURES = ["lead_time", "adults", "children", "stays_in_weekend_nights",
                           "stays_in_week_nights", "arrival_date_month", "meal", "country",
                           "market_segment", "customer_type", "reserved_room_type",
                           "total_of_special_requests", "adr"]


# ----------------------------------------------------------------------------- data access
def read_csv(path, **kwargs):
    """A saved table, or None when the step that writes it has not been run yet."""
    path = Path(path)
    return pd.read_csv(path, **kwargs) if path.exists() else None


def read_json(path):
    """A saved JSON file as a dict, or None when it doesn't exist yet."""
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def read_text(path):
    """A saved text file, or None when it doesn't exist yet."""
    path = Path(path)
    return path.read_text(encoding="utf-8") if path.exists() else None


def parse_kmeans_summary(text):
    """Pull the headline numbers out of a K-Means summary.txt (baseline or tuned).

    The tuned file prints a baseline/tuned table; the tuned row is used there. Returns None when
    the file is missing. Entries that are not in the file are left out of the dict.
    """
    if not text:
        return None
    out = {}
    for key, pattern in (("rows", r"Rows:\s*([\d,]+)"), ("features", r"Features used:\s*(\d+)"),
                         ("k", r"Selected K:\s*(\d+)")):
        found = re.search(pattern, text)
        if found:
            out[key] = int(found.group(1).replace(",", ""))
    params = re.search(r"Selected parameters:\s*(\{.*\})", text)
    if params:
        out["params"] = params.group(1)
    tuned = re.search(r"^\s*tuned\s+([\d.]+)\s+([\d.]+)", text, flags=re.MULTILINE)
    if tuned:
        out["silhouette"], out["davies_bouldin"] = float(tuned.group(1)), float(tuned.group(2))
    else:
        sil = re.search(r"Silhouette:\s*(-?[\d.]+)", text)
        dbi = re.search(r"Davies-Bouldin:\s*(-?[\d.]+)", text)
        if sil and dbi:
            out["silhouette"], out["davies_bouldin"] = float(sil.group(1)), float(dbi.group(1))
    return out


def gmm_summary(folder):
    """First row of a GMM results_summary.csv as a dict (components, covariance, metrics)."""
    table = read_csv(Path(folder) / "results_summary.csv")
    if table is None or table.empty:
        return None
    row = table.iloc[0].to_dict()
    row["components"] = row.get("components", row.get("n_components"))
    row["covariance"] = row.get("covariance", row.get("covariance_type"))
    return row


def agglomerative_final():
    """model_summary.json of the deployed agglomerative model, or None."""
    return read_json(AGGLO_DIR / "final" / "model_summary.json")


def agglomerative_rows():
    """(baseline row, tuned row) of the agglomerative model for the selected weighting."""
    summary = agglomerative_final()
    weighting = summary["selected_weighting"] if summary else None
    baseline = read_csv(AGGLO_DIR / "baseline" / "baseline_metrics.csv")
    final = read_csv(AGGLO_DIR / "final" / "final_metrics.csv")
    base_row = None
    if baseline is not None and not baseline.empty:
        chosen = baseline[baseline["weighting"] == weighting] if weighting else baseline
        base_row = (chosen if not chosen.empty else baseline).iloc[0].to_dict()
    tuned_row = final.iloc[0].to_dict() if final is not None and not final.empty else None
    return base_row, tuned_row


def overview_table():
    """One row per algorithm and version (baseline / tuned) with its test metrics.

    Returns None when no clustering result exists at all.
    """
    rows = []
    for version, folder in (("Baseline", "baseline"), ("Tuned", "tuned")):
        info = parse_kmeans_summary(read_text(KMEANS_DIR / folder / "summary.txt"))
        if info and "silhouette" in info:
            rows.append({"Algorithm": "K-Means", "Version": version, "Clusters": info.get("k"),
                         "Settings": info.get("params", "k-means++ defaults, K chosen by votes"),
                         "Silhouette": info["silhouette"], "Davies-Bouldin": info["davies_bouldin"],
                         "Bookings": info.get("rows")})
    for version, folder in (("Baseline", "baseline"), ("Tuned", "tuned")):
        info = gmm_summary(GMM_DIR / folder)
        if info:
            rows.append({"Algorithm": "GMM", "Version": version, "Clusters": info["components"],
                         "Settings": f"covariance = {info['covariance']}",
                         "Silhouette": info["silhouette"], "Davies-Bouldin": info["davies_bouldin"],
                         "Bookings": None})
    base, tuned = agglomerative_rows()
    if base:
        rows.append({"Algorithm": "Agglomerative", "Version": "Baseline", "Clusters": base.get("k"),
                     "Settings": f"{base.get('linkage')} linkage, {base.get('metric')} distance",
                     "Silhouette": base.get("silhouette"), "Davies-Bouldin": base.get("davies_bouldin"),
                     "Bookings": None})
    if tuned:
        rows.append({"Algorithm": "Agglomerative", "Version": "Tuned", "Clusters": tuned.get("k"),
                     "Settings": f"{tuned.get('linkage')} linkage, {tuned.get('metric')} distance",
                     "Silhouette": tuned.get("silhouette"), "Davies-Bouldin": tuned.get("davies_bouldin"),
                     "Bookings": tuned.get("n_assigned_full")})
    return pd.DataFrame(rows) if rows else None


def kmeans_profile(folder):
    """K-Means reference profile as a feature x cluster table of the main booking features."""
    table = read_csv(Path(folder) / "reference_profile.csv")
    if table is None:
        return None
    wide = table.pivot(index="feature", columns="cluster", values="typical_value_or_mean")
    keep = [f for f in KMEANS_PROFILE_FEATURES if f in wide.index]
    wide = wide.loc[keep]
    wide.columns = [f"Cluster {c}" for c in wide.columns]
    return wide.reset_index().rename(columns={"feature": "Feature"})


def gmm_profile(folder):
    """GMM reference profile as a feature x cluster table (medians / most common values)."""
    table = read_csv(Path(folder) / "reference_cluster_profile.csv")
    if table is None:
        return None
    table = table.rename(columns={table.columns[0]: "Feature"})
    keep = [f for f in KMEANS_PROFILE_FEATURES if f in set(table["Feature"])]
    table = table[table["Feature"].isin(keep)].set_index("Feature").loc[keep].reset_index()
    return table.rename(columns={c: f"Cluster {c}" for c in table.columns if c != "Feature"})


def agglomerative_profile():
    """Per-cluster profile of the final agglomerative model with readable headings."""
    table = read_csv(AGGLO_DIR / "final" / "cluster_profiles.csv")
    if table is None:
        return None
    clusters = table[table["row_type"] == "cluster"].copy()
    clusters["cluster"] = clusters["cluster"].astype(int)
    keep = [c for c in AGGLO_PROFILE_COLUMNS if c in clusters]
    return clusters[keep].rename(columns=AGGLO_PROFILE_COLUMNS)


def posthoc_cancellation():
    """Cancellation rate per agglomerative cluster, a post-hoc description (never a model input)."""
    table = read_csv(AGGLO_DIR / "final" / "posthoc_outcome_summary.csv")
    if table is None:
        return None
    clusters = table[table["row_type"] == "cluster"].copy()
    clusters["cluster"] = clusters["cluster"].astype(int)
    return clusters[["cluster", "n_rows", "cancellation_rate"]].rename(
        columns={"cluster": "Cluster", "n_rows": "Bookings", "cancellation_rate": "Cancellation rate"})


def agglomerative_candidates(weighting=None):
    """Grid-search candidates of the selected weighting, best silhouette first."""
    table = read_csv(AGGLO_DIR / "grid_search" / "grid_search_candidates.csv")
    if table is None:
        return None
    if weighting is None:
        summary = agglomerative_final()
        weighting = summary["selected_weighting"] if summary else None
    if weighting:
        table = table[table["weighting"] == weighting]
    keep = ["linkage", "metric", "k", "silhouette", "davies_bouldin", "calinski_harabasz",
            "min_cluster_share", "valid", "selected"]
    return table[[c for c in keep if c in table]].sort_values("silhouette", ascending=False)


# ----------------------------------------------------------------------------- page
def _image(st, path, caption=None):
    """Show a saved figure, or a note when it hasn't been generated yet."""
    if Path(path).exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.caption(f"Not generated yet: {Path(path).relative_to(PROJECT_ROOT)}")


def _table(st, table, missing):
    """Show a table, or the `missing` message when it hasn't been generated yet."""
    if table is None or (hasattr(table, "empty") and table.empty):
        st.info(missing)
    else:
        st.dataframe(table, width="stretch", hide_index=True)


def render_overview(st):
    st.subheader("Three algorithms, each baseline vs tuned")
    table = overview_table()
    _table(st, table, "No clustering results found in outputs/Clustering/. Run the clustering "
                      "commands on the 'Method & leakage' tab first.")
    if table is not None:
        best = table.dropna(subset=["Silhouette"]).sort_values("Silhouette", ascending=False).iloc[0]
        st.metric("Highest silhouette", f"{best['Silhouette']:.3f}",
                  f"{best['Algorithm']} ({best['Version'].lower()}), {int(best['Clusters'])} clusters",
                  delta_color="off")
    st.caption(
        "Silhouette: higher is better. Davies-Bouldin: lower is better. K-Means and GMM are scored on a "
        "held-out test part of the same 40-feature matrix (53,055 bookings). Agglomerative uses its own "
        "preprocessing and a fixed 10,000-booking sample for the distance calculations, so its numbers "
        "describe a different feature matrix. Compare baseline vs tuned within one algorithm; "
        "comparing across algorithms is only indicative. All three scores are low (silhouette about "
        "0.12 to 0.18), which means the booking segments overlap rather than form clearly separated groups.")
    summary = agglomerative_final()
    if summary and not summary["metrics"].get("metric_matches_baseline", True):
        st.warning(summary["metrics"]["metric_comparison_note"])


def render_kmeans(st):
    base = parse_kmeans_summary(read_text(KMEANS_DIR / "baseline" / "summary.txt"))
    tuned = parse_kmeans_summary(read_text(KMEANS_DIR / "tuned" / "summary.txt"))
    if base is None and tuned is None:
        st.info("K-Means has not been run yet: `python src/clustering/kmeans/kmeans_baseline.py`")
        return
    cols = st.columns(4)
    if base:
        cols[0].metric("Selected K", base.get("k"))
        cols[1].metric("Baseline silhouette", f"{base['silhouette']:.4f}")
    if tuned:
        delta = tuned["silhouette"] - base["silhouette"] if base else None
        cols[2].metric("Tuned silhouette", f"{tuned['silhouette']:.4f}",
                       f"{delta:+.4f}" if delta is not None else None)
        cols[3].metric("Tuned Davies-Bouldin", f"{tuned['davies_bouldin']:.4f}",
                       f"{tuned['davies_bouldin'] - base['davies_bouldin']:+.4f}" if base else None,
                       delta_color="inverse")
    if tuned and "params" in tuned:
        st.markdown(f"**Tuned settings (Optuna):** `{tuned['params']}`")
    st.subheader("Choosing K")
    st.caption("K is chosen by votes: the distortion elbow, the best silhouette and the best "
               "Davies-Bouldin index on the validation part.")
    left, right = st.columns(2)
    with left:
        _table(st, read_csv(KMEANS_DIR / "baseline" / "k_selection.csv"), "k_selection.csv not found.")
    with right:
        _image(st, KMEANS_DIR / "baseline" / "k_selection.png", "K selection")
    st.subheader("Optuna trials")
    trials = read_csv(KMEANS_DIR / "tuned" / "optuna_trials.csv")
    if trials is not None:
        keep = [c for c in trials.columns if c.startswith("params_") or c in
                ("number", "values_0", "values_1", "user_attrs_validation_dbi", "state")]
        trials = trials[keep].rename(columns={"values_0": "validation silhouette",
                                              "values_1": "second objective"})
    _table(st, trials, "optuna_trials.csv not found.")
    st.subheader("Clusters")
    left, right = st.columns(2)
    for column, folder, label in ((left, "baseline", "Baseline"), (right, "tuned", "Tuned")):
        with column:
            st.markdown(f"**{label}**")
            _table(st, read_csv(KMEANS_DIR / folder / "cluster_sizes.csv"), "cluster_sizes.csv not found.")
            _image(st, KMEANS_DIR / folder / "graphs" / "pca_clusters.png", f"{label}: clusters in PCA space")
            _image(st, KMEANS_DIR / folder / "graphs" / "cluster_sizes.png", f"{label}: cluster sizes")


def render_gmm(st):
    base, tuned = gmm_summary(GMM_DIR / "baseline"), gmm_summary(GMM_DIR / "tuned")
    if base is None and tuned is None:
        st.info("GMM has not been run yet: `python src/clustering/gmm/gmm_baseline.py`")
        return
    cols = st.columns(4)
    if base:
        cols[0].metric("Baseline components", int(base["components"]))
        cols[1].metric("Baseline silhouette", f"{base['silhouette']:.4f}")
    if tuned:
        cols[2].metric("Tuned components", int(tuned["components"]))
        cols[3].metric("Tuned silhouette", f"{tuned['silhouette']:.4f}",
                       f"{tuned['silhouette'] - base['silhouette']:+.4f}" if base else None)
    st.caption("The GMM baseline is selected by validation log-likelihood. The tuned run uses a "
               "multi-objective Optuna search (log-likelihood and silhouette); the saved model is the "
               "Pareto point with the highest log-likelihood. Its test silhouette is lower than the "
               "baseline's, so tuning did not improve this algorithm on the test metrics.")
    left, right = st.columns(2)
    with left:
        st.subheader("Baseline: component search")
        _table(st, read_csv(GMM_DIR / "baseline" / "component_sweep.csv"), "component_sweep.csv not found.")
        _table(st, read_csv(GMM_DIR / "baseline" / "results_summary.csv"), "results_summary.csv not found.")
    with right:
        st.subheader("Tuned: Optuna trials")
        trials = read_csv(GMM_DIR / "tuned" / "tuning_trials.csv")
        if trials is not None:
            trials = trials.sort_values("val_average_log_likelihood", ascending=False)
        _table(st, trials, "tuning_trials.csv not found.")
    st.subheader("Clusters")
    left, right = st.columns(2)
    for column, folder, label in ((left, "baseline", "Baseline"), (right, "tuned", "Tuned")):
        with column:
            st.markdown(f"**{label}**")
            _table(st, read_csv(GMM_DIR / folder / "cluster_sizes.csv"), "cluster_sizes.csv not found.")
            _image(st, GMM_DIR / folder / "clusters_pca.png", f"{label}: clusters in PCA space")


def render_agglomerative(st):
    summary = agglomerative_final()
    if summary is None:
        st.info("Agglomerative clustering has not been run yet: "
                "`python -m src.clustering.agglomerative_pipeline`")
        return
    metrics, config = summary["metrics"], summary["config"]
    cols = st.columns(4)
    cols[0].metric("Clusters (k)", config["k"])
    cols[1].metric("Linkage / distance", f"{config['linkage']} / {config['metric']}")
    cols[2].metric("Silhouette", f"{metrics['silhouette']:.4f}",
                   f"{metrics['delta_vs_baseline']['silhouette']:+.4f} vs baseline")
    cols[3].metric("Davies-Bouldin", f"{metrics['davies_bouldin']:.4f}")
    st.caption(
        f"Selected weighting: {summary['selected_weighting']}. The tree is built on a fixed "
        f"{summary['sample']['n_rows']:,}-booking sample (seed {summary['sample']['primary_seed']}); the other "
        f"{summary['full_assignment']['n_rows'] - summary['sample']['n_rows']:,} bookings are assigned to the "
        f"nearest cluster center ({summary['full_assignment']['method'].replace('_', ' ')}).")
    if not metrics.get("metric_matches_baseline", True):
        st.warning(metrics["metric_comparison_note"])
    st.subheader("Baseline vs tuned")
    comparison = read_csv(AGGLO_DIR / "final" / "baseline_vs_tuned.csv")
    if comparison is not None:
        comparison = comparison[comparison["weighting"] == summary["selected_weighting"]]
        keep = ["model_role", "linkage", "metric", "k", "silhouette", "silhouette_metric",
                "davies_bouldin", "calinski_harabasz", "min_cluster_share", "fit_time_seconds"]
        comparison = comparison[[c for c in keep if c in comparison]]
    _table(st, comparison, "baseline_vs_tuned.csv not found.")
    st.subheader("Grid search (linkage x distance x k)")
    st.caption("Search space: linkage in ward, complete, average (ward is Euclidean only), distance in "
               "Euclidean and Manhattan, and k from 3 to 12. Selection uses unsupervised criteria only.")
    _table(st, agglomerative_candidates(), "grid_search_candidates.csv not found.")
    left, right = st.columns(2)
    with left:
        _image(st, AGGLO_DIR / "figures" / "dendrogram.png", "Dendrogram")
    with right:
        _image(st, AGGLO_DIR / "figures" / "clusters_pca_2d.png", "Clusters in PCA space")


def render_profiles(st):
    st.caption("Clusters are described with booking characteristics. These descriptions are read "
               "afterwards; none of them was used to fit a model.")
    choice = st.radio("Algorithm", ["Agglomerative (final model)", "K-Means (tuned)", "GMM (tuned)"],
                      horizontal=True)
    if choice.startswith("Agglo"):
        _table(st, agglomerative_profile(), "cluster_profiles.csv not found.")
        cancellation = posthoc_cancellation()
        if cancellation is not None:
            st.markdown("**Post-hoc check: cancellation rate per cluster**")
            st.caption("IsCanceled was removed from every clustering feature set. It is shown here only to "
                       "describe the clusters after they were found, never to fit, tune or select them.")
            st.dataframe(cancellation.style.format({"Cancellation rate": "{:.1%}"}),
                         width="stretch", hide_index=True)
    elif choice.startswith("K-Means"):
        st.caption("Mean for numbers, most common value for categories, per cluster (reference data).")
        _table(st, kmeans_profile(KMEANS_DIR / "tuned"), "reference_profile.csv not found.")
    else:
        st.caption("Median for numbers, most common value for categories, per cluster (reference data).")
        _table(st, gmm_profile(GMM_DIR / "tuned"), "reference_cluster_profile.csv not found.")


def render_method(st):
    st.markdown("""
**Features and leakage.** Clustering is unsupervised, so no outcome may be fed in.
`IsCanceled`, `ReservationStatus` and `ReservationStatusDate` are excluded from every clustering
feature set because they record how the booking ended. Post-booking fields such as
`BookingChanges`, `DepositType` and `DaysInWaitingList` are excluded as well, and sparse
repeat-guest history columns are left out because they are almost always zero.

**Preparation.** Exact duplicate bookings are removed. Categorical variables are one-hot encoded
(rare categories are grouped), skewed numbers are transformed and scaled, the arrival month is encoded
as sine and cosine so December and January stay close, children and babies are merged into one flag,
and the nights are summarized as total nights plus a weekend-night flag.

**Choosing the number of clusters.** K-Means uses votes from the distortion elbow, silhouette and
Davies-Bouldin; GMM uses validation log-likelihood; agglomerative uses a grid search that also checks
the merge heights of the dendrogram. Cluster labels are never used to pick any setting.

**Reading the numbers.** The silhouette scores are low for every algorithm, so the segments are
overlapping rather than clearly separated. Use the profiles as descriptive segments, not as hard classes.
""")
    st.subheader("Regenerate the results")
    st.code(
        "python -m src.Preprocessing.Clustering.kg_preprocessing      # K-Means / GMM feature matrix\n"
        "python src/clustering/kmeans/kmeans_baseline.py\n"
        "python src/clustering/kmeans/kmeans_tuned.py\n"
        "python src/clustering/gmm/gmm_baseline.py\n"
        "python src/clustering/gmm/gmm_tuned.py\n"
        "python -m src.Preprocessing.Clustering.agglomerative_preprocessing\n"
        "python -m src.clustering.agglomerative_pipeline", language="bash")
    notes = read_text(AGGLO_DIR / "final" / "run_notes.md")
    if notes:
        with st.expander("Agglomerative final run notes"):
            st.markdown(notes)


def render(show_title=True):
    """Build the whole page: title, then one tab per section."""
    import streamlit as st

    from src.app.common import set_page_config_once

    set_page_config_once(page_title="Booking segments", layout="wide")
    if show_title:
        st.title("Booking segments: clustering")
        st.caption("City Hotel (H2) Task C: K-Means, Gaussian Mixture and Agglomerative clustering, "
                   "baseline vs tuned")
    tabs = st.tabs(["Overview", "K-Means", "GMM", "Agglomerative", "Cluster profiles", "Method & leakage"])
    with tabs[0]:
        render_overview(st)
    with tabs[1]:
        render_kmeans(st)
    with tabs[2]:
        render_gmm(st)
    with tabs[3]:
        render_agglomerative(st)
    with tabs[4]:
        render_profiles(st)
    with tabs[5]:
        render_method(st)
