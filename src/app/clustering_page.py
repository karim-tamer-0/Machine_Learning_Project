"""Clustering page (Task C): view the saved clustering analysis.

The page only READS results that the clustering scripts already saved in
``outputs/Clustering/``. It trains nothing, so it opens in a second.

Run from the repo root:   streamlit run app/clustering.py
"""
import json
import re
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT = PROJECT_ROOT / "outputs" / "Clustering"
AGG = OUT / "agglomerative"
KMEANS = OUT / "kmeans"
GMM = OUT / "gmm"

# The command that regenerates each group of results (shown when a file is missing).
REGEN = {
    "agglomerative": "python -m src.clustering.agglomerative_pipeline",
    "kmeans": "python src/clustering/kmeans/kmeans_baseline.py  and  python src/clustering/kmeans/kmeans_tuned.py",
    "gmm": "python src/clustering/gmm/gmm_baseline.py  and  python src/clustering/gmm/gmm_tuned.py",
}

# Deployed agglomerative weighting chosen by the stability/pipeline stages. The per-page
# comparison tables still read both weightings where available.
SELECTED_WEIGHTING = "variance_matched"


# ----------------------------------------------------------------------------- loading
def read_csv(path, **kwargs):
    """A CSV as a table, or None when the file is missing."""
    path = Path(path)
    return pd.read_csv(path, **kwargs) if path.exists() else None


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def read_text(path):
    path = Path(path)
    return path.read_text(encoding="utf-8") if path.exists() else None


def _rel(path):
    try:
        return str(Path(path).relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _image(st, path, caption=None):
    if Path(path).exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.caption(f"Not generated yet: {_rel(path)}")


def _table(st, table, missing_path, key="agglomerative", hide_index=True):
    if table is None:
        st.info(f"Not generated yet: `{_rel(missing_path)}`. Run `{REGEN[key]}`.")
    else:
        st.dataframe(table, width="stretch", hide_index=hide_index)


def _as_bool(series):
    # Boolean CSV columns arrive as True/False text after round-tripping through files.
    return series.astype(str).str.lower().eq("true")


# ----------------------------------------------------------------------------- comparison
def _parse_summary(text):
    """Pull 'Selected K' and the tuned parameters out of the K-Means summary.txt."""
    if not text:
        return {}
    found = {}
    k = re.search(r"Selected K:\s*(\d+)", text)
    if k:
        found["k"] = int(k.group(1))
    params = re.search(r"Selected parameters:\s*(\{.*\})", text)
    if params:
        found["params"] = params.group(1)
    return found


def agglomerative_rows():
    """Baseline and tuned rows for the selected weighting."""
    table = read_csv(AGG / "final" / "baseline_vs_tuned.csv")
    if table is None:
        return []
    table = table[table["weighting"] == SELECTED_WEIGHTING]
    # Display the rows exactly as selected by the pipeline. Baseline and tuned rows can use
    # different distances (Euclidean vs Manhattan), so their silhouettes are not like-for-like.
    rows = []
    for _, r in table.iterrows():
        rows.append({
            "Algorithm": "Agglomerative",
            "Version": "Baseline" if r["model_role"] == "baseline" else "Tuned",
            "Settings": f"{r['linkage']} linkage, {r['metric']} distance",
            "Clusters (k)": int(r["k"]),
            "Silhouette": r["silhouette"],
            "Davies-Bouldin": r["davies_bouldin"],
            "Calinski-Harabasz": r["calinski_harabasz"],
            "Measured on": "10,000-row sample",
        })
    return rows


def kmeans_rows():
    comparison = read_csv(KMEANS / "tuned" / "test_comparison.csv")
    if comparison is None:
        return []
    base = _parse_summary(read_text(KMEANS / "baseline" / "summary.txt"))
    tuned = _parse_summary(read_text(KMEANS / "tuned" / "summary.txt"))
    # Scores come from the test-comparison table while k/settings come from each run's
    # summary.txt. The K-Means scripts do not save Calinski-Harabasz, so that cell stays blank.
    rows = []
    for _, r in comparison.iterrows():
        is_base = r["model"] == "baseline"
        info = base if is_base else tuned
        rows.append({
            "Algorithm": "K-Means",
            "Version": "Baseline" if is_base else "Tuned",
            "Settings": "default settings" if is_base else info.get("params", ""),
            "Clusters (k)": info.get("k"),
            "Silhouette": r["silhouette"],
            "Davies-Bouldin": r["dbi"],
            "Calinski-Harabasz": None,
            "Measured on": "held-out test split",
        })
    return rows


def gmm_rows():
    rows = []
    base = read_csv(GMM / "baseline" / "results_summary.csv")
    tuned = read_csv(GMM / "tuned" / "results_summary.csv")
    if base is not None:
        r = base.iloc[0]
        rows.append({
            "Algorithm": "GMM", "Version": "Baseline",
            "Settings": f"{r['covariance']} covariance",
            "Clusters (k)": int(r["components"]),
            "Silhouette": r["silhouette"], "Davies-Bouldin": r["davies_bouldin"],
            "Calinski-Harabasz": r["calinski_harabasz"], "Measured on": "held-out test split",
        })
    if tuned is not None:
        r = tuned.iloc[0]
        rows.append({
            "Algorithm": "GMM", "Version": "Tuned",
            "Settings": f"{r['covariance_type']} covariance, init={r['init_params']}, n_init={int(r['n_init'])}",
            "Clusters (k)": int(r["n_components"]),
            "Silhouette": r["silhouette"], "Davies-Bouldin": r["davies_bouldin"],
            "Calinski-Harabasz": r["calinski_harabasz"], "Measured on": "held-out test split",
        })
    return rows


def comparison_table():
    """One table: every algorithm, baseline and tuned, side by side."""
    rows = agglomerative_rows() + kmeans_rows() + gmm_rows()
    return pd.DataFrame(rows) if rows else None


# ----------------------------------------------------------------------------- cluster descriptions
def describe_cluster(row, population):
    """A one-sentence plain-English description of one cluster profile row."""
    def top(name):
        return f"{row[f'top_{name}']} ({row[f'share_top_{name}']:.0%})"

    return (
        f"{row['share']:.0%} of bookings. Mostly {top('MarketSegment')} bookings, meal {top('Meal')}, "
        f"room {top('ReservedRoomType')}, {top('CustomerType')} customers, top country {top('Country')}. "
        f"Median lead time {row['median_LeadTime']:.0f} days (all bookings: {population['median_LeadTime']:.0f}), "
        f"median ADR {row['median_ADR']:.0f} (all: {population['median_ADR']:.0f}), "
        f"{row['share_HasChildren']:.0%} with children."
    )


def cluster_descriptions(profiles):
    # cluster_profiles.csv also contains a population row; use it as the baseline for
    # median comparisons and describe only the cluster rows.
    population = profiles[profiles["row_type"] == "population"].iloc[0]
    clusters = profiles[profiles["row_type"] == "cluster"]
    return [(int(r["cluster"]), describe_cluster(r, population)) for _, r in clusters.iterrows()]


def profile_display(profiles):
    """The profile table with friendlier column names and rounded numbers."""
    keep = {
        "cluster": "Cluster", "n_rows": "Bookings", "share": "Share",
        "median_LeadTime": "Median lead time", "median_ADR": "Median ADR",
        "mean_Adults": "Mean adults", "median_TotalNights": "Median nights",
        "share_HasChildren": "With children", "share_IsPRT": "From Portugal",
        "top_MarketSegment": "Top market segment", "top_Meal": "Top meal",
        "top_ReservedRoomType": "Top room", "top_CustomerType": "Top customer type",
        "top_Country": "Top country",
    }
    table = profiles[[c for c in keep if c in profiles.columns]].rename(columns=keep)
    table["Cluster"] = table["Cluster"].apply(lambda v: "All bookings" if pd.isna(v) else str(int(v)))
    return table.round(2)


# ----------------------------------------------------------------------------- tabs
def render_overview(st):
    st.markdown(
        "**Goal.** Find natural groups (segments) of City Hotel bookings **without using any answer column**. "
        "The algorithms only see booking-time facts such as lead time, stay length, meal, market segment and "
        "country. Cancellation is never given to them; it is shown later, only to describe the clusters."
    )
    st.markdown(
        "**Three algorithms, each compared before and after tuning:** K-Means, Agglomerative "
        "(hierarchical) clustering and Gaussian Mixture Model (GMM)."
    )
    summary = read_json(AGG / "final" / "model_summary.json")
    if summary:
        cfg = summary["config"]
        st.success(
            f"Final Agglomerative model: **{cfg['linkage']} linkage, {cfg['metric']} distance, "
            f"k = {cfg['k']}** (weighting: {summary['selected_weighting']})."
        )
    table = comparison_table()
    if table is not None:
        st.subheader("Baseline vs tuned, all algorithms")
        st.dataframe(_format_comparison(table), width="stretch", hide_index=True)
    st.info(
        "Read the scores with care: the algorithms do not use exactly the same data. "
        "K-Means and GMM are scored on a held-out test split of the shared matrix (53,055 rows). "
        "Agglomerative is scored on its own 10,000-row sample (the full tree is too big to build), and "
        "the other bookings are assigned to the nearest cluster centre. "
        "So the numbers are good for judging each algorithm's own improvement, not for a strict ranking."
    )


def _format_comparison(table):
    shown = table.copy()
    for col in ("Silhouette", "Davies-Bouldin"):
        shown[col] = shown[col].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    shown["Calinski-Harabasz"] = shown["Calinski-Harabasz"].map(lambda v: "n/a" if pd.isna(v) else f"{v:,.0f}")
    shown["Clusters (k)"] = shown["Clusters (k)"].map(lambda v: "" if pd.isna(v) else str(int(v)))
    return shown


def render_comparison(st):
    table = comparison_table()
    if table is None:
        st.info("No clustering results found in `outputs/Clustering/`.")
        return
    st.subheader("Internal scores")
    st.markdown(
        "- **Silhouette**: how well separated the clusters are (-1 to 1). **Higher is better.**\n"
        "- **Davies-Bouldin**: how much clusters overlap. **Lower is better.**\n"
        "- **Calinski-Harabasz**: between-cluster vs within-cluster spread. **Higher is better.**"
    )
    st.dataframe(_format_comparison(table), width="stretch", hide_index=True)
    chart = table.assign(Run=table["Algorithm"] + " " + table["Version"]).set_index("Run")
    left, right = st.columns(2)
    with left:
        st.caption("Silhouette (higher is better)")
        st.bar_chart(chart["Silhouette"])
    with right:
        st.caption("Davies-Bouldin (lower is better)")
        st.bar_chart(chart["Davies-Bouldin"])
    st.warning(
        "Agglomerative's tuned model measures silhouette with **Manhattan** distance, but its baseline uses "
        "**Euclidean**. Those two silhouettes are not like-for-like, so its jump from 0.126 to 0.177 is not "
        "a clean improvement. For GMM, the tuned model was picked by log-likelihood, and its test silhouette "
        "is lower than the baseline's."
    )
    st.subheader("What each algorithm searched")
    st.markdown(
        "| Algorithm | Search | Chosen by |\n|---|---|---|\n"
        "| K-Means | k = 2 to 10, then Optuna (init, n_init, max_iter, tol; 40 trials) | votes from elbow, silhouette, Davies-Bouldin |\n"
        "| Agglomerative | 5 linkage/distance configs x k = 3 to 12, two feature weightings | silhouette with a minimum cluster size, merge-height gap, stability |\n"
        "| GMM | components 2 to 15, covariance diag/full, then Optuna | validation log-likelihood (Pareto front with silhouette) |"
    )


def render_agglomerative(st):
    summary = read_json(AGG / "final" / "model_summary.json")
    if summary is None:
        st.info(f"Not generated yet: `{_rel(AGG / 'final' / 'model_summary.json')}`. Run `{REGEN['agglomerative']}`.")
        return
    cfg, metrics = summary["config"], summary["metrics"]
    st.subheader("Selected model")
    cols = st.columns(6)
    cols[0].metric("Linkage", cfg["linkage"])
    cols[1].metric("Distance", cfg["metric"])
    cols[2].metric("Clusters (k)", cfg["k"])
    cols[3].metric("Silhouette", f"{metrics['silhouette']:.3f}")
    cols[4].metric("Davies-Bouldin", f"{metrics['davies_bouldin']:.2f}")
    cols[5].metric("Calinski-Harabasz", f"{metrics['calinski_harabasz']:,.0f}")
    sample = summary["sample"]
    full = summary["full_assignment"]
    st.caption(
        f"The tree was built on a fixed {sample['n_rows']:,}-row sample (seed {sample['primary_seed']}). "
        f"The other bookings were assigned to the nearest cluster centre, giving {full['n_rows']:,} labelled "
        f"bookings. The tree cut and the nearest-centre rule agree on "
        f"{summary['assignment_agreement']['matching_share']:.0%} of the sample."
    )

    st.subheader("Figures")
    left, right = st.columns(2)
    with left:
        _image(st, AGG / "figures" / "dendrogram.png", "Dendrogram: how clusters merge step by step")
    with right:
        _image(st, AGG / "figures" / "clusters_pca_2d.png", "Clusters in 2-D (PCA, for viewing only)")
    pc1 = summary["figures"]["pc1_explained_variance_ratio"]
    pc2 = summary["figures"]["pc2_explained_variance_ratio"]
    st.caption(f"The 2-D picture keeps only {pc1 + pc2:.0%} of the information, so clusters overlap on screen.")

    st.subheader("Choosing the number of clusters")
    candidates = read_csv(AGG / "grid_search" / "grid_search_candidates.csv")
    if candidates is not None:
        weighting = st.radio("Feature weighting", sorted(candidates["weighting"].unique()),
                             index=sorted(candidates["weighting"].unique()).index(SELECTED_WEIGHTING)
                             if SELECTED_WEIGHTING in set(candidates["weighting"]) else 0,
                             horizontal=True, key="agg_weighting")
        subset = candidates[candidates["weighting"] == weighting]
        # Plot every candidate (including ones flagged invalid) so the full search is visible;
        # the selected flag below identifies the one the locked rule actually chose.
        curve = subset.pivot_table(index="k", columns="config_id", values="silhouette")
        st.caption("Silhouette for every tried setting and k (higher is better)")
        st.line_chart(curve)
        picked = subset[_as_bool(subset["selected"])]
        if not picked.empty:
            r = picked.iloc[0]
            st.caption(f"Chosen for {weighting}: {r['config_id']}, k = {int(r['k'])}.")
        with st.expander("All tried combinations"):
            st.dataframe(subset[["config_id", "k", "silhouette", "davies_bouldin", "calinski_harabasz",
                                 "min_cluster_share", "valid", "selected"]],
                         width="stretch", hide_index=True)
    else:
        st.info(f"Not generated yet: `{_rel(AGG / 'grid_search' / 'grid_search_candidates.csv')}`.")

    st.subheader("Baseline vs tuned")
    _table(st, read_csv(AGG / "final" / "baseline_vs_tuned.csv"),
           AGG / "final" / "baseline_vs_tuned.csv")

    with st.expander("Ablations: what changes if a feature group is removed?"):
        st.caption("ARI vs main close to 1 means the same clusters; low means the group matters a lot.")
        ablation = read_csv(AGG / "ablations" / "ablation_results.csv")
        if ablation is not None:
            st.dataframe(ablation[["weighting", "representation", "k", "silhouette", "davies_bouldin",
                                   "min_cluster_share", "ari_vs_main"]], width="stretch", hide_index=True)
    with st.expander("Stability: do different samples give the same clusters?"):
        stability = read_csv(AGG / "weighting" / "stability_summary.csv")
        if stability is not None:
            st.dataframe(stability[["weighting", "model_role", "config_id", "k", "full_mean",
                                    "corrected_macro_mean"]], width="stretch", hide_index=True)
            st.caption("Values are mean pairwise ARI across 5 seeds. About 0.7 is fairly stable; "
                       "the selected model is about 0.44, which is a real weakness.")


def render_kmeans(st):
    comparison = read_csv(KMEANS / "tuned" / "test_comparison.csv")
    if comparison is None:
        st.info(f"Not generated yet: `{_rel(KMEANS / 'tuned' / 'test_comparison.csv')}`. Run `{REGEN['kmeans']}`.")
        return
    st.subheader("Baseline vs tuned (held-out test split)")
    st.dataframe(comparison.rename(columns={"model": "Model", "silhouette": "Silhouette",
                                            "dbi": "Davies-Bouldin", "distortion": "Distortion"}),
                 width="stretch", hide_index=True)
    text = read_text(KMEANS / "tuned" / "summary.txt")
    if text:
        with st.expander("Run summary (selected k, parameters, cluster sizes)"):
            st.code(text)
    st.subheader("Choosing k")
    ksel = read_csv(KMEANS / "tuned" / "k_selection.csv")
    if ksel is not None:
        left, right = st.columns(2)
        with left:
            st.caption("Validation silhouette (higher is better)")
            st.line_chart(ksel.set_index("k")["val_silhouette"])
        with right:
            st.caption("Validation Davies-Bouldin (lower is better)")
            st.line_chart(ksel.set_index("k")["val_dbi"])
        st.caption("Distortion (inertia) elbow")
        st.line_chart(ksel.set_index("k")["train_distortion"])
        st.dataframe(ksel, width="stretch", hide_index=True)
    left, right = st.columns(2)
    with left:
        _image(st, KMEANS / "tuned" / "graphs" / "pca_clusters.png", "Clusters in 2-D (PCA)")
    with right:
        _image(st, KMEANS / "tuned" / "graphs" / "cluster_sizes.png", "Cluster sizes")
    with st.expander("Optuna trials (tuning search)"):
        _table(st, read_csv(KMEANS / "tuned" / "optuna_trials.csv"), KMEANS / "tuned" / "optuna_trials.csv", "kmeans")


def render_gmm(st):
    summary = read_csv(GMM / "tuned" / "results_summary.csv")
    if summary is None:
        st.info(f"Not generated yet: `{_rel(GMM / 'tuned' / 'results_summary.csv')}`. Run `{REGEN['gmm']}`.")
        return
    st.subheader("Baseline vs tuned")
    rows = [r for r in gmm_rows()]
    st.dataframe(_format_comparison(pd.DataFrame(rows)), width="stretch", hide_index=True)
    st.subheader("Baseline: components and covariance search")
    sweep = read_csv(GMM / "baseline" / "component_sweep.csv")
    if sweep is not None:
        st.caption("Validation log-likelihood by number of components (higher is better)")
        st.line_chart(sweep.pivot_table(index="components", columns="covariance",
                                        values="validation_average_log_likelihood"))
        with st.expander("Sweep table"):
            st.dataframe(sweep, width="stretch", hide_index=True)
    st.subheader("Tuned: Optuna trials")
    trials = read_csv(GMM / "tuned" / "tuning_trials.csv")
    if trials is not None:
        st.caption("Pareto-optimal trials trade log-likelihood against silhouette.")
        st.dataframe(trials, width="stretch", hide_index=True)
    left, right = st.columns(2)
    with left:
        _image(st, GMM / "baseline" / "clusters_pca.png", "Baseline clusters (PCA)")
    with right:
        _image(st, GMM / "tuned" / "clusters_pca.png", "Tuned clusters (PCA)")
    sizes = read_csv(GMM / "tuned" / "cluster_sizes.csv")
    if sizes is not None:
        st.caption("Tuned cluster sizes")
        st.bar_chart(sizes.set_index("cluster")["rows"])


# Booking-time columns used to describe K-Means / GMM clusters (original units).
BOOKING_COLUMNS = [
    "lead_time", "adults", "children", "stays_in_week_nights", "stays_in_weekend_nights",
    "arrival_date_month", "market_segment", "distribution_channel", "meal", "country",
    "reserved_room_type", "customer_type", "deposit_type", "total_of_special_requests",
]
REFERENCE_CSV = OUT / "kg_preprocessing_reference.csv"


def reference_profile(algorithm):
    """Cluster profile in original units: rows = clusters, columns = booking columns."""
    if algorithm == "kmeans":
        raw = read_csv(KMEANS / "tuned" / "reference_profile.csv")
        if raw is None:
            return None
        wide = raw.pivot(index="cluster", columns="feature", values="typical_value_or_mean")
    else:
        raw = read_csv(GMM / "tuned" / "reference_cluster_profile.csv", index_col=0)
        if raw is None:
            return None
        wide = raw.T
        wide.index = wide.index.astype(int)
    wide = wide.apply(lambda col: col.map(lambda v: v.strip() if isinstance(v, str) else v))
    return wide


def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def describe_reference_cluster(row, size_text):
    lead, adults, kids = _num(row.get("lead_time")), _num(row.get("adults")), _num(row.get("children"))
    return (
        f"{size_text}. Most common: {row.get('market_segment')} bookings via {row.get('distribution_channel')}, "
        f"meal {row.get('meal')}, room {row.get('reserved_room_type')}, {row.get('customer_type')} customers, "
        f"country {row.get('country')}, deposit {row.get('deposit_type')}. "
        f"Typical lead time {lead:.0f} days, {adults:.1f} adults, {kids:.1f} children."
    )


def cluster_sizes(algorithm):
    path = KMEANS / "tuned" / "cluster_sizes.csv" if algorithm == "kmeans" else GMM / "tuned" / "cluster_sizes.csv"
    sizes = read_csv(path)
    if sizes is None:
        return None
    sizes = sizes.rename(columns={"percent": "share", "percentage": "share"})
    sizes["share"] = sizes["share"] / 100
    return sizes.set_index("cluster")


def posthoc_check(algorithm):
    """Per cluster: cancel rate and share with a Non Refund deposit (descriptive checks only)."""
    reference = read_csv(REFERENCE_CSV, usecols=["is_canceled", "deposit_type", "adr"])
    if reference is None:
        return None
    if algorithm == "kmeans":
        labels = read_csv(KMEANS / "tuned" / "cluster_assignments.csv")
        if labels is None or len(labels) != len(reference):
            return None
        reference["cluster"] = labels.sort_values("row_number")["cluster"].to_numpy()
    else:
        labels = read_csv(GMM / "tuned" / "reference_with_clusters.csv", usecols=["GMM_Cluster"])
        if labels is None or len(labels) != len(reference):
            return None
        reference["cluster"] = labels["GMM_Cluster"].to_numpy()
    reference["non_refund"] = reference["deposit_type"].str.strip().eq("Non Refund")
    table = reference.groupby("cluster").agg(
        Bookings=("is_canceled", "size"), **{"Cancel rate": ("is_canceled", "mean")},
        **{"Non Refund deposit": ("non_refund", "mean")}, **{"Mean ADR": ("adr", "mean")},
    )
    table["Share"] = table["Bookings"] / table["Bookings"].sum()
    return table.reset_index().rename(columns={"cluster": "Cluster"}).round(3)


def _interpret_reference(st, algorithm, label):
    profile = reference_profile(algorithm)
    sizes = cluster_sizes(algorithm)
    if profile is None or sizes is None:
        st.info(f"Not generated yet: run `{REGEN[algorithm]}`.")
        return
    st.markdown(f"**What the tuned {label} clusters mean** (original units; numbers are "
                f"{'means' if algorithm == 'kmeans' else 'medians'}, categories are the most common value).")
    for cluster, row in profile.iterrows():
        share, rows = sizes.loc[cluster, "share"], int(sizes.loc[cluster, "rows"])
        st.markdown(f"**Cluster {cluster}.** " + describe_reference_cluster(row, f"{share:.0%} of bookings ({rows:,})"))
    shown = profile[[c for c in BOOKING_COLUMNS if c in profile.columns]].copy()
    shown.insert(0, "share", sizes["share"].round(3))
    st.dataframe(shown.reset_index().rename(columns={"cluster": "Cluster", "index": "Cluster"}),
                 width="stretch", hide_index=True)

    check = posthoc_check(algorithm)
    if check is not None:
        # These columns are joined after clustering for interpretation only; they were never
        # inputs to the model or to the choice of k.
        st.markdown("**After-the-fact check (descriptive only, never given to the algorithm)**")
        st.dataframe(check, width="stretch", hide_index=True)
        flagged = check[(check["Non Refund deposit"] > 0.8) & (check["Cancel rate"] > 0.8)]
        if not flagged.empty:
            ids = ", ".join(str(int(c)) for c in flagged["Cluster"])
            st.error(
                f"Leakage warning: cluster {ids} is almost entirely Non Refund deposits and almost entirely "
                "canceled. `deposit_type` is one of the inputs of this matrix, and it is tied to the outcome "
                "(Non Refund bookings are nearly all canceled), so this cluster mostly re-discovers cancellation. "
                "The Milestone 1 report excluded DepositType for exactly this reason."
            )


def _interpret_agglomerative(st):
    profiles = read_csv(AGG / "final" / "cluster_profiles.csv")
    st.markdown("**What the Agglomerative clusters mean**")
    if profiles is None:
        st.info(f"Not generated yet: `{_rel(AGG / 'final' / 'cluster_profiles.csv')}`.")
    else:
        for cluster, text in cluster_descriptions(profiles):
            st.markdown(f"**Cluster {cluster}.** {text}")
        st.dataframe(profile_display(profiles), width="stretch", hide_index=True)
        st.caption("Values are in original units (days, currency, counts), not scaled.")

    posthoc = read_csv(AGG / "final" / "posthoc_outcome_summary.csv")
    if posthoc is not None:
        st.markdown("**After-the-fact check (descriptive only)**")
        st.warning(
            "Cancellation was never used to build, tune or pick these clusters. "
            "It is shown only to describe the finished groups."
        )
        view = posthoc[["row_type", "cluster", "n_rows", "share", "cancellation_rate",
                        "mean_BookingChanges", "mean_TotalOfSpecialRequests", "mean_DaysInWaitingList"]].round(3)
        st.dataframe(view, width="stretch", hide_index=True)


def render_interpretation(st):
    st.subheader("What the clusters mean")
    choice = st.radio("Algorithm", ["Agglomerative", "K-Means", "GMM"], horizontal=True, key="interp_algorithm")
    if choice == "Agglomerative":
        _interpret_agglomerative(st)
    elif choice == "K-Means":
        _interpret_reference(st, "kmeans", "K-Means")
    else:
        _interpret_reference(st, "gmm", "GMM")

    st.subheader("Leakage audit (clustering)")
    st.markdown(
        "**Analysis point:** booking creation time. Clusters should describe who books, when and how.\n\n"
        "**All three algorithms:** IsCanceled, ReservationStatus and ReservationStatusDate are not inputs, and no "
        "label was used to choose k, linkage, distance or any other setting.\n\n"
        "**Agglomerative:** also excludes BookingChanges, DaysInWaitingList, AssignedRoomType, DepositType, "
        "Agent, Company, Previous* and the year/week columns. ADR **is** an input (a price known at booking, but "
        "also the regression target). It explains about 12% of the cluster separation, below the team's 30% "
        "limit, and removing it changes the clusters (ARI 0.47).\n\n"
        "**K-Means and GMM:** use the shared 40-column matrix, which **includes `deposit_type`** "
        "(see the warning above)."
    )
    st.subheader("Limitations")
    st.markdown(
        "- Cluster separation is weak for every algorithm (silhouette about 0.12 to 0.18). "
        "Segments overlap rather than forming clear islands.\n"
        "- The selected Agglomerative model is not very stable across samples (mean ARI about 0.44).\n"
        "- The 2-D PCA pictures keep only a small share of the variance, so overlap on screen is expected."
    )


def render():
    """Build the whole page: title, then one tab per section."""
    import streamlit as st

    from src.app.common import set_page_config_once

    set_page_config_once(page_title="Booking segments", layout="wide")
    st.title("Booking segments")
    st.caption("City Hotel (H2) clustering: K-Means, Agglomerative and GMM, before and after tuning")
    # The tab list and the branches below are index-aligned; keep both in the same order.
    tabs = st.tabs(["Overview", "Algorithm comparison", "Agglomerative", "K-Means", "GMM", "Interpretation",
                    "Try a booking"])
    with tabs[0]:
        render_overview(st)
    with tabs[1]:
        render_comparison(st)
    with tabs[2]:
        render_agglomerative(st)
    with tabs[3]:
        render_kmeans(st)
    with tabs[4]:
        render_gmm(st)
    with tabs[5]:
        render_interpretation(st)
    with tabs[6]:
        from src.app.clustering_live import render_live

        render_live(st)
