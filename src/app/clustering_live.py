"""'Try a booking' tab of the clustering page: assign one new booking to a segment.

The booking is encoded with the same preprocessing as training and given to the saved model:
K-Means and GMM (src/clustering/live_cluster.py) or Agglomerative, which assigns the nearest segment
center (src/clustering/live_agglomerative.py). Nothing is trained here.
"""
import datetime as dt

import pandas as pd

from src.clustering import live_agglomerative as la
from src.clustering import live_cluster as lc

LABELS = {
    "lead_time": "Typical lead time (days)", "adults": "Adults", "children": "Children",
    "stays_in_week_nights": "Week nights", "stays_in_weekend_nights": "Weekend nights",
    "arrival_date_month": "Arrival month", "market_segment": "Market segment",
    "distribution_channel": "Distribution channel", "meal": "Meal", "country": "Country",
    "reserved_room_type": "Room type", "customer_type": "Customer type",
    "deposit_type": "Deposit type", "total_of_special_requests": "Special requests",
}


def _show(value):
    """A profile value for display: numbers rounded, text as is."""
    try:
        return f"{float(value):.1f}"
    except (TypeError, ValueError):
        return str(value)


# Maps saved profile column names (written by the agglomerative pipeline) to UI labels.
AGGLOMERATIVE_PROFILE = {
    "share": "Share of bookings", "mean_LeadTime": "Mean lead time (days)", "mean_ADR": "Mean ADR",
    "mean_Adults": "Mean adults", "mean_TotalNights": "Mean nights",
    "share_HasChildren": "Share with children", "share_HasWeekendNight": "Share with a weekend night",
    "top_ArrivalDateMonth": "Most common month", "top_Meal": "Most common meal",
    "top_MarketSegment": "Most common market segment", "top_ReservedRoomType": "Most common room",
    "top_CustomerType": "Most common customer type", "top_Country": "Most common country",
}


def _agglomerative_profile(cluster):
    """Typical booking of one agglomerative segment (from the saved final profile table), or None."""
    path = la.PROJECT_ROOT / "outputs" / "Clustering" / "agglomerative" / "final" / "cluster_profiles.csv"
    if not path.exists():
        return None
    table = pd.read_csv(path)
    # cluster_profiles.csv also contains overall/dataset rows, hence the row_type filter.
    row = table[(table["row_type"] == "cluster") & (table["cluster"] == cluster)]
    if row.empty:
        return None
    row = row.iloc[0]
    return {label: row[column] for column, label in AGGLOMERATIVE_PROFILE.items() if column in row}


def _agglomerative_form(st):
    """The booking form of the Agglomerative model; returns the booking dict once submitted, else None."""
    try:
        prep, _ = la.load_bundles()
    except Exception as error:  # noqa: BLE001
        st.error(f"Could not load the agglomerative artifacts: {error}")
        return None
    options = la.form_options(prep)
    with st.form("live_agglomerative_form"):
        c1, c2, c3 = st.columns(3)
        month = c1.selectbox("Arrival month", la.MONTH_NAMES, index=6)
        lead_time = c2.number_input("Lead time (days before arrival)", 0, 700, 60)
        adr = c3.number_input("Nightly rate (ADR)", 0.0, 1000.0, 100.0, step=5.0)
        c1, c2, c3 = st.columns(3)
        week_nights = c1.number_input("Week nights", 0, 30, 2)
        weekend_nights = c2.number_input("Weekend nights", 0, 30, 1)
        adults = c3.number_input("Adults", 1, 10, 2)
        c1, c2 = st.columns(2)
        children = c1.number_input("Children", 0, 10, 0)
        babies = c2.number_input("Babies", 0, 5, 0)
        c1, c2, c3 = st.columns(3)
        country = c1.selectbox("Country", options["country"] + ["Other country"])
        market = c2.selectbox("Market segment", options["market_segment"])
        meal = c3.selectbox("Meal", options["meal"])
        c1, c2 = st.columns(2)
        room = c1.selectbox("Reserved room type", options["reserved_room_type"])
        customer = c2.selectbox("Customer type", options["customer_type"])
        st.caption("This model clusters on the nightly rate (ADR), the number of nights, guests, month, "
                   "country and the booking type. It does not use deposit, special requests or the "
                   "distribution channel.")
        submitted = st.form_submit_button("Find the segment", type="primary")
    if not submitted:
        return None
    # The live encoder expects at least one night; reject the empty-stay form before encoding.
    if week_nights + weekend_nights < 1:
        st.error("A booking needs at least one night.")
        return None
    return {"lead_time": lead_time, "adr": adr, "adults": adults, "children": children, "babies": babies,
            "weekend_nights": weekend_nights, "week_nights": week_nights, "arrival_month": month,
            "meal": meal, "market_segment": market, "reserved_room_type": room, "customer_type": customer,
            "country": "" if country == "Other country" else country}


def _render_agglomerative(st):
    booking = _agglomerative_form(st)
    if booking is None:
        return
    try:
        result = la.assign(booking)
    except Exception as error:  # noqa: BLE001
        st.error(f"Could not assign the booking: {error}")
        return
    cluster = result["cluster"]
    st.success(f"Segment {cluster}  (Agglomerative, {result['linkage']} linkage, {result['metric']} distance, "
               f"k = {result['k']})")
    profile = _agglomerative_profile(cluster)
    if profile:
        shown = {k: (f"{v:.0%}" if k.startswith(("Share",)) else _show(v)) for k, v in profile.items()}
        st.markdown("**Typical booking in this segment**")
        st.dataframe({"Feature": list(shown), "Typical value": list(shown.values())},
                     hide_index=True, width="stretch")
    st.markdown("**Distance to each segment centre** (smaller is closer)")
    st.bar_chart({f"Segment {i}": d for i, d in result["distances"].items()})
    ordered = sorted(result["distances"].values())
    # Distances are all computed from the same weighted feature vector; a gap below 10% of
    # the nearest distance is only a rough visual warning that the choice is borderline.
    if len(ordered) > 1 and ordered[1] - ordered[0] < 0.1 * ordered[0]:
        st.caption("The two closest centres are almost equally far away, so this booking sits on the "
                   "border between two segments.")
    st.caption("Hierarchical clustering has no predict step. As in the project's pipeline, a new booking gets "
               "the segment of the nearest centre (the median of each segment). This agrees with the tree "
               "cut on the bookings the tree was built from. Segments overlap (silhouette about 0.12 to "
               "0.18), so read the result as the nearest description, not a hard class.")


def render_live(st):
    st.subheader("Which segment does a new booking belong to?")
    st.caption(
        "Fill in a booking as it looks when it is made. It is encoded with the same preprocessing as the "
        "training data and given to the saved model, which returns the nearest segment. Nothing is "
        "retrained. The segment numbers match the cluster tables on the other tabs only when the same "
        "version (tuned or baseline) is used.")

    # K-Means/GMM expose baseline and tuned versions independently. Agglomerative has a
    # single deployed artifact selected by the pipeline, so it is listed once when available.
    models = {algorithm: lc.available_versions(algorithm) for algorithm in ("K-Means", "GMM")}
    usable = [a for a, versions in models.items() if versions]
    if la.is_available():
        usable.append("Agglomerative")
    if not usable:
        st.info("No saved clustering model found. Create them first:")
        st.code("python src/clustering/kmeans/kmeans_tuned.py\n"
                "python src/clustering/gmm/gmm_tuned.py\n"
                + la.REGENERATE, language="bash")
        return
    missing = [a for a in ("K-Means", "GMM", "Agglomerative") if a not in usable]
    if missing:
        st.caption("Not available yet (model files missing): " + ", ".join(missing))
    left, right = st.columns(2)
    algorithm = left.radio("Algorithm", usable, horizontal=True)
    if algorithm == "Agglomerative":
        _render_agglomerative(st)
        return
    try:
        encoder = lc.get_encoder()
    except Exception as error:  # noqa: BLE001  (show the reason instead of a stack trace)
        st.error(f"Could not prepare the booking encoder from data/H2.csv: {error}")
        return
    options = lc.form_options(encoder)
    version = right.radio("Model version", models[algorithm], horizontal=True)

    with st.form("live_cluster_form"):
        c1, c2, c3 = st.columns(3)
        arrival = c1.date_input("Arrival date", dt.date.today() + dt.timedelta(days=60))
        lead_time = c2.number_input("Lead time (days before arrival)", 0, 700, 60)
        special = c3.number_input("Special requests", 0, 5, 0)
        c1, c2, c3 = st.columns(3)
        adults = c1.number_input("Adults", 1, 10, 2)
        children = c2.number_input("Children", 0, 10, 0)
        babies = c3.number_input("Babies", 0, 5, 0)
        c1, c2, c3 = st.columns(3)
        country = c1.selectbox("Country", options["country"] + ["Other country"])
        market = c2.selectbox("Market segment", options["market_segment"])
        channel = c3.selectbox("Distribution channel", options["distribution_channel"])
        c1, c2, c3 = st.columns(3)
        meal = c1.selectbox("Meal", options["meal"])
        room = c2.selectbox("Reserved room type", options["reserved_room_type"])
        customer = c3.selectbox("Customer type", options["customer_type"])
        deposit = st.selectbox("Deposit type", options["deposit_type"])
        st.caption("Deposit type is one of the inputs the clustering models were trained on, so it is asked "
                   "here. See the leakage note on the Interpretation tab.")
        submitted = st.form_submit_button("Find the segment", type="primary")
    if not submitted:
        return

    booking = {"arrival_date": arrival, "lead_time": lead_time, "adults": adults, "children": children,
               "babies": babies, "special_requests": special,
               "country": "" if country == "Other country" else country, "meal": meal,
               "market_segment": market, "distribution_channel": channel, "reserved_room_type": room,
               "customer_type": customer, "deposit_type": deposit}
    try:
        result = lc.assign(booking, algorithm, version, encoder)
    except Exception as error:  # noqa: BLE001
        st.error(f"Could not assign the booking: {error}")
        return

    cluster = result["cluster"]
    summary = lc.segment_summary(algorithm, version, cluster)
    st.success(f"Segment {cluster}  ({algorithm}, {version} model)")
    if summary["share"] is not None:
        st.write(f"This segment holds {summary['share']:.0%} of all bookings ({summary['rows']:,}).")
    if summary["profile"]:
        shown = {LABELS[k]: _show(v) for k, v in summary["profile"].items() if k in LABELS}
        st.markdown("**Typical booking in this segment**")
        st.dataframe({"Feature": list(shown), "Typical value": list(shown.values())},
                     hide_index=True, width="stretch")
    else:
        st.caption("The segment profile file was not found next to this model, so only the number is shown.")

    if "probabilities" in result:
        st.markdown("**How sure is the model?** Probability of each segment")
        st.bar_chart({f"Segment {i}": p for i, p in result["probabilities"].items()})
        st.caption("A Gaussian mixture in 40 dimensions is usually very confident, so the top segment often "
                   "shows close to 100%. That is a property of the model, not a guarantee that the booking "
                   "is a clear-cut member.")
    else:
        st.markdown("**Distance to each segment centre** (smaller is closer)")
        st.bar_chart({f"Segment {i}": d for i, d in result["distances"].items()})
        ordered = sorted(result["distances"].values())
        if len(ordered) > 1 and ordered[1] - ordered[0] < 0.1 * ordered[0]:
            st.caption("The two closest centres are almost equally far away, so this booking sits on the "
                       "border between two segments.")
    st.caption("Segments overlap (silhouette about 0.12 to 0.18), so treat the result as the nearest "
               "description, not a hard class.")
