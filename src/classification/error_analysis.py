"""Feature importance and error analysis of the selected model (Member A, Milestone 2, T9).

The selected model is the Optuna-tuned XGBoost (T8, comparison_optuna/selection.json),
fitted on the TRAINING set only, with the cutoff chosen on the VALIDATION set.

1. Feature importance
     - gain: how much each input reduced the loss inside the trees (XGBoost total gain),
       with the one-hot columns added back to their source column
     - permutation: how much the validation PR-AUC drops when one source column is shuffled
       (model-agnostic; measured on the validation set, never the test set)
2. Error analysis on the test set, at the chosen cutoff
     - the four outcomes (TP, FP, FN, TN) by booking segment
     - what missed cancellations (FN) and false alarms (FP) look like
     - the most confident mistakes
   The model and the cutoff were fixed before the test set was used, so these results are
   reported only; they change no choice.

Run from the repo root:   python -m src.classification.error_analysis
Outputs: outputs/classification/error_analysis/
"""
import json

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.classification.threshold import best_f1_threshold, load_tuned_pipeline
from src.data.eda import BLUE, GRAY, ORANGE, _save, plt
from src.data.loader import PROJECT_ROOT, load_config
from src.data.split import load_classification_split

MODEL = "xgboost"
OUTCOMES = ["TP", "FP", "FN", "TN"]
SEGMENT_COLUMNS = ["MarketSegment", "CustomerType", "DistributionChannel", "lead_time_band"]
LEAD_TIME_BANDS = [-1, 7, 30, 90, 180, 365, np.inf]
LEAD_TIME_LABELS = ["0-7", "8-30", "31-90", "91-180", "181-365", "366+"]
PROFILE_COLUMNS = ["LeadTime", "ADR", "StaysInWeekNights", "StaysInWeekendNights", "Adults"]
# mostly-zero columns: a median would be 0 for every group, so their share is reported instead
SHARE_COLUMNS = {"share_previous_cancellation": ("PreviousCancellations", 0),
                 "share_repeated_guest": ("IsRepeatedGuest", 0)}
ERROR_COLUMNS = ["LeadTime", "MarketSegment", "DistributionChannel", "CustomerType", "Agent",
                 "ArrivalDateMonth", "ADR", "PreviousCancellations"]
MIN_SEGMENT_SIZE = 50


def source_column(name, categorical):
    """One-hot column name -> the source column it came from ('MarketSegment_Groups' ->
    'MarketSegment'). Numeric and engineered columns map to themselves."""
    for col in categorical:
        if name.startswith(f"{col}_"):
            return col
    return name


def gain_importance(pipeline, categorical):
    """Share of the total XGBoost gain per source column (sums to 1)."""
    names = pipeline.named_steps["prep"].get_feature_names_out()
    scores = pipeline.named_steps["model"].get_booster().get_score(importance_type="total_gain")
    gain = pd.Series({names[int(k[1:])]: v for k, v in scores.items()})
    grouped = gain.groupby([source_column(n, categorical) for n in gain.index]).sum()
    return (grouped / grouped.sum()).sort_values(ascending=False)


def outcome_labels(y_true, pred):
    """TP / FP / FN / TN for every booking."""
    y_true, pred = np.asarray(y_true), np.asarray(pred)
    return np.select([(y_true == 1) & (pred == 1), (y_true == 0) & (pred == 1),
                      (y_true == 1) & (pred == 0)], ["TP", "FP", "FN"], "TN")


def segment_table(frame, columns, min_size=MIN_SEGMENT_SIZE):
    """Per segment: size, true and predicted cancel rate, precision, recall, and the share of
    real cancellations missed (FN rate) and of kept bookings flagged (FP rate)."""
    rows = []
    for col in columns:
        for value, g in frame.groupby(col, observed=True):
            if len(g) < min_size:
                continue
            c = g["outcome"].value_counts()
            tp, fp, fn, tn = (int(c.get(k, 0)) for k in OUTCOMES)
            rows.append({
                "segment": col, "value": str(value), "n": len(g),
                "cancel_rate": (tp + fn) / len(g),
                "predicted_cancel_rate": (tp + fp) / len(g),
                "precision": tp / (tp + fp) if tp + fp else np.nan,
                "recall": tp / (tp + fn) if tp + fn else np.nan,
                "fn_rate": fn / (tp + fn) if tp + fn else np.nan,
                "fp_rate": fp / (fp + tn) if fp + tn else np.nan,
                "error_rate": (fp + fn) / len(g),
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            })
    return pd.DataFrame(rows)


def outcome_profiles(frame, columns=PROFILE_COLUMNS):
    """Median of each numeric column per outcome, the share of bookings with a previous
    cancellation / a repeated guest, and the mean predicted probability."""
    groups = frame.groupby("outcome")
    table = groups[columns].median()
    for name, (col, above) in SHARE_COLUMNS.items():
        if col in frame:
            table[name] = groups[col].apply(lambda s: (s > above).mean())
    table["mean_probability"] = frame.groupby("outcome")["probability"].mean()
    table["n"] = frame["outcome"].value_counts()
    return table.reindex(OUTCOMES)


def confident_errors(frame, k=10):
    """The k false alarms with the highest probability and the k missed cancellations with
    the lowest probability."""
    fp = frame[frame["outcome"] == "FP"].nlargest(k, "probability")
    fn = frame[frame["outcome"] == "FN"].nsmallest(k, "probability")
    return pd.concat([fp, fn])[["outcome", "probability", *ERROR_COLUMNS]]


def plot_importance(table, path):
    """Gain share and permutation drop side by side, sorted by permutation drop."""
    table = table.sort_values("permutation_drop")
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5), sharey=True)
    y = np.arange(len(table))
    axes[0].barh(y, table["gain_share"], color=GRAY)
    axes[0].set_title("XGBoost gain share (training set)")
    axes[0].set_xlabel("share of total gain")
    axes[1].barh(y, table["permutation_drop"], xerr=table["permutation_std"], color=BLUE)
    axes[1].set_title("Drop in validation PR-AUC when shuffled")
    axes[1].set_xlabel("PR-AUC drop (mean of 5 shuffles)")
    axes[0].set_yticks(y, table.index)
    fig.suptitle("Which booking fields the selected XGBoost relies on", fontweight="bold")
    _save(fig, path.parent, path.name)


def plot_probabilities(frame, threshold, path):
    """Predicted probability for canceled vs not canceled test bookings, with the cutoff."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bins = np.linspace(0, 1, 41)
    ax.hist(frame.loc[frame["y"] == 0, "probability"], bins=bins, alpha=0.6, color=GRAY,
            label="not canceled")
    ax.hist(frame.loc[frame["y"] == 1, "probability"], bins=bins, alpha=0.6, color=BLUE,
            label="canceled")
    ax.axvline(threshold, color=ORANGE, linewidth=2, label=f"cutoff {threshold:.3f}")
    ax.set_xlabel("predicted probability of cancellation")
    ax.set_ylabel("test bookings")
    ax.set_title("Test set: grey right of the cutoff = false alarms, blue left = missed cancellations")
    ax.legend()
    _save(fig, path.parent, path.name)


def plot_segment_errors(segments, path):
    """Missed-cancellation rate and false-alarm rate for each market segment and lead-time band."""
    show = segments[segments["segment"].isin(["MarketSegment", "lead_time_band"])].copy()
    show["label"] = show["segment"].str.replace("lead_time_band", "lead time") + ": " + show["value"]
    show = show.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(show) + 1.5))
    y = np.arange(len(show))
    ax.barh(y + 0.2, show["fn_rate"], height=0.4, color=BLUE, label="missed cancellations (FN / canceled)")
    ax.barh(y - 0.2, show["fp_rate"], height=0.4, color=ORANGE, label="false alarms (FP / not canceled)")
    ax.set_yticks(y, [f"{l}  (n={n})" for l, n in zip(show["label"], show["n"])])
    ax.set_xlim(0, 1)
    ax.set_xlabel("rate on the test set")
    ax.set_title("Where the selected XGBoost makes its mistakes")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12 * 12 / (len(show) + 3)), ncol=2, frameon=False)
    _save(fig, path.parent, path.name)


def selection_threshold(out_root, y_val, val_proba):
    """Cutoff from T8 (comparison_optuna/selection.json); recomputed on validation if missing."""
    path = out_root / "comparison_optuna" / "selection.json"
    if path.exists():
        return float(json.loads(path.read_text(encoding="utf-8"))["threshold"])
    return best_f1_threshold(y_val, val_proba)[0]


def format_summary(importance, segments, profiles, counts, threshold):
    top = importance.sort_values("permutation_drop", ascending=False)
    seg = segments[segments["n"] >= 200]
    lines = [
        "Feature importance and error analysis: selected XGBoost (Optuna), strict features",
        "=" * 82,
        f"Fitted on the training set; cutoff {threshold:.4f} chosen on validation (max F1).",
        "",
        "Most important fields (drop in validation PR-AUC when the field is shuffled):",
    ]
    for name, r in top.head(8).iterrows():
        lines.append(f"  {name:<28} {r['permutation_drop']:.4f} +/- {r['permutation_std']:.4f}"
                     f"   gain share {r['gain_share']:.3f}")
    lines += ["", "Test set outcomes at the cutoff: " + ", ".join(f"{k} {counts[k]}" for k in OUTCOMES), ""]
    lines.append("Segments (n >= 200) that miss the most cancellations (FN rate):")
    for _, r in seg.nlargest(5, "fn_rate").iterrows():
        lines.append(f"  {r['segment'] + '=' + r['value']:<36} n={r['n']:<5} cancel rate {r['cancel_rate']:.2f}"
                     f"  FN rate {r['fn_rate']:.2f}")
    lines.append("Segments (n >= 200) with the most false alarms (FP rate):")
    for _, r in seg.nlargest(5, "fp_rate").iterrows():
        lines.append(f"  {r['segment'] + '=' + r['value']:<36} n={r['n']:<5} cancel rate {r['cancel_rate']:.2f}"
                     f"  FP rate {r['fp_rate']:.2f}")
    lines += ["", "Median profile per outcome:", profiles.round(3).to_string(), "",
              "The model and cutoff were fixed before the test set was used; these results change no choice."]
    return "\n".join(lines)


def run_error_analysis():
    config = load_config()
    seed = config["seed"]
    out_root = PROJECT_ROOT / config["classification"]["output_dir"]
    out_dir = out_root / "error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    categorical = config["classification"]["features"]["strict"]["categorical"]

    X_train, X_val, X_test, y_train, y_val, y_test = load_classification_split("strict", config)
    pipeline = load_tuned_pipeline(MODEL, config, tuning_dir=out_root / "tuning_optuna")
    pipeline.fit(X_train, y_train)
    val_proba = pipeline.predict_proba(X_val)[:, 1]
    threshold = selection_threshold(out_root, y_val, val_proba)

    # 1. importance: gain (from training) and permutation (on validation)
    perm = permutation_importance(pipeline, X_val, y_val, scoring="average_precision",
                                  n_repeats=5, random_state=seed, n_jobs=1)
    importance = pd.DataFrame({"permutation_drop": perm.importances_mean,
                               "permutation_std": perm.importances_std}, index=X_val.columns)
    # outer join: the engineered columns (total_nights, total_guests, has_company) have a gain
    # share but no permutation score, because shuffling works on the source columns
    importance = importance.join(gain_importance(pipeline, categorical).rename("gain_share"),
                                 how="outer").fillna({"gain_share": 0.0})
    importance.index.name = "feature"
    importance.sort_values("permutation_drop", ascending=False).to_csv(out_dir / "feature_importance.csv")
    plot_importance(importance.dropna(subset=["permutation_drop"]), out_dir / "feature_importance.png")

    # 2. errors on the test set at the fixed cutoff
    test_proba = pipeline.predict_proba(X_test)[:, 1]
    frame = X_test.copy()
    frame["y"] = np.asarray(y_test)
    frame["probability"] = test_proba
    frame["outcome"] = outcome_labels(frame["y"], test_proba >= threshold)
    frame["lead_time_band"] = pd.cut(frame["LeadTime"], LEAD_TIME_BANDS, labels=LEAD_TIME_LABELS)
    counts = frame["outcome"].value_counts().reindex(OUTCOMES, fill_value=0)

    segments = segment_table(frame, SEGMENT_COLUMNS)
    segments.to_csv(out_dir / "error_by_segment.csv", index=False)
    profiles = outcome_profiles(frame)
    profiles.to_csv(out_dir / "outcome_profiles.csv")
    confident_errors(frame).to_csv(out_dir / "confident_errors.csv", index=False)
    plot_probabilities(frame, threshold, out_dir / "probability_distribution_test.png")
    plot_segment_errors(segments, out_dir / "error_by_segment.png")

    summary = format_summary(importance.dropna(subset=["permutation_drop"]), segments, profiles,
                             counts, threshold)
    (out_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    print("saved:", out_dir)
    return importance, segments, profiles


if __name__ == "__main__":
    run_error_analysis()
