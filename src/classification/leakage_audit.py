"""Final leakage audit evidence for the classification task (Member A, Milestone 2, T14).

Prediction point: the moment the booking is created. This script measures the evidence
behind the column decisions in reports/classification_leakage_audit.md and checks that the
workflow keeps every fitted step away from the validation and test data.

    1. Single-column check: each candidate column on its own, fitted on train and scored on
       validation. A column that predicts IsCanceled almost perfectly by itself is a leak signal.
    2. Injection check: the strict features plus one dropped column (untuned XGBoost, fitted on
       train, scored on validation). It shows how much each dropped column would inflate scores.
    3. Repeated bookings: validation and test rows whose strict features exactly match a
       training row (a data description only; no model is scored on the test set).
    4. Process checks: split, duplicates, feature lists, what each pipeline step is fitted on,
       and the selection rules.

The test set is never scored here. Outputs go to outputs/classification/leakage_audit/.

Run:  python -m src.classification.leakage_audit
"""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from src.classification.baseline import baseline_models
from src.classification.pipeline import build_pipeline
from src.data.cleaning import clean_classification
from src.data.eda import BLUE, GRAY, MONTHS, ORANGE, _save, plt
from src.data.loader import PROJECT_ROOT, get_features, load_all_models, load_config
from src.data.split import make_split
from src.features.booking_features import BookingFeatures
from src.Preprocessing.Classification import build_preprocessor, get_column_groups

TARGET = "IsCanceled"
# columns removed from the features because their value is only known after booking time
DROPPED = ["ReservationStatus", "ReservationStatusDate", "AssignedRoomType", "BookingChanges",
           "DaysInWaitingList", "RequiredCarParkingSpaces"]
STATUS_GAP = "StatusDateMinusArrival"  # days from arrival to ReservationStatusDate
ROOM_CHANGED = "RoomChanged"            # 1 if AssignedRoomType differs from ReservedRoomType
# the columns added one at a time to the strict features in check 2
INJECTED = ["ReservationStatus", STATUS_GAP, "AssignedRoomType", "BookingChanges",
            "DaysInWaitingList", "RequiredCarParkingSpaces"]
STATUS_COLORS = {"strict": BLUE, "relaxed only": GRAY, "dropped": ORANGE,
                 "derived from dropped": ORANGE}
MEMBER_A_MODELS = ["logistic_regression", "gaussian_nb", "xgboost"]


# ----------------------------------------------------------------------------- columns
def add_probe_columns(df):
    """Two columns derived from dropped ones, to show what they would leak:
    the days between arrival and the final status date, and whether the room was changed."""
    df = df.copy()
    # build the arrival date from its three columns ("July" -> 7)
    month = df["ArrivalDateMonth"].map({m: i for i, m in enumerate(MONTHS, start=1)})
    arrival = pd.to_datetime(pd.DataFrame({"year": df["ArrivalDateYear"], "month": month,
                                           "day": df["ArrivalDateDayOfMonth"]}), errors="coerce")
    status_date = pd.to_datetime(df["ReservationStatusDate"], errors="coerce")
    df[STATUS_GAP] = (status_date - arrival).dt.days
    df[ROOM_CHANGED] = (df["AssignedRoomType"] != df["ReservedRoomType"]).astype(int)
    return df


def column_status(column, config):
    """Where a column stands in the audit: strict, relaxed only, dropped, or derived from dropped."""
    strict_numeric, strict_categorical = get_features("strict", config)
    extra = config["classification"]["features"]["relaxed_extra"]
    if column in strict_numeric + strict_categorical:
        return "strict"
    if column in extra["numeric"] + extra["categorical"]:
        return "relaxed only"
    if column in DROPPED:
        return "dropped"
    return "derived from dropped"


def candidate_columns(df):
    """Every column except the target."""
    return [c for c in df.columns if c != TARGET]


# ----------------------------------------------------------------------------- 1. single column
def category_rate_scores(train_column, y_train, other_column, smoothing=20):
    """Score each row by the training cancel rate of its category, pulled towards the
    overall rate for small categories. Categories never seen in training get the overall rate.

    Smoothed rate = (cancellations + 20 x overall rate) / (bookings + 20), so a category with
    only 3 bookings can't get a rate of exactly 0 or 1 by luck."""
    base = y_train.mean()
    stats = y_train.groupby(train_column.astype(str).to_numpy()).agg(["sum", "count"])
    rate = (stats["sum"] + smoothing * base) / (stats["count"] + smoothing)
    return other_column.astype(str).map(rate).fillna(base).to_numpy()


def single_column_scores(train, val, column, seed=42):
    """Validation ROC-AUC and PR-AUC of one column alone. Numbers: a depth-4 tree.
    Categories: their training cancel rate. Both are fitted on the training rows only."""
    if pd.api.types.is_numeric_dtype(train[column]):
        fill = train[column].median()
        tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=50, random_state=seed)
        tree.fit(train[[column]].fillna(fill), train[TARGET])
        scores = tree.predict_proba(val[[column]].fillna(fill))[:, 1]
    else:
        scores = category_rate_scores(train[column], train[TARGET], val[column])
    return roc_auc_score(val[TARGET], scores), average_precision_score(val[TARGET], scores)


def single_column_table(train, val, config, seed=42):
    """single_column_scores for every column, strongest first."""
    rows = []
    for column in candidate_columns(train):
        roc, pr = single_column_scores(train, val, column, seed)
        rows.append({"column": column, "status": column_status(column, config),
                     "val_roc_auc": roc, "val_pr_auc": pr})
    return pd.DataFrame(rows).sort_values("val_roc_auc", ascending=False, ignore_index=True)


# ----------------------------------------------------------------------------- 2. injection
def injection_pipeline(extra, numeric, config, seed=42):
    """Untuned XGBoost on the strict features, plus one extra column when `extra` is given.

    The strict columns go through the project's own preprocessing, unchanged.
    The extra column gets its own small encoder:
        number   -> fill missing values with the median
        category -> fill missing with the most frequent value, then one-hot encode
    ColumnTransformer sends each group of columns to its own encoder and joins the results."""
    model = baseline_models(seed)["xgboost"][0]
    if extra is None:
        return build_pipeline(model, "strict", scale=False, config=config)
    if numeric:
        encoder = SimpleImputer(strategy="median")
    else:
        encoder = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01,
                                                     sparse_output=False))])

    def strict_columns(X):
        # every column except the extra one (this list is read when the pipeline is fitted,
        # after BookingFeatures has added total_nights, total_guests and has_company)
        return [c for c in X.columns if c != extra]

    prep = ColumnTransformer([
        ("strict", build_preprocessor("strict", scale=False, config=config), strict_columns),
        ("extra", encoder, [extra]),
    ])
    return Pipeline([("features", BookingFeatures()), ("prep", prep), ("model", model)])


def injection_table(train, val, config, columns=INJECTED, seed=42):
    """Validation scores of strict features alone, then strict + each dropped column."""
    numeric_cols, categorical_cols = get_features("strict", config)
    strict = numeric_cols + categorical_cols
    rows = []
    for extra in [None, *columns]:          # None = strict alone (the reference row)
        if extra is None:
            used = strict
            numeric = False
        else:
            used = strict + [extra]
            numeric = pd.api.types.is_numeric_dtype(train[extra])
        pipeline = injection_pipeline(extra, numeric, config, seed)
        pipeline.fit(train[used], train[TARGET])
        scores = pipeline.predict_proba(val[used])[:, 1]
        rows.append({"features": "strict only" if extra is None else f"strict + {extra}",
                     "added_column": extra or "", "val_roc_auc": roc_auc_score(val[TARGET], scores),
                     "val_pr_auc": average_precision_score(val[TARGET], scores)})
    table = pd.DataFrame(rows)
    table["pr_auc_gain"] = table["val_pr_auc"] - table.loc[0, "val_pr_auc"]   # row 0 = strict alone
    return table


# ----------------------------------------------------------------------------- 3. repeated rows
def repeated_rows(train, other, columns):
    """How many rows of `other` have exactly the same feature values as some training row,
    and how often their label matches the majority label of those training rows."""
    # cancel rate of every distinct feature combination in the training set
    known = (train.groupby(columns, dropna=False)[TARGET].mean()
             .rename("train_rate").reset_index())
    # look each row of `other` up in that table; no match -> train_rate is empty (NaN)
    merged = other[columns + [TARGET]].merge(known, on=columns, how="left")
    seen = merged["train_rate"].notna()
    if seen.any():
        majority = (merged.loc[seen, "train_rate"] >= 0.5).astype(int)   # what training says
        agreement = (majority == merged.loc[seen, TARGET]).mean()
    else:
        agreement = float("nan")
    return {"rows": len(other), "repeated_rows": int(seen.sum()),
            "share_repeated": float(seen.mean()), "label_agreement": float(agreement)}


# ----------------------------------------------------------------------------- 4. process checks
def _check(name, passed, detail):
    """One row of the checks table."""
    return {"check": name, "passed": bool(passed), "detail": detail}


def process_checks(cleaned, parts, config, out_root, seed=42):
    """13 yes/no checks that every fitted step only sees training data."""
    train, val, test = parts
    checks = []
    ids = [set(p.index) for p in parts]
    checks.append(_check(
        "Train, validation and test share no rows",
        not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]),
        f"{len(train)} / {len(val)} / {len(test)} rows"))
    checks.append(_check(
        "The three parts cover every cleaned row exactly once",
        sum(map(len, parts)) == len(cleaned) and set().union(*ids) == set(cleaned.index),
        f"{len(cleaned)} cleaned rows"))
    rates = [p[TARGET].mean() for p in parts]
    checks.append(_check("Stratified split: same cancel rate in every part",
                         max(rates) - min(rates) < 0.005, " / ".join(f"{r:.3f}" for r in rates)))
    checks.append(_check("No exact duplicate rows remain before the split",
                         cleaned.duplicated().sum() == 0, "duplicates removed by clean_classification"))
    limits = config["classification"]["cleaning"]["outlier_limits"]
    checks.append(_check("Outlier limits are fixed numbers, not learned from the data",
                         all(isinstance(v, (int, float)) for v in limits.values()),
                         ", ".join(f"{k} {v}" for k, v in limits.items())))

    numeric_cols, categorical_cols = get_features("strict", config)
    strict = numeric_cols + categorical_cols
    extra = config["classification"]["features"]["relaxed_extra"]
    banned = set(DROPPED) | set(extra["numeric"] + extra["categorical"]) | {TARGET}
    checks.append(_check("Strict features exclude dropped, relaxed-only and target columns",
                         not banned & set(strict), f"{len(strict)} strict columns"))

    # fit on two different sets: if the output is the same, the step learned nothing from data
    fit_on_train = BookingFeatures().fit(train[strict]).transform(val[strict])
    fit_on_val = BookingFeatures().fit(val[strict]).transform(val[strict])
    checks.append(_check("BookingFeatures learns nothing from the data",
                         fit_on_train.equals(fit_on_val), "same output when fitted on train or validation"))

    # fit only the first two steps (features + prep) on train, then compare the scaler's
    # means with the training means and with the means of all the data
    prep = Pipeline(build_pipeline(LogisticRegression(), "strict", scale=True, config=config).steps[:2])
    prep.fit(train[strict], train[TARGET])
    _, plain, _ = get_column_groups("strict", config)
    scaler = prep.named_steps["prep"].named_transformers_["numeric"].named_steps["scale"]
    built_train = BookingFeatures().transform(train[strict])[plain].mean().to_numpy()
    built_all = BookingFeatures().transform(cleaned[strict])[plain].mean().to_numpy()
    checks.append(_check("Scaler statistics come from the training rows only",
                         np.allclose(scaler.mean_, built_train) and not np.allclose(scaler.mean_, built_all),
                         f"{len(plain)} scaled columns match the training means, not the all-data means"))

    from src.classification.lda import build_variant
    steps = list(build_variant("pca_lda", 10, seed, config).named_steps)
    checks.append(_check("PCA and LDA are pipeline steps fitted after preprocessing",
                         steps == ["features", "prep", "reducer", "model"], " -> ".join(steps)))

    tuning_text = ""
    for name in MEMBER_A_MODELS:
        path = out_root / "tuning_optuna" / f"{name}_best.json"
        if path.exists():
            tuning_text += path.read_text(encoding="utf-8").lower()
    checks.append(_check("Tuning outputs hold CV and validation scores only (no test scores)",
                         tuning_text != "" and "test" not in tuning_text,
                         "tuning_optuna/*_best.json, optimised on 5-fold CV PR-AUC on train"))

    selection_path = out_root / "comparison_optuna" / "selection.json"
    if selection_path.exists():
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        checks.append(_check("Model selection uses CV and validation only",
                             "test set is not used" in selection["criterion"].lower(),
                             "rule in comparison_optuna/selection.json"))
        checks.append(_check("Decision cutoff is chosen on validation",
                             "validation" in selection["threshold_rule"],
                             f"{selection['threshold_rule']}: {selection['threshold']:.3f}"))
        checks.append(_check("The selected model uses the strict features",
                             selection["feature_set"] == "strict", selection["feature_set"]))
    return pd.DataFrame(checks)


# ----------------------------------------------------------------------------- outputs
def plot_single_column(table, out_dir):
    table = table.sort_values("val_roc_auc")
    fig, ax = plt.subplots(figsize=(8, 9))
    ax.barh(table["column"], table["val_roc_auc"], color=table["status"].map(STATUS_COLORS))
    ax.axvline(0.5, color=GRAY, linestyle="--", linewidth=1)
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("validation ROC-AUC of the column on its own (0.5 = no signal)")
    ax.set_title("Each column alone: strong signal or leak?")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, GRAY, ORANGE)]
    ax.legend(handles, ["strict (used)", "relaxed only", "dropped / derived from dropped"],
              loc="lower right")
    _save(fig, out_dir, "single_column_scores.png")


def plot_injection(table, out_dir):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = [BLUE] + [ORANGE] * (len(table) - 1)
    ax.barh(table["features"][::-1], table["val_pr_auc"][::-1], color=colors[::-1])
    ax.axvline(table.loc[0, "val_pr_auc"], color=GRAY, linestyle="--", linewidth=1)
    for y, value in enumerate(table["val_pr_auc"][::-1]):
        ax.text(value + 0.005, y, f"{value:.3f}", va="center", fontsize=8)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("validation PR-AUC (untuned XGBoost)")
    ax.set_title("Adding one dropped column to the strict features")
    _save(fig, out_dir, "injection_validation.png")


def format_summary(single, injection, repeated, checks):
    lines = ["Classification leakage audit (T14): train and validation only, test never scored", ""]
    lines.append("1. Single-column check (validation ROC-AUC of each column alone)")
    for row in single.head(10).itertuples():
        lines.append(f"   {row.column:<28} {row.status:<21} ROC-AUC {row.val_roc_auc:.3f}  PR-AUC {row.val_pr_auc:.3f}")
    strict_best = single[single["status"] == "strict"].iloc[0]
    lines.append(f"   Strongest strict column: {strict_best['column']} ({strict_best['val_roc_auc']:.3f})")
    lines += ["", "2. Injection check (strict + one dropped column, untuned XGBoost, validation)"]
    for row in injection.itertuples():
        lines.append(f"   {row.features:<40} PR-AUC {row.val_pr_auc:.3f}  ({row.pr_auc_gain:+.3f})")
    lines += ["", "3. Rows whose strict features exactly match a training row"]
    for row in repeated.itertuples():
        lines.append(f"   {row.part:<11} {row.repeated_rows:>5} of {row.rows} ({row.share_repeated:.1%}), "
                     f"label agrees with the training majority {row.label_agreement:.1%}")
    lines += ["", f"4. Process checks: {int(checks['passed'].sum())} of {len(checks)} passed"]
    for row in checks.itertuples():
        lines.append(f"   [{'PASS' if row.passed else 'FAIL'}] {row.check} ({row.detail})")
    return "\n".join(lines) + "\n"


def run_leakage_audit():
    config = load_config()
    seed = config["seed"]
    settings = config["classification"]
    out_root = PROJECT_ROOT / settings["output_dir"]
    out_dir = out_root / "leakage_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    cleaned, _ = clean_classification(load_all_models(config), config)
    data = add_probe_columns(cleaned)
    # the same 70/20/10 split as the models use (same seed), but keeping every column
    split = settings.get("split", {})
    X_train, X_val, X_test, y_train, y_val, y_test = make_split(
        data, candidate_columns(data), TARGET, split.get("val_size", 0.2),
        split.get("test_size", 0.1), seed)
    # put the target back next to the features in each part
    train = X_train.assign(**{TARGET: y_train})
    val = X_val.assign(**{TARGET: y_val})
    test = X_test.assign(**{TARGET: y_test})
    parts = [train, val, test]

    single = single_column_table(train, val, config, seed)
    injection = injection_table(train, val, config, seed=seed)
    numeric_cols, categorical_cols = get_features("strict", config)
    strict = numeric_cols + categorical_cols
    repeated = pd.DataFrame([
        {"part": "validation", **repeated_rows(train, val, strict)},
        {"part": "test", **repeated_rows(train, test, strict)},
    ])
    checks = process_checks(cleaned, [p.drop(columns=[STATUS_GAP, ROOM_CHANGED]) for p in parts],
                            config, out_root, seed)

    single.to_csv(out_dir / "single_column_scores.csv", index=False)
    injection.to_csv(out_dir / "injection_validation.csv", index=False)
    repeated.to_csv(out_dir / "repeated_rows.csv", index=False)
    checks.to_csv(out_dir / "process_checks.csv", index=False)
    plot_single_column(single, out_dir)
    plot_injection(injection, out_dir)
    summary = format_summary(single, injection, repeated, checks)
    (out_dir / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    return single, injection, repeated, checks


if __name__ == "__main__":
    run_leakage_audit()
