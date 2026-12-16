"""Do richer features or encodings improve the tuned models? (Member B, Phase 2)

Each experiment changes ONE thing in the preprocessing and re-scores the TUNED model with the
same 5-fold CV on the training set (same folds, same parameters), so differences are due to
the change only:

    E0 current            the preprocessing used everywhere in the project
    E1 min_freq 0.002     keep more rare categories (agents) as their own one-hot columns
    E2 + engineered       five extra booking-time features (ADR per guest, booking value, ...)
    E3 target-enc Agent   Agent encoded by its (cross-fitted) cancel rate instead of one-hot
    E4 all three          E1 + E2 + E3

A change only counts as an improvement if the PR-AUC gain is larger than the fold-to-fold
standard deviation of E0 (otherwise it is noise). The validation and test sets are not used.

Run from the repo root:   python -m src.classification.improvement_experiments
"""
import argparse
import json
import warnings

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, TargetEncoder

from src.classification.baseline import baseline_models
from src.data.loader import PROJECT_ROOT, load_config
from src.data.split import get_cv, load_classification_split
from src.features.booking_features import BookingFeatures
from src.Preprocessing.Classification import get_column_groups

EXTRA_FEATURES = ["adr_per_guest", "booking_value", "weekend_share", "has_children",
                  "prev_cancel_ratio"]

EXPERIMENTS = [
    ("E0 current", {}),
    ("E1 min_freq 0.002", {"min_freq": 0.002}),
    ("E2 + engineered", {"extra": True}),
    ("E3 target-enc Agent", {"te_agent": True}),
    ("E4 all three", {"extra": True, "te_agent": True, "min_freq": 0.002}),
]


class ExtraFeatures(BaseEstimator, TransformerMixin):
    """Stateless, booking-time ratios. Runs after BookingFeatures (needs total_nights/total_guests)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["adr_per_guest"] = X["ADR"] / X["total_guests"].clip(lower=1)
        X["booking_value"] = X["ADR"] * X["total_nights"]
        X["weekend_share"] = X["StaysInWeekendNights"] / X["total_nights"].clip(lower=1)
        X["has_children"] = ((X["Children"] + X["Babies"]) > 0).astype(int)
        previous = X["PreviousCancellations"] + X["PreviousBookingsNotCanceled"]
        X["prev_cancel_ratio"] = X["PreviousCancellations"] / (previous + 1)
        return X


def tuned_model(name, config):
    """The registry model with the best parameters saved by the tuning step."""
    model, _ = baseline_models(config["seed"])[name]
    path = PROJECT_ROOT / config["classification"]["output_dir"] / "tuning" / f"{name}_best.json"
    best = json.loads(path.read_text(encoding="utf-8"))["best_params"]
    return model.set_params(**{k.removeprefix("model__"): v for k, v in best.items()})


def make_pipeline(model, extra=False, min_freq=0.01, te_agent=False, seed=42, config=None):
    """Tree-model pipeline (unscaled) with the requested preprocessing change."""
    skewed, plain, categorical = get_column_groups("strict", config)
    numeric = skewed + plain + (EXTRA_FEATURES if extra else [])

    def one_hot(columns):
        return Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=min_freq,
                                                  sparse_output=False))]), columns

    parts = [("numeric", SimpleImputer(strategy="median"), numeric)]
    if te_agent:
        pipe, cols = one_hot([c for c in categorical if c != "Agent"])
        parts += [("categorical", pipe, cols),
                  ("agent_rate", TargetEncoder(target_type="binary", cv=5, random_state=seed), ["Agent"])]
    else:
        pipe, cols = one_hot(categorical)
        parts.append(("categorical", pipe, cols))

    steps = [("features", BookingFeatures())]
    if extra:
        steps.append(("extra", ExtraFeatures()))
    steps += [("prep", ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False)),
              ("model", model)]
    return Pipeline(steps)


def run_experiments(model_names, X, y, cv, config):
    rows = []
    for name in model_names:
        baseline_mean = baseline_std = None
        for label, options in EXPERIMENTS:
            pipeline = make_pipeline(tuned_model(name, config), seed=config["seed"], config=config,
                                     **options)
            scores = cross_val_score(pipeline, X, y, cv=cv, scoring="average_precision")
            if baseline_mean is None:
                baseline_mean, baseline_std = scores.mean(), scores.std()
            gain = scores.mean() - baseline_mean
            rows.append({"model": name, "experiment": label, "cv_pr_auc_mean": scores.mean(),
                         "cv_pr_auc_std": scores.std(), "gain_vs_E0": gain,
                         "real_improvement": bool(gain > baseline_std)})
            print(f"{name:14s} {label:22s} PR-AUC {scores.mean():.4f} +/- {scores.std():.4f}"
                  f"  gain {gain:+.4f}", flush=True)
    return pd.DataFrame(rows)


def main(model_names):
    # newer scikit-learn versions deprecate TargetEncoder(random_state=...); the result is unchanged
    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.preprocessing._target_encoder")
    config = load_config()
    X_train, _, _, y_train, _, _ = load_classification_split("strict", config)
    table = run_experiments(model_names, X_train, y_train, get_cv(config), config)
    out_dir = PROJECT_ROOT / config["classification"]["output_dir"]
    path = out_dir / "improvement_experiments.csv"
    table.to_csv(path, index=False)
    print("\nsaved:", path)
    print("Improvements larger than the fold-to-fold noise of E0:",
          int(table["real_improvement"].sum()), "of", len(table))
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Feature and encoding experiments on tuned models")
    parser.add_argument("--models", nargs="+", default=["random_forest", "xgboost"])
    main(parser.parse_args().models)