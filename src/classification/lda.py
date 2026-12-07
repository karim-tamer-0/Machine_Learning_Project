"""LDA experiments for the classification task (Member B, Phase 2, T6).

Compares four feature representations for one classifier (Logistic Regression), all fitted
on the TRAINING set only, inside the model pipeline:

    original    BookingFeatures -> scaled preprocessing -> model
    pca         BookingFeatures -> scaled preprocessing -> PCA -> model
    lda         BookingFeatures -> scaled preprocessing -> LDA -> model
    pca_lda     BookingFeatures -> scaled preprocessing -> PCA -> LDA -> model

PCA uses the number of components chosen in the PCA analysis (T5, 95% explained variance).
LDA on a two-class target can give only ONE component (number of classes minus 1).
Cross-validation runs on the training set. The validation set is used for the comparison
only, and the test set is never loaded here.

Run from the repo root:   python -m src.classification.lda
"""
import warnings

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from src.classification.baseline import baseline_models, run_cv
from src.classification.pca import choose_n_components, explained_variance_table, fit_full_pca
from src.classification.pipeline import build_pipeline
from src.classification.threshold import evaluate_variant
from src.data.eda import BLUE, GRAY, ORANGE, _save, plt
from src.data.loader import PROJECT_ROOT, load_config
from src.data.split import get_cv, load_classification_split

MODEL = "logistic_regression"
KINDS = ["original", "pca", "lda", "pca_lda"]


def representation_label(kind, n_pca):
    return {"original": "original", "pca": f"pca_{n_pca}", "lda": "lda_1",
            "pca_lda": f"pca_{n_pca}_lda_1"}[kind]


def make_reducer(kind, n_pca, seed):
    """The step placed between preprocessing and the model (None = original features)."""
    if kind == "original":
        return None
    pca = PCA(n_components=n_pca, random_state=seed)
    lda = LinearDiscriminantAnalysis(n_components=1)
    if kind == "pca":
        return pca
    if kind == "lda":
        return lda
    if kind == "pca_lda":
        return Pipeline([("pca", pca), ("lda", lda)])
    raise ValueError(f"Unknown representation '{kind}'")


def build_variant(kind, n_pca, seed, config):
    """PCA and LDA need scaled inputs, so every variant uses the scaled preprocessing."""
    model, _ = baseline_models(seed)[MODEL]
    return build_pipeline(model, "strict", scale=True,
                          reducer=make_reducer(kind, n_pca, seed), config=config)


def n_features_into_model(fitted, X):
    """How many columns the classifier receives after preprocessing and reduction."""
    return int(fitted[:-1].transform(X.iloc[:5]).shape[1])


def compare_representations(n_pca, X_train, y_train, X_val, y_val, cv, config):
    """Returns (CV table on train, validation table, fitted pipelines by representation)."""
    seed = config["seed"]
    cv_rows, val_rows, fitted = [], [], {}
    for kind in KINDS:
        label = representation_label(kind, n_pca)
        pipeline = build_variant(kind, n_pca, seed, config)

        cv_row = run_cv(MODEL, pipeline, X_train, y_train, cv, scaled=True)  # CV clones the pipeline
        cv_row["representation"] = label

        rows, _, _ = evaluate_variant(MODEL, label, pipeline, X_train, y_train, X_val, y_val)
        by_rule = {r["rule"]: r for r in rows}
        default, best = by_rule["default 0.5"], by_rule["max F1 on validation"]
        n_features = n_features_into_model(pipeline, X_train)
        cv_row["n_features_into_model"] = n_features
        val_rows.append({
            "model": MODEL, "representation": label, "n_features_into_model": n_features,
            "roc_auc": default["roc_auc"], "pr_auc": default["pr_auc"],
            "f1_at_0.5": default["f1"], "recall_at_0.5": default["recall"],
            "best_threshold": best["threshold"], "precision_at_best": best["precision"],
            "recall_at_best": best["recall"], "f1_at_best": best["f1"],
        })
        cv_rows.append(cv_row)
        fitted[label] = pipeline
        print(f"done: {label}")
    return pd.DataFrame(cv_rows), pd.DataFrame(val_rows), fitted


def plot_lda_scores(fitted, X_val, y_val, out_dir):
    """Validation bookings projected onto the single LDA direction, split by outcome."""
    scores = fitted[:-1].transform(X_val)[:, 0]
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = 60
    ax.hist(scores[y_val.to_numpy() == 0], bins=bins, density=True, alpha=0.6, color=BLUE,
            label="Not canceled")
    ax.hist(scores[y_val.to_numpy() == 1], bins=bins, density=True, alpha=0.6, color=ORANGE,
            label="Canceled")
    ax.set_xlabel("LDA component 1 (validation set)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    ax.set_title("LDA: the single discriminant direction, by outcome")
    _save(fig, out_dir, "lda_score_by_class.png")


def plot_representations(cv_table, out_dir):
    table = cv_table.set_index("representation")  # rows are already in KINDS order
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.barh(table.index, table["cv_pr_auc_mean"], xerr=table["cv_pr_auc_std"], color=BLUE,
            height=0.6, capsize=3)
    for i, value in enumerate(table["cv_pr_auc_mean"]):
        ax.text(value + 0.012, i, f"{value:.3f}", va="center", color=GRAY, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.75)
    ax.set_xlabel("CV PR-AUC (5-fold, training set)")
    ax.set_title(f"{MODEL}: original, PCA, LDA and PCA then LDA features")
    _save(fig, out_dir, "representation_comparison.png")


def run_lda_analysis():
    config = load_config()
    out_dir = PROJECT_ROOT / config["classification"]["output_dir"] / "lda"
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_val, _, y_train, y_val, _ = load_classification_split("strict", config)
    cv = get_cv(config)

    # same component count as the PCA analysis: fewest components reaching the threshold
    table = explained_variance_table(fit_full_pca(X_train, config["seed"], config).named_steps["model"])
    n_pca = choose_n_components(table["cumulative"], config["classification"]["pca"]["variance_threshold"])
    print(f"PCA keeps {n_pca} of {len(table)} encoded columns")

    with warnings.catch_warnings():
        # one-hot columns of one feature always sum to 1, so LDA reports collinear variables
        warnings.filterwarnings("ignore", message="Variables are collinear")
        cv_table, val_table, fitted = compare_representations(
            n_pca, X_train, y_train, X_val, y_val, cv, config)

    cv_table.to_csv(out_dir / "lda_comparison_cv.csv", index=False)
    val_table.to_csv(out_dir / "lda_comparison_validation.csv", index=False)
    plot_lda_scores(fitted["lda_1"], X_val, y_val, out_dir)
    plot_representations(cv_table, out_dir)

    columns = ["representation", "n_features_into_model", "cv_pr_auc_mean", "cv_pr_auc_std",
               "cv_roc_auc_mean", "cv_f1_mean", "cv_recall_mean", "fit_time_per_fold_s"]
    print(cv_table[columns].round(4).to_string(index=False))
    print(val_table.round(4).to_string(index=False))
    print("saved:", out_dir)
    return cv_table, val_table


if __name__ == "__main__":
    run_lda_analysis()