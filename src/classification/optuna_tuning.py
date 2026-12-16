"""Optuna hyperparameter tuning for Member A's models (Logistic Regression, Gaussian Naive
Bayes, XGBoost).

What Optuna does: it tries one set of settings (a "trial"), scores it, and uses all the
scores so far to pick the next settings where a better score looks likely (the TPE sampler).
Random search (tuning.py) picks every trial at random, without learning from earlier ones.

To compare the two methods fairly, everything except the search method is the same:
    - the same search spaces (config.yaml -> classification -> tuning -> search_spaces)
    - the same score: mean PR-AUC over the same 5 stratified folds of the TRAINING set
    - the same pipeline (preprocessing is refitted inside every fold)
The best settings are then refitted on train and scored once on the VALIDATION set.
The test set is never loaded here.

Run from the repo root:
    python -m src.classification.optuna_tuning
    python -m src.classification.optuna_tuning --model xgboost --n-trials 20
"""
import argparse
import json
import time

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import cross_val_score

from src.classification.baseline import baseline_models, run_cv
from src.classification.evaluate_baseline import evaluate_on_validation
from src.classification.pipeline import build_pipeline
from src.data.eda import BLUE, GRAY, _save, plt
from src.data.loader import PROJECT_ROOT, load_config
from src.data.split import get_cv, load_classification_split


def suggest(trial, name, spec):
    """Ask Optuna for a value of one setting, inside the range written in config.yaml.

    spec example: {"type": "float", "low": 0.001, "high": 100, "log": True}
    "log": True means the range is searched on a log scale (0.001, 0.01, 0.1, 1 ... are
    equally likely), which suits settings like C whose effect depends on the order of magnitude.
    """
    if spec["type"] == "int":
        return trial.suggest_int(name, spec["low"], spec["high"])
    if spec["type"] == "float":
        return trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
    raise ValueError(f"Unknown search-space type '{spec['type']}'")


def make_objective(pipeline, space, X, y, cv):
    """Build the function Optuna maximises: one trial -> one score.

    For each trial: pick settings, run 5-fold CV on the training set, return the mean PR-AUC.
    Optuna calls this function once per trial.
    """
    def objective(trial):
        # 1. pick one value for every setting in the search space
        params = {name: suggest(trial, name, spec) for name, spec in space.items()}
        pipeline.set_params(**params)
        # 2. cross-validation: train on 4 folds, score PR-AUC on the 5th, five times
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="average_precision", n_jobs=1)
        # 3. keep the spread across folds, then return the mean as this trial's score
        trial.set_user_attr("cv_pr_auc_std", float(scores.std()))
        return float(scores.mean())
    return objective


def to_json_value(value):
    """numpy numbers (e.g. np.int64) cannot be written to JSON, so turn them into plain Python numbers."""
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def search_space(name, config):
    """The search space of one model. XGBoost's Optuna run uses a wider range for two
    settings (config.yaml -> optuna -> search_space_overrides), because the first run's best
    max_depth sat at the top of the range."""
    space = dict(config["classification"]["tuning"]["search_spaces"][name])
    overrides = config["classification"]["optuna"].get("search_space_overrides") or {}
    space.update(overrides.get(name, {}))
    return space


def tune_with_optuna(name, config, X_train, y_train, cv, n_trials):
    """Run the Optuna study for one model.
    Returns (study, best settings, tuning time in seconds)."""
    seed = config["seed"]
    space = search_space(name, config)
    model, scaled = baseline_models(seed)[name]
    pipeline = build_pipeline(model, "strict", scale=scaled, config=config)
    # direction="maximize": a higher PR-AUC is better. The seed makes the run repeatable.
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed),
                                study_name=f"{name}_optuna")
    start = time.perf_counter()
    study.optimize(make_objective(pipeline, space, X_train, y_train, cv), n_trials=n_trials)
    elapsed = time.perf_counter() - start
    return study, dict(study.best_params), elapsed


def trials_table(study):
    """One row per trial: its CV score, its settings, and the best score found so far."""
    rows = []
    for t in study.trials:
        if t.value is None:          # a trial that failed has no score
            continue
        row = {"trial": t.number + 1, "cv_pr_auc_mean": t.value,
               "cv_pr_auc_std": t.user_attrs.get("cv_pr_auc_std")}
        for setting, value in t.params.items():
            row[setting.removeprefix("model__")] = value     # "model__C" -> "C"
        rows.append(row)
    table = pd.DataFrame(rows)
    table["best_so_far"] = table["cv_pr_auc_mean"].cummax()  # running maximum
    return table


def first_trial_reaching(best_so_far, target):
    """The first trial number whose best-so-far score is at least `target` (None if never)."""
    for trial, score in enumerate(best_so_far, start=1):
        if score >= target:
            return trial
    return None


def plot_history(histories, out_dir):
    """Best-so-far CV PR-AUC per trial: Optuna vs random search, one panel per model."""
    fig, axes = plt.subplots(1, len(histories), figsize=(4.6 * len(histories), 3.8), squeeze=False)
    for ax, (name, optuna_best, random_best) in zip(axes[0], histories):
        ax.plot(np.arange(1, len(optuna_best) + 1), optuna_best, color=BLUE, linewidth=2,
                label=f"Optuna (TPE): {optuna_best[-1]:.4f}")
        ax.plot(np.arange(1, len(random_best) + 1), random_best, color=GRAY, linewidth=2,
                linestyle="--", label=f"Random search: {random_best[-1]:.4f}")
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("Trial")
        ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    axes[0][0].set_ylabel("Best CV PR-AUC so far (training set)")
    fig.suptitle("Optuna vs random search: best score found after each trial", fontweight="bold")
    _save(fig, out_dir, "optuna_vs_random.png")


def trials_for(name, settings, override=None):
    """Number of trials for one model: the command-line value if given, otherwise config.yaml
    (one number for all models, or one number per model: LR 15, NB 50, XGBoost 50)."""
    if override:
        return override
    n_trials = settings["n_trials"]
    if isinstance(n_trials, dict):
        return n_trials[name]
    return n_trials


def run_optuna_tuning(model_name="all", n_trials=None):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    config = load_config()
    settings = config["classification"]["optuna"]
    names = settings["models"] if model_name == "all" else [model_name]
    out_root = PROJECT_ROOT / config["classification"]["output_dir"]
    out_dir = out_root / "tuning_optuna"
    out_dir.mkdir(parents=True, exist_ok=True)

    # only train and validation are used; the test set (third value) is ignored
    X_train, X_val, _, y_train, y_val, _ = load_classification_split("strict", config)
    cv = get_cv(config)

    summary, histories = [], []
    for name in names:
        trials = trials_for(name, settings, n_trials)
        study, best, elapsed = tune_with_optuna(name, config, X_train, y_train, cv, trials)

        # Rebuild the pipeline with the best settings, report its full CV metrics,
        # then fit it on the whole training set and score it once on validation.
        model, scaled = baseline_models(config["seed"])[name]
        pipeline = build_pipeline(model, "strict", scale=scaled, config=config).set_params(**best)
        cv_row = run_cv(name, pipeline, X_train, y_train, cv, scaled=scaled)
        val_metrics, _ = evaluate_on_validation(pipeline.fit(X_train, y_train), X_val, y_val)

        history = trials_table(study)
        history.to_csv(out_dir / f"{name}_trials.csv", index=False)

        # random-search results for the same model (saved earlier by tuning.py), for comparison
        random = json.loads((out_root / "tuning" / f"{name}_best.json").read_text(encoding="utf-8"))
        random_history = pd.read_csv(out_root / "tuning" / f"{name}_cv_results.csv")
        random_best = random["metrics"]["cv_pr_auc_mean"]
        histories.append((name, history["best_so_far"].to_numpy(),
                          random_history["mean_test_pr_auc"].cummax().to_numpy()))

        result = {
            "model": name, "method": "optuna (TPE sampler)", "n_trials": trials, "seed": config["seed"],
            "optimisation_metric": "average_precision", "best_cv_score": study.best_value,
            "best_params": {k: to_json_value(v) for k, v in best.items()},
            "cv_metrics": {k: to_json_value(v) for k, v in cv_row.items()
                           if k.startswith("cv_") or k == "train_f1_mean"},
            "validation_metrics": val_metrics, "tuning_time_s": elapsed,
            "search_space": search_space(name, config),
        }
        (out_dir / f"{name}_best.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        summary.append({
            "model": name,
            "random_trials": random["n_iter"], "random_cv_pr_auc": random_best,
            "random_time_s": random["metrics"]["total_time_s"],
            "optuna_trials": trials, "optuna_cv_pr_auc": cv_row["cv_pr_auc_mean"],
            "optuna_cv_pr_auc_std": cv_row["cv_pr_auc_std"], "optuna_val_pr_auc": val_metrics["pr_auc"],
            "optuna_time_s": elapsed,
            "optuna_trial_reaching_random_best": first_trial_reaching(history["best_so_far"], random_best),
        })
        print(f"{name}: Optuna best CV PR-AUC {study.best_value:.4f} "
              f"(random search {random_best:.4f}) in {elapsed:.0f}s")
        print("  best params:", result["best_params"])

    table = pd.DataFrame(summary)
    table["gain_over_random"] = table["optuna_cv_pr_auc"] - table["random_cv_pr_auc"]
    if model_name == "all":
        table.to_csv(out_dir / "optuna_vs_random.csv", index=False)
        plot_history(histories, out_dir)
    print(table.round(4).T.to_string())
    print("saved:", out_dir)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optuna tuning for Member A's classification models")
    parser.add_argument("--model", default="all", choices=["all", "logistic_regression", "gaussian_nb", "xgboost"])
    parser.add_argument("--n-trials", type=int, default=None, help="override n_trials from config.yaml")
    args = parser.parse_args()
    run_optuna_tuning(args.model, args.n_trials)
