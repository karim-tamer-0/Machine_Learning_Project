"""Optuna hyperparameter tuning for Member A's models (Logistic Regression, Gaussian Naive
Bayes, XGBoost).

Optuna's TPE sampler learns from the trials so far: it models which parameter values gave
good scores and samples the next trial where improvement looks most likely. Random search
(tuning.py) samples every trial independently.

To compare the two methods fairly, everything except the search method is the same:
    - the same search spaces (config.yaml -> classification -> tuning -> search_spaces)
    - the same objective: mean PR-AUC over the same 5 stratified folds of the TRAINING set
    - the same pipeline (preprocessing is refitted inside every fold)
The best parameters are then refitted on train and scored once on the VALIDATION set.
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
    """Turn one search-space entry from config.yaml into an Optuna suggestion."""
    kind = spec["type"]
    if kind == "int":
        return trial.suggest_int(name, spec["low"], spec["high"])
    if kind == "float":
        return trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
    if kind == "choice":
        # Optuna stores choices as plain values, so lists (e.g. layer sizes) go in as text
        values = {str(v): tuple(v) if isinstance(v, list) else v for v in spec["values"]}
        return values[trial.suggest_categorical(name, list(values))]
    raise ValueError(f"Unknown search-space type '{kind}'")


def make_objective(pipeline, space, X, y, cv):
    """Optuna objective: mean CV PR-AUC on the training set for one set of parameters."""
    def objective(trial):
        params = {name: suggest(trial, name, spec) for name, spec in space.items()}
        scores = cross_val_score(pipeline.set_params(**params), X, y, cv=cv,
                                 scoring="average_precision", n_jobs=1)
        trial.set_user_attr("cv_pr_auc_std", float(scores.std()))
        return float(scores.mean())
    return objective


def _jsonable(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, tuple):
        return list(value)
    return value


def search_space(name, config):
    """The shared search space for `name`, with any Optuna-only overrides from config applied."""
    space = dict(config["classification"]["tuning"]["search_spaces"][name])
    overrides = config["classification"]["optuna"].get("search_space_overrides") or {}
    space.update(overrides.get(name, {}))
    return space


def tune_with_optuna(name, config, X_train, y_train, cv, n_trials):
    """Run the study. Returns (study, best params as set on the pipeline, time in seconds)."""
    seed = config["seed"]
    space = search_space(name, config)
    model, scaled = baseline_models(seed)[name]
    pipeline = build_pipeline(model, "strict", scale=scaled, config=config)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed),
                                study_name=f"{name}_optuna")
    start = time.perf_counter()
    study.optimize(make_objective(pipeline, space, X_train, y_train, cv), n_trials=n_trials)
    elapsed = time.perf_counter() - start
    best = {k: suggest(optuna.trial.FixedTrial(study.best_params), k, space[k]) for k in space}
    return study, best, elapsed


def trials_table(study):
    rows = [{"trial": t.number + 1, "cv_pr_auc_mean": t.value,
             "cv_pr_auc_std": t.user_attrs.get("cv_pr_auc_std"),
             **{k.removeprefix("model__"): v for k, v in t.params.items()}}
            for t in study.trials if t.value is not None]
    table = pd.DataFrame(rows)
    table["best_so_far"] = table["cv_pr_auc_mean"].cummax()
    return table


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
    """Trial count for one model: the command-line override, else config (a number or a per-model map)."""
    if override:
        return override
    n_trials = settings["n_trials"]
    return n_trials[name] if isinstance(n_trials, dict) else n_trials


def run_optuna_tuning(model_name="all", n_trials=None):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    config = load_config()
    settings = config["classification"]["optuna"]
    override = n_trials
    names = settings["models"] if model_name == "all" else [model_name]
    out_root = PROJECT_ROOT / config["classification"]["output_dir"]
    out_dir = out_root / "tuning_optuna"
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_val, _, y_train, y_val, _ = load_classification_split("strict", config)
    cv = get_cv(config)

    summary, histories = [], []
    for name in names:
        n_trials = trials_for(name, settings, override)
        study, best, elapsed = tune_with_optuna(name, config, X_train, y_train, cv, n_trials)
        model, scaled = baseline_models(config["seed"])[name]
        pipeline = build_pipeline(model, "strict", scale=scaled, config=config).set_params(**best)
        row = run_cv(name, pipeline, X_train, y_train, cv, scaled=scaled)
        metrics, _ = evaluate_on_validation(pipeline.fit(X_train, y_train), X_val, y_val)

        trials = trials_table(study)
        trials.to_csv(out_dir / f"{name}_trials.csv", index=False)
        random = json.loads((out_root / "tuning" / f"{name}_best.json").read_text(encoding="utf-8"))
        random_trials = pd.read_csv(out_root / "tuning" / f"{name}_cv_results.csv")
        histories.append((name, trials["best_so_far"].to_numpy(),
                          random_trials["mean_test_pr_auc"].cummax().to_numpy()))

        result = {
            "model": name, "method": "optuna (TPE sampler)", "n_trials": n_trials, "seed": config["seed"],
            "optimisation_metric": "average_precision", "best_cv_score": study.best_value,
            "best_params": {k: _jsonable(v) for k, v in best.items()},
            "cv_metrics": {k: _jsonable(v) for k, v in row.items() if k.startswith("cv_") or k == "train_f1_mean"},
            "validation_metrics": metrics, "tuning_time_s": elapsed,
            "search_space": search_space(name, config),
        }
        (out_dir / f"{name}_best.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        summary.append({
            "model": name,
            "random_trials": random["n_iter"], "random_cv_pr_auc": random["metrics"]["cv_pr_auc_mean"],
            "random_time_s": random["metrics"]["total_time_s"],
            "optuna_trials": n_trials, "optuna_cv_pr_auc": row["cv_pr_auc_mean"],
            "optuna_cv_pr_auc_std": row["cv_pr_auc_std"], "optuna_val_pr_auc": metrics["pr_auc"],
            "optuna_time_s": elapsed,
            "optuna_trial_reaching_random_best": int((trials["best_so_far"] >= random["metrics"]["cv_pr_auc_mean"]).idxmax() + 1)
            if (trials["best_so_far"] >= random["metrics"]["cv_pr_auc_mean"]).any() else None,
        })
        print(f"{name}: Optuna best CV PR-AUC {study.best_value:.4f} "
              f"(random search {random['metrics']['cv_pr_auc_mean']:.4f}) in {elapsed:.0f}s")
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
