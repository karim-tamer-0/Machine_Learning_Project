"""Command-line entry point for the CSE382 hotel booking project.

Milestone 1 commands:
    python main.py baseline --task classification --model all
    python main.py evaluate --task classification --model logistic_regression
    python main.py pca --task regression
    python main.py pca --task classification

    python main.py cluster --algorithm kmeans
    python main.py cluster --algorithm kmeans --compare

Application (home page: choose regression, classification or clustering):
    python main.py app          (same as: streamlit run app/home.py)

Milestone 2 commands (regression uses src/regression/baseline_M2.py,
reads src/data/regression_data/Milestone 2, writes outputs/regression/Milestone 2):
    python main.py baseline --task regression --model linear_regression
    python main.py evaluate --task regression --model linear_regression
    python main.py baseline --task regression --model random_forest
    python main.py evaluate --task regression --model random_forest
    python main.py tune --task regression --model random_forest
    python main.py pca --task regression --model random_forest

Milestone 2 commands (classification):
    python main.py tune --task classification --model random_forest
    python main.py threshold --task classification --model xgboost
    python main.py lda --task classification
    python main.py train --task classification
    python main.py predict --task classification --input examples/classification_booking.json

Agglomerative / GMM / DBSCAN clustering and the remaining commands are added in later
milestones.
"""
import argparse

TASKS = ["regression", "classification", "clustering"]


def _require_task(args, supported):
    if args.task not in supported:
        supported_text = ", ".join(supported)
        raise SystemExit(
            f"Task '{args.task}' is not implemented for '{args.command}'. "
            f"Supported tasks: {supported_text}."
        )


def cmd_baseline(args):
    """Untuned baselines with cross-validation on the training set."""
    _require_task(args, ["regression", "classification"])
    if args.task == "classification":
        from src.classification.baseline import run_baseline_cv
        run_baseline_cv(args.model)
    elif args.model == "random_forest":
        from src.regression.random_forest import run_baseline_cv
        run_baseline_cv()
    elif args.model == "xgboost":
        from src.regression.xgboost_regressor import run_baseline_cv
        run_baseline_cv()
    else:
        from src.regression.baseline_M2 import run_baseline_cv
        run_baseline_cv(args.model)
        if args.model == "all":
            from src.regression.random_forest import run_baseline_cv as run_rf_cv
            from src.regression.xgboost_regressor import run_baseline_cv as run_xgb_cv
            run_rf_cv()
            run_xgb_cv()


def cmd_evaluate(args):
    """Fit baselines on train and score them on the validation set."""
    _require_task(args, ["regression", "classification"])
    if args.task == "classification":
        from src.classification.evaluate_baseline import run_validation_report
        run_validation_report(args.model)
    elif args.model == "random_forest":
        from src.regression.random_forest import run_validation_report
        run_validation_report()
    elif args.model == "xgboost":
        from src.regression.xgboost_regressor import run_validation_report
        run_validation_report()
    else:
        from src.regression.baseline_M2 import run_validation_report
        run_validation_report(args.model)
        if args.model == "all":
            from src.regression.random_forest import run_validation_report as run_rf_report
            from src.regression.xgboost_regressor import run_validation_report as run_xgb_report
            run_rf_report()
            run_xgb_report()


def cmd_tune(args):
    """Hyperparameter tuning on the training-set CV."""
    _require_task(args, ["regression", "classification"])
    if args.task == "classification":
        from src.classification.tuning import run_tuning
        run_tuning(args.model)
        return
    linear = ("ridge", "lasso", "elasticnet")
    if args.model in linear:
        from src.regression.linear_tuning import run_tuning as run_linear_tuning
        run_linear_tuning(args.model)
    elif args.model == "random_forest":
        from src.regression.random_forest_tuning import run_tuning
        run_tuning()
    elif args.model == "xgboost":
        from src.regression.xgboost_tuning import run_tuning as run_xgb_tuning
        run_xgb_tuning()
    elif args.model == "all":
        from src.regression.linear_tuning import run_all_tuning
        from src.regression.random_forest_tuning import run_tuning
        from src.regression.xgboost_tuning import run_tuning as run_xgb_tuning
        run_all_tuning()
        run_tuning()
        run_xgb_tuning()
    else:
        raise SystemExit(
            "Regression tuning supports: ridge, lasso, elasticnet, random_forest, xgboost, all."
        )


def cmd_threshold(args):
    """Decision-threshold and class-weight experiment (classification)."""
    _require_task(args, ["classification"])
    from src.classification.threshold import run_threshold_experiment
    run_threshold_experiment(args.model)


def cmd_lda(args):
    """Original vs PCA vs LDA vs PCA-then-LDA features (classification)."""
    _require_task(args, ["classification"])
    from src.classification.lda import run_lda_analysis
    run_lda_analysis()


def cmd_train(args):
    """Fit the selected model on the training set and save the pipeline (classification)."""
    _require_task(args, ["classification"])
    from src.classification.final_model import train_final
    train_final(None if args.model == "all" else args.model)


def cmd_pca(args):
    """Run PCA analysis on the training and validation splits."""
    _require_task(args, ["regression", "classification"])
    if args.task == "classification":
        from src.classification.pca import run_pca_analysis
        run_pca_analysis()
    elif args.model == "random_forest":
        from src.regression.random_forest_pca import run_pca_comparison
        run_pca_comparison()
    else:
        from src.regression.pca_regression import run_pca_experiment
        run_pca_experiment()


def cmd_compare(args):
    """Compare baseline vs tuned models, select the deployed model, and evaluate final test set."""
    _require_task(args, ["regression", "classification"])
    if args.task == "classification":
        from src.classification.comparison import run_comparison
        run_comparison()
    else:
        from src.regression.comparison import run_comparison
        run_comparison()


def cmd_predict(args):
    """Predict from saved artifacts: IsCanceled (classification) or ADR (regression)."""
    _require_task(args, ["regression", "classification"])
    if args.task == "classification":
        from src.classification.predict import run_predict
        run_predict(args.input)
    else:
        from src.inference.regression_inference import run_cli_prediction
        run_cli_prediction(input_path=args.input, output_path=args.output)


def cmd_cluster(args):
    """Untuned clustering baseline (Milestone 1: K-Means only)."""
    if args.algorithm != "kmeans":
        raise SystemExit(f"Algorithm '{args.algorithm}' is not implemented yet. Supported: kmeans.")
    from src.clustering.baseline import compare_representations, run_baseline
    if args.compare:
        print(compare_representations().round(4).to_string(index=False))
    else:
        result = run_baseline(args.representation)
        print({k: result[k] for k in ("representation", "n_rows", "n_features",
                                      "silhouette", "davies_bouldin", "min_cluster")})


def cmd_app(args):
    """Open the Streamlit app whose home page lets the user choose the task."""
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parent / "app" / "home.py"
    raise SystemExit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(script)]))


COMMANDS = {
    "baseline": (cmd_baseline, "untuned baselines with cross-validation (training set)"),
    "evaluate": (cmd_evaluate, "validation-set metrics and figures"),
    "tune": (cmd_tune, "hyperparameter tuning on the training-set CV (regression: ridge, lasso, elasticnet, random_forest, xgboost)"),
    "pca": (cmd_pca, "PCA explained variance, projections, and regression comparison"),
    "threshold": (cmd_threshold, "decision threshold and class weights (classification)"),
    "lda": (cmd_lda, "LDA vs PCA vs original features (classification)"),
    "train": (cmd_train, "fit and save the final model pipeline (classification)"),
    "predict": (cmd_predict, "predict from saved artifacts (classification: IsCanceled, regression: ADR)"),
    "compare": (cmd_compare, "unified model comparison, selection, and final test-set evaluation"),
}


def build_parser():
    parser = argparse.ArgumentParser(description="CSE382 City Hotel (H2) ML project")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (func, help_text) in COMMANDS.items():
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--task", choices=TASKS, default="classification")
        p.add_argument(
            "--model",
            default="linear_regression" if name == "pca" else "all",
            help=(
                "model name or 'all' "
                "(classification: logistic_regression, random_forest, xgboost, ...; "
                "regression: linear_regression, ridge, lasso, elasticnet, random_forest, xgboost)"
            ),
        )
        if name == "predict":
            p.add_argument("--input", default=None,
                           help="JSON (or regression CSV) booking input; omit to use the default/asked fields")
            p.add_argument("--output", default=None,
                           help="optional path to save the prediction CSV (regression)")
        p.set_defaults(func=func)
    app = sub.add_parser("app", help="open the Streamlit app (home page: choose the task)")
    app.set_defaults(func=cmd_app)
    cl = sub.add_parser("cluster", help="clustering baseline (K-Means, unsupervised)")
    cl.add_argument("--algorithm", default="kmeans", help="clustering algorithm (kmeans)")
    cl.add_argument("--representation", default="v1",
                    choices=["v1", "v1_dedup", "v2", "v2_no_country"],
                    help="feature matrix (v1 = preprocessing teammate's matrix)")
    cl.add_argument("--compare", action="store_true",
                    help="run the baseline on every representation and compare")
    cl.set_defaults(func=cmd_cluster)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
