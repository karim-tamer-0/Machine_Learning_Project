"""Command-line entry point for the CSE382 hotel booking project.

Milestone 1 commands:
    python main.py baseline --task classification --model all
    python main.py evaluate --task classification --model logistic_regression
    python main.py pca --task regression
    python main.py pca --task classification

    python main.py cluster --algorithm kmeans
    python main.py cluster --algorithm kmeans --compare

Milestone 2 commands (regression uses src/regression/baseline_M2.py,
reads src/data/regression_data/Milestone 2, writes outputs/regression/Milestone 2):
    python main.py baseline --task regression --model linear_regression
    python main.py evaluate --task regression --model linear_regression
    python main.py baseline --task regression --model random_forest
    python main.py evaluate --task regression --model random_forest
    python main.py tune --task regression --model random_forest
    python main.py pca --task regression --model random_forest

Agglomerative / GMM / DBSCAN clustering and the train / tune / predict commands are added in
later milestones.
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
    """Hyperparameter tuning (regression: Ridge/Lasso/ElasticNet, Random Forest, XGBoost)."""
    _require_task(args, ["regression"])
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
        model_name = "linear_regression" if args.model == "all" else args.model
        run_pca_experiment(model_name=model_name)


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
    """Run inference on raw booking records using saved preprocessing and model artifacts."""
    _require_task(args, ["regression"])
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


COMMANDS = {
    "baseline": (cmd_baseline, "untuned baselines with cross-validation (training set)"),
    "evaluate": (cmd_evaluate, "validation-set metrics and figures"),
    "tune": (cmd_tune, "hyperparameter tuning on the training-set CV (regression: ridge, lasso, elasticnet, random_forest, xgboost)"),
    "pca": (cmd_pca, "PCA explained variance, projections, and regression comparison"),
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
        p.set_defaults(func=func)
    pr = sub.add_parser("predict", help="predict ADR using saved preprocessing and model artifacts")
    pr.add_argument("--task", choices=TASKS, default="regression")
    pr.add_argument("--input", default=None, help="path to JSON or CSV booking inputs (default: sample booking)")
    pr.add_argument("--output", default=None, help="optional path to save prediction CSV")
    pr.set_defaults(func=cmd_predict)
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