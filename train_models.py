"""Train wine review rating classifiers or regressors."""

import argparse
import json
from pathlib import Path

from wine_training import MODEL_NAMES, TrainingConfig, run_benchmark
from wine_regression import REGRESSION_MODELS, RegressionConfig, run_regression_benchmark


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("classification", "regression"), default="classification")
    parser.add_argument("--input", type=Path, default=Path("data/wine_reviews_flat.jsonl"))
    parser.add_argument("--output-dir", type=Path, help="Default: results/baseline or results/regression, by task")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-features", type=int, default=40000)
    parser.add_argument("--svd-components", type=int, default=128)
    parser.add_argument("--trees", type=int, default=200)
    parser.add_argument("--boosting-iterations", type=int, default=150)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--models", choices=MODEL_NAMES + REGRESSION_MODELS, nargs="+")
    parser.add_argument("--ridge-alphas", type=float, nargs="+", default=[0.1, 1.0, 10.0, 100.0])
    args = parser.parse_args()
    config = TrainingConfig(
        seed=args.seed, max_features=args.max_features, svd_components=args.svd_components,
        trees=args.trees, boosting_iterations=args.boosting_iterations,
        jobs=args.jobs, models=tuple(args.models or MODEL_NAMES),
    )
    try:
        if args.task == "regression":
            regression_config = RegressionConfig(
                seed=args.seed, max_features=args.max_features, jobs=args.jobs,
                alphas=tuple(args.ridge_alphas), models=tuple(args.models or REGRESSION_MODELS),
            )
            run_regression_benchmark(args.input, args.output_dir or Path("results/regression"), regression_config)
        else:
            output = args.output_dir or Path("results/baseline")
            if (output / "report.json").exists():
                if json.loads((output / "report.json").read_text()).get("task") == "regression":
                    raise ValueError("This output directory contains regression results; choose a separate classification directory")
            run_benchmark(args.input, output, config)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Training failed: {error}\n")
