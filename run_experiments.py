"""Run grouped-CV feature and imbalance experiments on the fixed review dataset."""

import argparse
from pathlib import Path
from wine_experiments import StudyConfig, run_study


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/wine_reviews_flat.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/experiments"))
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--word-features", type=int, default=40000)
    parser.add_argument("--char-features", type=int, default=60000)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--semantic-only", action="store_true")
    parser.add_argument("--robust-only", action="store_true")
    parser.add_argument("--embedding-model-dir")
    parser.add_argument("--embedding-cache-dir")
    args = parser.parse_args()
    try:
        run_study(args.input, args.output_dir, StudyConfig(
            seed=args.seed, folds=args.folds, word_features=args.word_features,
            char_features=args.char_features, jobs=args.jobs,
            semantic_only=args.semantic_only, embedding_model_dir=args.embedding_model_dir,
            embedding_cache_dir=args.embedding_cache_dir,
            robust_only=args.robust_only,
        ))
    except (ValueError, OSError) as error:
        parser.exit(1, f"Study failed: {error}\n")
