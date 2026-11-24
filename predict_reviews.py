"""Predict rating bands or numeric ratings using a saved training artifact."""

import argparse
import json
from pathlib import Path

import joblib

from clean_reviews import count_words, normalize_review_text
from wine_training import CLASS_NAMES, rating_band


def predict_reviews(model_path: Path, texts: list[str]) -> list[dict]:
    if not texts or any(not isinstance(text, str) or count_words(normalize_review_text(text)[0]) < 5 for text in texts):
        raise ValueError("Supply English reviews with at least five words each")
    artifact = joblib.load(model_path)
    pipeline = artifact["pipeline"]
    predictions = pipeline.predict(texts)
    if artifact.get("metadata", {}).get("task") == "regression":
        return [{"review_text": text, "predicted_rating": float(value),
                 "predicted_band": CLASS_NAMES[rating_band(float(value))]}
                for text, value in zip(texts, predictions)]
    results = [{"review_text": text, "predicted_band": CLASS_NAMES[int(prediction)]} for text, prediction in zip(texts, predictions)]
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(texts)
        for row, values in zip(results, probabilities):
            row["probabilities"] = {CLASS_NAMES[int(k)]: float(v) for k, v in zip(pipeline.classes_, values)}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("results/baseline/models/best.joblib"))
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text", action="append", help="Review text; repeat for multiple reviews")
    inputs.add_argument("--input", type=Path, help="JSONL containing a review_text field per row")
    parser.add_argument("--output", type=Path, help="Write JSONL predictions here instead of stdout")
    args = parser.parse_args()
    try:
        texts = args.text
        if args.input:
            if args.output and args.input.resolve() == args.output.resolve():
                raise ValueError("Input and output must be different files")
            with args.input.open(encoding="utf-8") as source:
                texts = [json.loads(line)["review_text"] for line in source if line.strip()]
        results = predict_reviews(args.model, texts)
        output = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results)
        if args.output:
            args.output.write_text(output, encoding="utf-8")
        else:
            print(output, end="")
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"Prediction failed: {error}\n")
