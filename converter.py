import argparse
import json
from pathlib import Path

INPUT_FILE = Path("data/wines_with_reviews.jsonl")
OUTPUT_FILE = Path("data/wine_reviews_flat.jsonl")

def flatten_reviews(input_path: Path, output_path: Path) -> int:
    total_reviews = 0

    with input_path.open("r", encoding="utf-8") as fin, \
         output_path.open("w", encoding="utf-8") as fout:

        for line_num, line in enumerate(fin, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                wine = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"Skipped line {line_num}: invalid JSON ({e})")
                continue

            wine_info = {
                key: value
                for key, value in wine.items()
                if key != "reviews"
            }

            reviews = wine.get("reviews") or []

            for review_idx, review in enumerate(reviews, start=1):
                flat_record = wine_info.copy()
                flat_record["review_index"] = review_idx
                flat_record["review_rating"] = review.get("rating")
                flat_record["review_text"] = review.get("review")

                fout.write(json.dumps(flat_record, ensure_ascii=False) + "\n")
                total_reviews += 1

    return total_reviews


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Flatten nested wine reviews into JSONL records.")
    parser.add_argument("--input", type=Path, default=INPUT_FILE)
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files.")
    n = flatten_reviews(args.input, args.output)
    print(f"Done. Saved {n} reviews to file: {args.output}")
