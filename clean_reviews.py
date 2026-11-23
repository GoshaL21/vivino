"""Filter the complete nested dataset before passing it to converter.py."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from html import unescape
from html.parser import HTMLParser
from importlib.metadata import version
from pathlib import Path

import emoji
from lingua import Language, LanguageDetectorBuilder


MINIMUM_REVIEW_WORDS = 5
ESCAPED_WHITESPACE = re.compile(r"\\(?:r\\n|[nrtfv])")
HTML_ENTITY = re.compile(r"&(?:#\d+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]+);")
HTML_MARKUP = re.compile(r"<!--|</?[A-Za-z][^<>]*>")
URL = re.compile(r"\b(?:https?://|www\.)[^\s<>()]+", re.IGNORECASE)


class ReviewHTMLParser(HTMLParser):
    """Extract visible text with spaces at markup boundaries."""

    block_tags = {
        "address", "article", "blockquote", "br", "dd", "div", "dl", "dt",
        "h1", "h2", "h3", "h4", "h5", "h6", "hr", "li", "ol", "p", "pre",
        "section", "table", "td", "th", "tr", "ul",
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.hidden_depth += 1
        if not self.hidden_depth and tag in self.block_tags:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self.hidden_depth:
            self.hidden_depth -= 1
        if not self.hidden_depth and tag in self.block_tags | {"script", "style"}:
            self.parts.append(" ")

    def handle_data(self, data):
        if not self.hidden_depth:
            self.parts.append(data)

    def handle_comment(self, data):
        if not self.hidden_depth:
            self.parts.append(" ")


def normalize_review_text(text: str) -> tuple[str, set[str]]:
    """Remove formatting noise while preserving words, punctuation, and accents."""
    changes = set()

    while True:
        decoded = HTML_ENTITY.sub(lambda match: unescape(match.group()), text)
        if decoded == text:
            break
        changes.add("html_entities")
        text = decoded

    decoded = "".join(
        " " if char == "\u200b" else
        "" if unicodedata.category(char) == "Cf" else
        " " if unicodedata.category(char) == "Cc" and not char.isspace() else char
        for char in text
    )
    if decoded != text:
        changes.add("control_or_invisible_characters")
        text = decoded

    decoded = ESCAPED_WHITESPACE.sub(" ", text)
    if decoded != text:
        changes.add("escaped_whitespace")
        text = decoded

    if HTML_MARKUP.search(text):
        parser = ReviewHTMLParser()
        parser.feed(text)
        parser.close()
        decoded = "".join(parser.parts)
        if decoded != text:
            changes.add("html_markup")
            text = decoded

    decoded = URL.sub(" ", text)
    if decoded != text:
        changes.add("urls")
        text = decoded

    if any(char in text for char in ("\n", "\r", "\u2028", "\u2029")):
        changes.add("line_breaks")
    decoded = " ".join(text.split())
    if decoded != text:
        changes.add("whitespace")
        text = decoded

    decoded = unicodedata.normalize("NFC", text)
    if decoded != text:
        changes.add("unicode_nfc")
    return decoded, changes


def count_words(text: str) -> int:
    """Count whitespace-separated words, excluding standalone punctuation."""
    return sum(any(char.isalnum() for char in word) for word in text.split())


def summarize_rating_quality(path: Path) -> dict:
    counts = Counter(
        missing_wine_rating_wines=0,
        missing_wine_rating_reviews=0,
        missing_review_rating_reviews=0,
    )
    with path.open(encoding="utf-8") as source:
        for line in source:
            wine = json.loads(line)
            reviews = wine.get("reviews") or []
            if wine.get("rating") is None:
                counts["missing_wine_rating_wines"] += 1
                counts["missing_wine_rating_reviews"] += len(reviews)
            counts["missing_review_rating_reviews"] += sum(
                review.get("rating") is None for review in reviews
            )
    return dict(counts)


def clean_reviews(
    input_path: Path,
    output_path: Path,
    report_path: Path,
    minimum_relative_distance: float = 0.05,
) -> dict:
    if len({p.resolve() for p in (input_path, output_path, report_path)}) != 3:
        raise ValueError("Input, output, and report must be different files.")
    if not 0 <= minimum_relative_distance <= 0.99:
        raise ValueError("Minimum relative distance must be between 0 and 0.99.")

    detector = (
        LanguageDetectorBuilder.from_all_languages()
        .with_minimum_relative_distance(minimum_relative_distance)
        .build()
    )
    counts = Counter(
        input_wines=0,
        input_reviews=0,
        kept_wines=0,
        kept_reviews=0,
        removed_emoji=0,
        removed_empty_or_non_linguistic=0,
        removed_non_english=0,
        removed_uncertain_language=0,
        removed_too_short=0,
        removed_corrupt_text=0,
        removed_duplicate_review=0,
        normalized_reviews=0,
    )
    languages = Counter()
    normalization_changes = Counter()
    language_cache = {}
    source_hash = hashlib.sha256()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_suffix(output_path.suffix + ".tmp")

    try:
        with input_path.open("rb") as source, temporary_output.open(
            "w", encoding="utf-8"
        ) as target:
            for line in source:
                source_hash.update(line)
                if not line.strip():
                    continue
                wine = json.loads(line)
                counts["input_wines"] += 1
                candidates = []

                for review in wine.get("reviews") or []:
                    counts["input_reviews"] += 1
                    text = review.get("review")
                    if isinstance(text, str) and emoji.emoji_list(text):
                        counts["removed_emoji"] += 1
                        continue
                    if not isinstance(text, str):
                        counts["removed_empty_or_non_linguistic"] += 1
                        continue
                    if "\ufffd" in text or any(unicodedata.category(c) == "Cs" for c in text):
                        counts["removed_corrupt_text"] += 1
                        continue
                    text, changes = normalize_review_text(text)
                    if "\ufffd" in text or any(unicodedata.category(c) == "Cs" for c in text):
                        counts["removed_corrupt_text"] += 1
                    elif emoji.emoji_list(text):
                        counts["removed_emoji"] += 1
                    elif not any(c.isalpha() for c in text):
                        counts["removed_empty_or_non_linguistic"] += 1
                    else:
                        candidates.append((review, text, changes))

                new_texts = list(dict.fromkeys(
                    text for _, text, _ in candidates if text not in language_cache
                ))
                if new_texts:
                    detected = detector.detect_languages_in_parallel_of(new_texts)
                    language_cache.update(zip(new_texts, detected))

                kept_reviews = []
                seen_reviews = set()
                for review, text, changes in candidates:
                    language = language_cache[text]
                    if language == Language.ENGLISH:
                        if count_words(text) < MINIMUM_REVIEW_WORDS:
                            counts["removed_too_short"] += 1
                        else:
                            normalized_review = {**review, "review": text}
                            key = json.dumps(normalized_review, sort_keys=True, ensure_ascii=False)
                            if key in seen_reviews:
                                counts["removed_duplicate_review"] += 1
                                continue
                            seen_reviews.add(key)
                            kept_reviews.append(normalized_review)
                            counts["kept_reviews"] += 1
                            if text != review["review"]:
                                counts["normalized_reviews"] += 1
                                normalization_changes.update(changes)
                    elif language is None:
                        counts["removed_uncertain_language"] += 1
                    else:
                        counts["removed_non_english"] += 1
                        languages[language.name.lower()] += 1

                if kept_reviews:
                    wine["reviews"] = kept_reviews
                    target.write(json.dumps(wine, ensure_ascii=False) + "\n")
                    counts["kept_wines"] += 1

                if counts["input_wines"] % 100 == 0:
                    print(
                        f"Processed {counts['input_wines']} wines / "
                        f"{counts['input_reviews']} reviews; "
                        f"kept {counts['kept_reviews']} reviews.",
                        flush=True,
                    )
        temporary_output.replace(output_path)
    finally:
        temporary_output.unlink(missing_ok=True)

    report = {
        "input_file": str(input_path),
        "input_sha256": source_hash.hexdigest(),
        "output_file": str(output_path),
        "policy": {
            "text_field": "reviews[].review",
            "emoji": "Drop entire reviews containing any Unicode emoji.",
            "language": "Keep only reviews detected as English; drop uncertain text.",
            "minimum_relative_distance": minimum_relative_distance,
            "candidate_languages": "all Lingua languages",
            "minimum_review_words": MINIMUM_REVIEW_WORDS,
            "word_count": "Whitespace-separated words containing a letter or number; standalone punctuation does not count.",
            "normalization": [
                "Decode HTML entities and remove HTML markup, comments, scripts, and styles.",
                "Remove http(s) and www URLs.",
                "Replace actual and literal escaped newlines/tabs with spaces.",
                "Remove invisible/control characters and collapse whitespace to single spaces.",
                "Normalize Unicode to NFC, preserving punctuation, accents, case, and numbers.",
                "Drop reviews containing replacement characters or unpaired Unicode surrogates.",
                "Apply language and minimum-word filters to the normalized review text.",
            ],
            "duplicates": "Drop identical normalized review records within each wine; retain different ratings and wines.",
            "empty_wines": "Drop wines with no retained reviews.",
        },
        "dependencies": {
            name: version(name) for name in ("emoji", "lingua-language-detector")
        },
        **dict(counts),
        "removed_reviews": counts["input_reviews"] - counts["kept_reviews"],
        "removed_wines": counts["input_wines"] - counts["kept_wines"],
        "removed_non_english_by_language": dict(sorted(languages.items())),
        "normalization_changes": dict(sorted(normalization_changes.items())),
        "rating_quality": summarize_rating_quality(output_path),
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/wines_with_reviews.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/wines_with_reviews_cleaned.jsonl"))
    parser.add_argument("--report", type=Path, default=Path("data/cleaning_report.json"))
    parser.add_argument("--minimum-relative-distance", type=float, default=0.05)
    args = parser.parse_args()
    result = clean_reviews(args.input, args.output, args.report, args.minimum_relative_distance)
    print(json.dumps(result, indent=2))
