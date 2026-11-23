# documents

To install dependencies:

```bash
bun install
```

To generate the first 1,000 IDs from the configured Vivino Explore result, run:

```bash
bun run discover
```

The collector follows the Explore page's own Next links, saves product URLs to
`discovered-wines.json`, and appends unique wine IDs to `wine-ids.txt`. To run a
smaller discovery check, use `bun discover-ids.js --max=20`.

You can also add wine IDs or Vivino `/w/<id>` URLs to `wine-ids.txt`, one per line.

Run the three-wine smoke test first:

```bash
bun run smoke
```

Then run the full batch:

```bash
bun run scrape
```

Each wine is checkpointed in `data/vivino_reviews.ndjson`, so rerunning resumes
without re-fetching completed wines. The batch collects up to 120 reviews per
wine and uses one request every 1.5 seconds, pausing on `429` according to
`Retry-After` when supplied.

To clean the complete raw dataset and convert the retained reviews:

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python clean_reviews.py
.venv/bin/python converter.py --input data/wines_with_reviews_cleaned.jsonl
```

The raw file, `data/wines_with_reviews.jsonl`, is preserved. Cleaning drops
individual reviews containing Unicode emojis, empty or non-linguistic text,
and reviews detected as non-English or uncertain by Lingua with all supported
languages and a minimum relative distance of 0.05. Language detection is
heuristic; very short or ambiguous reviews can be excluded. English reviews
with fewer than five words are also removed. Words are separated by whitespace;
standalone punctuation does not count. Reviews with exactly five words are
kept. Wines with no retained reviews are omitted from
`data/wines_with_reviews_cleaned.jsonl`.

Before language detection and word counting, review text is normalized: actual
and literal escaped newlines/tabs become spaces, repeated whitespace is
collapsed, invisible/control characters and URLs are removed, HTML entities
are decoded, and HTML markup is stripped. Unicode is normalized to NFC;
punctuation, accents, case, numbers, wine metadata, and ratings are preserved.
Reviews with unrecoverable Unicode replacement characters or unpaired
surrogates are dropped. Identical normalized reviews for the same wine and
rating are deduplicated; reviews for different wines or ratings remain.
The report counts normalization changes in retained reviews, and one review
can have multiple changes. JSONL still has one record separator newline per
record, but review text contains no embedded line breaks or tabs.

The report also counts missing ratings. In the flat file, `review_rating` is the
individual review's rating; `rating` is an optional wine-level aggregate and
can be null. Missing aggregate ratings are preserved without inventing values.

Run the text-normalization and pipeline checks with:

```bash
.venv/bin/python -m unittest -v test_clean_reviews
```

`data/cleaning_report.json` records counts, filter settings, dependency versions,
and the raw file's SHA-256. The converter writes the cleaned flat records to
`data/wine_reviews_flat.jsonl`. Both scripts accept `--input` and `--output`;
the cleaner also accepts `--report` and `--minimum-relative-distance`.
