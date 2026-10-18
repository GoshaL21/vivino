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
