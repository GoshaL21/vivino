import { appendFile, mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { chromium } from "playwright";

const DEFAULTS = {
  maxWines: 1_000,
  maxReviewsPerWine: 120,
  pageSize: 50,
  requestIntervalMs: 1_500,
  maxTransientRetries: 2,
};

const sleep = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds));

class RateLimiter {
  constructor(intervalMs) {
    this.intervalMs = intervalMs;
    this.nextRequestAt = 0;
  }

  async wait() {
    const waitFor = Math.max(0, this.nextRequestAt - Date.now());
    if (waitFor > 0) await sleep(waitFor);
    this.nextRequestAt = Date.now() + this.intervalMs;
  }

  defer(milliseconds) {
    this.nextRequestAt = Math.max(this.nextRequestAt, Date.now() + milliseconds);
  }
}

function parseWineId(value) {
  const line = value.trim();
  if (!line || line.startsWith("#")) return null;
  if (/^\d+$/.test(line)) return Number(line);

  try {
    const match = new URL(line).pathname.match(/\/w\/(\d+)(?:\/|$)/);
    return match ? Number(match[1]) : null;
  } catch {
    return null;
  }
}

export function parseWineIds(contents, maxWines = DEFAULTS.maxWines) {
  const ids = [];
  const seen = new Set();

  for (const line of contents.split(/\r?\n/)) {
    const id = parseWineId(line);
    if (id && !seen.has(id)) {
      ids.push(id);
      seen.add(id);
    }
    if (ids.length === maxWines) break;
  }
  return ids;
}

async function readCompleted(checkpointFile) {
  try {
    const contents = await readFile(checkpointFile, "utf8");
    return contents
      .split("\n")
      .filter(Boolean)
      .map((line) => JSON.parse(line));
  } catch (error) {
    if (error.code === "ENOENT") return [];
    throw error;
  }
}

async function fetchReviewPage(page, wineId, pageNumber, pageSize) {
  return page.evaluate(
    async ({ wineId, pageNumber, pageSize }) => {
      const query = new URLSearchParams({
        per_page: String(pageSize),
        page: String(pageNumber),
        language: "en",
      });
      const response = await fetch(`/api/wines/${wineId}/reviews?${query}`, {
        credentials: "same-origin",
        headers: { "x-requested-with": "XMLHttpRequest" },
      });
      const retryAfter = response.headers.get("retry-after");

      if (!response.ok) {
        return {
          ok: false,
          status: response.status,
          retryAfter,
          responseText: (await response.text()).slice(0, 500),
        };
      }
      const data = await response.json();
      return { ok: true, reviews: data.reviews ?? [] };
    },
    { wineId, pageNumber, pageSize },
  );
}

function retryAfterMs(value, fallbackMs) {
  const seconds = Number(value);
  return Number.isFinite(seconds) && seconds >= 0 ? seconds * 1_000 : fallbackMs;
}

async function fetchWineReviews(page, limiter, wineId, settings) {
  const reviews = [];
  const totalPages = Math.ceil(settings.maxReviewsPerWine / settings.pageSize);

  for (let pageNumber = 1; pageNumber <= totalPages; pageNumber += 1) {
    let result;
    for (let attempt = 0; attempt <= settings.maxTransientRetries; attempt += 1) {
      await limiter.wait();
      result = await fetchReviewPage(page, wineId, pageNumber, settings.pageSize);

      if (result.ok) break;
      if (result.status === 401 || result.status === 403) {
        throw new Error(`Access denied (${result.status}). Stopping; do not retry around this response.`);
      }
      if (result.status !== 429 && result.status < 500) {
        throw new Error(`API returned ${result.status}: ${result.responseText}`);
      }

      const delay = retryAfterMs(result.retryAfter, 30_000 * (attempt + 1));
      console.warn(`Wine ${wineId}, page ${pageNumber}: HTTP ${result.status}; pausing ${Math.ceil(delay / 1_000)}s.`);
      limiter.defer(delay);
    }

    if (!result?.ok) {
      throw new Error(`API remained unavailable after ${settings.maxTransientRetries + 1} attempts.`);
    }

    reviews.push(...result.reviews);
    console.log(`Wine ${wineId}: page ${pageNumber}, ${result.reviews.length} reviews (${reviews.length} total).`);
    if (result.reviews.length < settings.pageSize || reviews.length >= settings.maxReviewsPerWine) break;
  }

  return reviews.slice(0, settings.maxReviewsPerWine);
}

export async function runBatch({ inputFile, outputFile, checkpointFile, ...overrides }) {
  const settings = { ...DEFAULTS, ...overrides };
  const input = await readFile(inputFile, "utf8");
  const requestedIds = parseWineIds(input, settings.maxWines);
  if (requestedIds.length === 0) throw new Error(`No wine IDs or Vivino /w/<id> URLs found in ${inputFile}.`);

  const completed = await readCompleted(checkpointFile);
  const completedIds = new Set(completed.map(({ wineId }) => wineId));
  const remainingIds = requestedIds.filter((id) => !completedIds.has(id));
  console.log(`Loaded ${requestedIds.length} wines; ${completed.length} already checkpointed; ${remainingIds.length} remaining.`);

  await mkdir(dirname(checkpointFile), { recursive: true });
  const browser = await chromium.launch({ headless: false });
  const context = await browser.newContext({ locale: "en-US" });
  const page = await context.newPage();
  const limiter = new RateLimiter(settings.requestIntervalMs);

  try {
    const navigation = await page.goto("https://www.vivino.com/US/en/", {
      waitUntil: "domcontentloaded",
      timeout: 30_000,
    });
    if (!navigation?.ok()) throw new Error(`Vivino home page returned ${navigation?.status() ?? "no response"}.`);

    for (const wineId of remainingIds) {
      try {
        const reviews = await fetchWineReviews(page, limiter, wineId, settings);
        const record = { wineId, reviewsCount: reviews.length, reviews };
        await appendFile(checkpointFile, `${JSON.stringify(record)}\n`);
        completed.push(record);
        console.log(`Completed wine ${wineId}: ${reviews.length} reviews.`);
      } catch (error) {
        // Do not silently mark a failed wine complete; it remains eligible on the next run.
        console.error(`Wine ${wineId} failed: ${error.message}`);
        if (error.message.includes("Access denied")) throw error;
      }
    }
  } finally {
    await browser.close();
    await writeFile(outputFile, JSON.stringify(completed, null, 2));
  }

  console.log(`Saved ${completed.length} wines to ${outputFile}.`);
  return completed;
}

if (import.meta.main) {
  const smokeTest = Bun.argv.includes("--smoke");
  await runBatch({
    inputFile: smokeTest ? "wine-ids.smoke.txt" : "wine-ids.txt",
    outputFile: smokeTest ? "vivino_reviews_smoke.json" : "vivino_reviews.json",
    checkpointFile: smokeTest ? "data/vivino_reviews_smoke.ndjson" : "data/vivino_reviews.ndjson",
    maxWines: smokeTest ? 3 : DEFAULTS.maxWines,
  });
}
