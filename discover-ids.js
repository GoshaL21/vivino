import { appendFile, mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { chromium } from "playwright";
import { parseWineIds } from "./scraper.js";

const EXPLORE_URL =
  "https://www.vivino.com/en/explore?e=eJzLLbI11rNQy83MszVQy02ssDU0MlBLrrQtyFFLtg3w8VMrsDVUS0-zLUssykwtScxRyy9KsU1JLU5Wy0-qtC1KLMnMSy-OTyxLLUpMT1UrL4mOBaoHU0YQyhhCmUAoc6icCQBRYifR";
const TARGET_COUNT = 1_000;
const PAGE_DELAY_MS = 1_500;

const sleep = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds));

function idFromWineUrl(url) {
  const match = url.match(/\/w\/(\d+)(?:[/?#]|$)/);
  return match ? Number(match[1]) : null;
}

async function productLinksOnPage(page) {
  const hrefs = await page.locator('a[href*="/w/"]').evaluateAll((anchors) =>
    anchors.map((anchor) => anchor.href),
  );

  return [...new Set(hrefs)]
    .map((url) => ({ wineId: idFromWineUrl(url), url }))
    .filter(({ wineId }) => wineId);
}

async function nextPageUrl(page) {
  return page.locator("a").evaluateAll((anchors) => {
    const next = anchors.find((anchor) => {
      const label = [anchor.getAttribute("rel"), anchor.getAttribute("aria-label"), anchor.textContent]
        .filter(Boolean)
        .join(" ");
      return /\bnext\b/i.test(label) && anchor.href && anchor.getAttribute("aria-disabled") !== "true";
    });
    return next?.href ?? null;
  });
}

async function readExistingIds(file) {
  try {
    return parseWineIds(await readFile(file, "utf8"), Number.MAX_SAFE_INTEGER);
  } catch (error) {
    if (error.code === "ENOENT") return [];
    throw error;
  }
}

async function appendIds(file, ids) {
  if (ids.length) await appendFile(file, `${ids.join("\n")}\n`);
}

async function readProgress(file) {
  try {
    return JSON.parse(await readFile(file, "utf8"));
  } catch (error) {
    if (error.code === "ENOENT") return null;
    throw error;
  }
}

async function readDiscovered(file) {
  try {
    return JSON.parse(await readFile(file, "utf8"));
  } catch (error) {
    if (error.code === "ENOENT") return [];
    throw error;
  }
}

async function run() {
  const max = Number(Bun.argv.find((arg) => arg.startsWith("--max="))?.slice(6) ?? TARGET_COUNT);
  if (!Number.isInteger(max) || max < 1) throw new Error("--max must be a positive integer.");

  const existingIds = await readExistingIds("wine-ids.txt");
  const seenIds = new Set(existingIds);
  const found = await readDiscovered("discovered-wines.json");
  const progressFile = "data/vivino_discovery_progress.json";
  const savedProgress = await readProgress(progressFile);
  await mkdir(dirname(progressFile), { recursive: true });

  if (seenIds.size >= max) {
    console.log(`wine-ids.txt already contains ${seenIds.size} unique IDs; nothing to discover.`);
    return;
  }

  const browser = await chromium.launch({ headless: false });
  const context = await browser.newContext({ locale: "en-US" });
  const page = await context.newPage();

  try {
    let currentUrl = savedProgress?.nextPageUrl ?? EXPLORE_URL;
    const visitedPages = new Set();

    while (seenIds.size < max && currentUrl && !visitedPages.has(currentUrl)) {
      visitedPages.add(currentUrl);
      console.log(`Opening result page ${visitedPages.size}: ${currentUrl}`);
      const response = await page.goto(currentUrl, { waitUntil: "domcontentloaded", timeout: 30_000 });
      if (!response?.ok()) {
        throw new Error(`Explore page returned ${response?.status() ?? "no response"}; stopping.`);
      }

      await page.locator('a[href*="/w/"]').first().waitFor({ state: "attached", timeout: 15_000 });
      const wines = await productLinksOnPage(page);
      const newIds = [];
      for (const { wineId, url } of wines) {
        if (seenIds.size >= max) break;
        if (!seenIds.has(wineId)) {
          seenIds.add(wineId);
          newIds.push(wineId);
          found.push({ wineId, url });
        }
      }

      // Persist every page so stopping or a failed later page does not lose progress.
      const nextUrl = seenIds.size >= max ? null : await nextPageUrl(page);
      await appendIds("wine-ids.txt", newIds);
      await writeFile("discovered-wines.json", JSON.stringify(found, null, 2));
      await writeFile(progressFile, JSON.stringify({ nextPageUrl: nextUrl, collected: seenIds.size }, null, 2));
      console.log(`Found ${wines.length} product links; added ${newIds.length}; total IDs: ${seenIds.size}/${max}.`);

      if (seenIds.size >= max) break;
      currentUrl = nextUrl;
      if (!currentUrl) {
        console.log("No enabled Next-page link was found. Discovery finished with the available results.");
        break;
      }
      await sleep(PAGE_DELAY_MS);
    }
  } finally {
    await browser.close();
  }

  console.log(`Discovery complete. wine-ids.txt now contains ${seenIds.size} unique IDs.`);
}

if (import.meta.main) await run();
