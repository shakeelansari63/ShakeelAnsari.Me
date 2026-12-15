import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

/**
 * GitHub contribution calendar scraper — a port of `api/src/github-routes.php`.
 *
 * github.com/users/{user}/contributions sends no CORS headers, so the browser
 * cannot read it; the site proxies it. Parsing mirrors the original
 * (github-contribution-calendar-api, MIT).
 */

export interface ContributionDay {
  date: string;
  intensity: string;
  count: number;
}

interface YearData {
  total: number;
  days: ContributionDay[];
}

export const GITHUB_CAL_TTL = 86_400;
const GITHUB_CAL_TIMEOUT_MS = 2_500;
export const GITHUB_CAL_MAX_SPAN = 20;
const GITHUB_CAL_MAX_SECONDS = 45;
const GITHUB_CAL_ROLLING = 0;

function cacheFile(user: string, year: number): string {
  const digest = crypto
    .createHash("md5")
    .update(`${user.toLowerCase()}|${year}`)
    .digest("hex");
  return path.join(os.tmpdir(), `github_contrib_${digest}.json`);
}

function readCache(file: string): YearData | null {
  try {
    const data = JSON.parse(fs.readFileSync(file, "utf8")) as YearData;
    if (
      typeof data?.total !== "number" ||
      !Array.isArray(data.days) ||
      !data.days.every((day) => typeof day?.date === "string")
    ) {
      return null;
    }
    return data;
  } catch {
    return null;
  }
}

function writeCache(file: string, data: YearData): void {
  try {
    fs.writeFileSync(file, JSON.stringify(data));
  } catch {
    // A read-only temp dir should not break the endpoint.
  }
}

async function fetchHtml(user: string, year: number | null): Promise<string | null> {
  const url =
    year === null
      ? `https://github.com/users/${encodeURIComponent(user)}/contributions`
      : `https://github.com/users/${encodeURIComponent(
          user,
        )}/contributions?to=${year}-01-01`;

  try {
    const response = await fetch(url, {
      headers: {
        "User-Agent": "shakeelansari.me",
        Accept: "text/html",
      },
      signal: AbortSignal.timeout(GITHUB_CAL_TIMEOUT_MS),
      cache: "no-store",
    });
    if (!response.ok) return null;
    return await response.text();
  } catch {
    return null;
  }
}

function parseHtml(html: string): YearData | null {
  const heading = /class="[^"]*js-yearly-contributions[^"]*"[\s\S]*?<h2[^>]*>([\s\S]*?)<\/h2>/.exec(
    html,
  );
  const headingText = heading ? heading[1].replace(/<[^>]+>/g, " ") : "";
  const totalMatch = /[0-9][0-9,]*/.exec(headingText);
  if (!totalMatch) return null;

  const total = Number.parseInt(totalMatch[0].replace(/,/g, ""), 10);

  const counts = new Map<string, number>();
  for (const tooltip of html.matchAll(
    /<tool-tip[^>]*\bfor="([^"]+)"[^>]*>([\s\S]*?)<\/tool-tip>/g,
  )) {
    const text = tooltip[2].trim();
    const match = /^(\d+)/.exec(text);
    counts.set(tooltip[1], match ? Number.parseInt(match[1], 10) : 0);
  }

  const days: ContributionDay[] = [];
  for (const cell of html.matchAll(/<td\b[^>]*>/g)) {
    const attributes = cell[0];
    const className = /class="([^"]*)"/.exec(attributes)?.[1] ?? "";
    if (!className.split(/\s+/).includes("ContributionCalendar-day")) continue;

    const date = /data-date="([^"]*)"/.exec(attributes)?.[1] ?? "";
    if (date === "") continue;

    const id = /\bid="([^"]*)"/.exec(attributes)?.[1] ?? "";
    days.push({
      date,
      intensity: /data-level="([^"]*)"/.exec(attributes)?.[1] ?? "",
      count: counts.get(id) ?? 0,
    });
  }

  if (days.length === 0) return null;

  days.sort((a, b) => a.date.localeCompare(b.date));
  return { total, days };
}

async function getYear(user: string, year: number): Promise<YearData | null> {
  const file = cacheFile(user, year);
  const cached = readCache(file);

  if (cached) {
    try {
      const ageSeconds = (Date.now() - fs.statSync(file).mtimeMs) / 1000;
      if (ageSeconds < GITHUB_CAL_TTL) return cached;
    } catch {
      // fall through to a fresh fetch
    }
  }

  const html = await fetchHtml(
    user,
    year === GITHUB_CAL_ROLLING ? null : year,
  );
  if (html === null) return cached;

  const parsed = parseHtml(html);
  if (parsed === null) return cached;

  writeCache(file, parsed);
  return parsed;
}

export interface ContributionsPayload {
  total: number;
  contributions: ContributionDay[][];
}

/**
 * Aggregates one or more years into weeks of 7 days.
 * Returns `null` when nothing could be fetched or cached.
 */
export async function getContributions(
  user: string,
  years: number[],
): Promise<ContributionsPayload | null> {
  const started = Date.now();
  let total = 0;
  const days: ContributionDay[] = [];

  for (const year of years) {
    if (Date.now() - started > GITHUB_CAL_MAX_SECONDS * 1000) {
      return null;
    }
    const data = await getYear(user, year);
    if (data === null) return null;
    total += data.total;
    days.push(...data.days);
  }

  days.sort((a, b) => a.date.localeCompare(b.date));

  const contributions: ContributionDay[][] = [];
  for (let index = 0; index < days.length; index += 7) {
    contributions.push(days.slice(index, index + 7));
  }

  return { total, contributions };
}
