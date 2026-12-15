import { NextResponse } from "next/server";
import {
  GITHUB_CAL_MAX_SPAN,
  getContributions,
} from "@/lib/github-contributions";
import { apiError } from "@/lib/http";

export const dynamic = "force-dynamic";

const MIN_YEAR = 2008;
const MAX_SECONDS = 45;

/** `GET /api/github/contributions?user=&year=` or `?user=&from=&to=` */
export async function GET(request: Request) {
  const { searchParams } = new URL(request.url);
  const user = searchParams.get("user") ?? "";

  if (!/^[a-zA-Z0-9](?:[a-zA-Z0-9]|-(?=[a-zA-Z0-9])){0,38}$/.test(user)) {
    return apiError("Invalid user", 400);
  }

  const maxYear = new Date().getFullYear() + 1;
  let years: number[] = [0];

  const yearParam = searchParams.get("year");
  if (yearParam !== null && yearParam !== "") {
    const year = Number(yearParam);
    if (!Number.isInteger(year) || year < MIN_YEAR || year > maxYear) {
      return apiError("Invalid year", 400);
    }
    years = [year];
  } else {
    const fromParam = searchParams.get("from");
    const toParam = searchParams.get("to");
    if (fromParam && toParam) {
      const from = Number(fromParam);
      const to = Number(toParam);
      if (
        !Number.isInteger(from) ||
        !Number.isInteger(to) ||
        from < MIN_YEAR ||
        to > maxYear ||
        from > to ||
        to - from >= GITHUB_CAL_MAX_SPAN
      ) {
        return apiError("Invalid year range", 400);
      }
      years = Array.from({ length: to - from + 1 }, (_, index) => from + index);
    }
  }

  const started = Date.now();
  const payload = await getContributions(user, years);

  if (!payload) {
    if (Date.now() - started > MAX_SECONDS * 1000) {
      return apiError("Contribution lookup timed out", 503);
    }
    return apiError("Failed to fetch contribution data", 502);
  }

  return NextResponse.json(payload, {
    status: 200,
    headers: { "Cache-Control": "public, max-age=3600" },
  });
}
