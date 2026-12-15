import type { RowDataPacket } from "mysql2";
import type { Pool } from "mysql2/promise";
import { getDb } from "./db";
import { resolveLocation } from "./geo";

/**
 * Analytics aggregation — a port of `POST /admin/analytics`.
 *
 * The response object is kept byte-for-byte compatible with the PHP endpoint
 * so the existing dashboard components need no changes.
 */

export interface AnalyticsPayload {
  viewsByDate: { date: string; count: number }[];
  viewsByDateBlog: {
    ddate: string;
    blog_id: string;
    title: string;
    count: number;
  }[];
  likesByDate: { date: string; count: number }[];
  viewsByCountry: { code: string; country: string; count: number }[];
  likesByCountry: { code: string; country: string; count: number }[];
  topBlogs: { id: string; title: string; views: number; likes: number }[];
  totalViews: number;
  totalLikes: number;
  uniqueVisitors: number;
}

async function run(
  db: Pool,
  sql: string,
  params: (string | number)[] = [],
): Promise<RowDataPacket[]> {
  if (params.length > 0) {
    const [rows] = await db.execute<RowDataPacket[]>(sql, params);
    return rows;
  }
  const [rows] = await db.query<RowDataPacket[]>(sql);
  return rows;
}

function numeric(row: RowDataPacket | undefined, key: string): number {
  return Number(row?.[key] ?? 0) || 0;
}

export async function getAnalytics(
  blogId: string | null,
): Promise<AnalyticsPayload | null> {
  const db = getDb();
  if (!db) return null;

  const filter = blogId !== null ? "WHERE blog_id = ?" : "";
  const params = blogId !== null ? [blogId] : [];

  const viewIps = (
    await run(
      db,
      `SELECT DISTINCT ip FROM blog_views ${filter}`,
      params,
    )
  ).map((row) => String(row.ip));

  const likeIps = (
    await run(
      db,
      `SELECT DISTINCT ip FROM blog_likes ${filter}`,
      params,
    )
  ).map((row) => String(row.ip));

  const [viewsByDate, viewsByDateBlog, likesByDate, topBlogs] =
    await Promise.all([
      run(
        db,
        `SELECT DATE(view_hour) AS date, COUNT(*) AS count
         FROM blog_views ${filter}
         GROUP BY DATE(view_hour)
         ORDER BY date ASC`,
        params,
      ),
      run(
        db,
        `SELECT DATE(bv.view_hour) AS ddate, bv.blog_id, b.title, COUNT(*) AS count
         FROM blog_views bv
         JOIN blog b ON b.id = bv.blog_id AND b.deleted = 0
         WHERE bv.view_hour >= DATE_SUB(CURDATE(), INTERVAL 1 MONTH)${
           blogId !== null ? " AND bv.blog_id = ?" : ""
         }
         GROUP BY ddate, bv.blog_id, b.title
         ORDER BY ddate ASC`,
        params,
      ),
      run(
        db,
        `SELECT DATE(created_at) AS date, COUNT(*) AS count
         FROM blog_likes ${filter}
         GROUP BY DATE(created_at)
         ORDER BY date ASC`,
        params,
      ),
      run(
        db,
        `SELECT b.id, b.title, b.views, b.likes
         FROM blog b
         WHERE b.deleted = 0
         ORDER BY b.views DESC
         LIMIT 10`,
      ),
    ]);

  const totals = await Promise.all([
    run(db, `SELECT COUNT(*) AS total FROM blog_views ${filter}`, params),
    run(db, `SELECT COUNT(*) AS total FROM blog_likes ${filter}`, params),
    run(
      db,
      `SELECT COUNT(DISTINCT ip) AS total FROM blog_views ${filter}`,
      params,
    ),
  ]);

  // Resolve each distinct IP once, then bucket by country.
  const locations = new Map<string, { code: string; country: string }>();
  const countryViews = new Map<
    string,
    { code: string; country: string; count: number }
  >();
  const countryLikes = new Map<
    string,
    { code: string; country: string; count: number }
  >();

  const allIps = Array.from(new Set([...viewIps, ...likeIps]));
  for (const ip of allIps) {
    const location = await resolveLocation(ip, db);
    const key = `${location.country_code}|${location.country}`;
    locations.set(ip, {
      code: location.country_code,
      country: location.country,
    });
    if (!countryViews.has(key)) {
      countryViews.set(key, {
        code: location.country_code,
        country: location.country,
        count: 0,
      });
      countryLikes.set(key, {
        code: location.country_code,
        country: location.country,
        count: 0,
      });
    }
  }

  for (const ip of viewIps) {
    const location = locations.get(ip);
    if (!location) continue;
    const entry = countryViews.get(`${location.code}|${location.country}`);
    if (entry) entry.count += 1;
  }

  for (const ip of likeIps) {
    const location = locations.get(ip);
    if (!location) continue;
    const entry = countryLikes.get(`${location.code}|${location.country}`);
    if (entry) entry.count += 1;
  }

  return {
    viewsByDate: viewsByDate.map((row) => ({
      date: String(row.date),
      count: numeric(row, "count"),
    })),
    viewsByDateBlog: viewsByDateBlog.map((row) => ({
      ddate: String(row.ddate),
      blog_id: String(row.blog_id),
      title: String(row.title ?? ""),
      count: numeric(row, "count"),
    })),
    likesByDate: likesByDate.map((row) => ({
      date: String(row.date),
      count: numeric(row, "count"),
    })),
    viewsByCountry: Array.from(countryViews.values()),
    likesByCountry: Array.from(countryLikes.values()),
    topBlogs: topBlogs.map((row) => ({
      id: String(row.id),
      title: String(row.title ?? ""),
      views: numeric(row, "views"),
      likes: numeric(row, "likes"),
    })),
    totalViews: numeric(totals[0][0], "total"),
    totalLikes: numeric(totals[1][0], "total"),
    uniqueVisitors: numeric(totals[2][0], "total"),
  };
}
