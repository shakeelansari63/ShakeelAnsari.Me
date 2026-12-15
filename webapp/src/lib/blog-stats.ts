import type { RowDataPacket } from "mysql2";
import { blogExists } from "./blog";
import { getDb } from "./db";
import { validateId } from "./content";
import {
  incrementActionRateLimit,
  isActionRateLimited,
} from "./rate-limit";

/**
 * View / like tracking — the mechanics of `GET /blogs/{id}/stats`,
 * `POST /blogs/{id}/view` and `POST /blogs/{id}/like`.
 *
 * Every function returns `null` when MySQL is not configured, which the route
 * handlers translate into the same 503 the PHP backend returned.
 */

export interface BlogStats {
  views: number;
  likes: number;
  liked: boolean;
}

function pad(value: number): string {
  return String(value).padStart(2, "0");
}

/**
 * The 8-hour window used to de-duplicate views, formatted as a local MySQL
 * DATETIME (`YYYY-MM-DD HH:00:00`) — the equivalent of PHP's `date("G")`.
 */
function viewWindowStart(now = new Date()): string {
  const windowStart = Math.floor(now.getHours() / 8) * 8;
  return `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(
    now.getDate(),
  )} ${pad(windowStart)}:00:00`;
}

export async function readBlogStats(
  id: string,
  ip: string,
): Promise<BlogStats | null> {
  const db = getDb();
  if (!db) return null;

  const [rows] = await db.execute<RowDataPacket[]>(
    "SELECT views, likes FROM blog WHERE id = ?",
    [id],
  );
  const row = rows[0];

  let liked = false;
  if (row) {
    const [likes] = await db.execute<RowDataPacket[]>(
      "SELECT 1 FROM blog_likes WHERE blog_id = ? AND ip = ?",
      [id, ip],
    );
    liked = likes.length > 0;
  }

  return {
    views: Number(row?.views ?? 0),
    likes: Number(row?.likes ?? 0),
    liked,
  };
}

/**
 * Records a view once per IP per 8-hour window and returns the new count.
 */
export async function recordBlogView(
  id: string,
  ip: string,
): Promise<{ views: number } | null> {
  const db = getDb();
  if (!db) return null;

  if (!validateId(id)) throw new TypeError("missing");
  if (isActionRateLimited(ip, "blog_view")) throw new RangeError("rate");

  incrementActionRateLimit(ip, "blog_view");
  if (!(await blogExists(id))) throw new TypeError("missing");

  const hour = viewWindowStart();

  const [seen] = await db.execute<RowDataPacket[]>(
    "SELECT 1 FROM blog_views WHERE blog_id = ? AND ip = ? AND view_hour = ?",
    [id, ip, hour],
  );

  if (seen.length === 0) {
    await db.execute("INSERT IGNORE INTO blog (id) VALUES (?)", [id]);
    await db.execute(
      "INSERT IGNORE INTO blog_views (blog_id, ip, view_hour) VALUES (?, ?, ?)",
      [id, ip, hour],
    );

    const [countRows] = await db.execute<RowDataPacket[]>(
      "SELECT COUNT(*) AS total FROM blog_views WHERE blog_id = ?",
      [id],
    );
    await db.execute("UPDATE blog SET views = ? WHERE id = ?", [
      Number(countRows[0]?.total ?? 0),
      id,
    ]);
  }

  const [rows] = await db.execute<RowDataPacket[]>(
    "SELECT views FROM blog WHERE id = ?",
    [id],
  );
  return { views: Number(rows[0]?.views ?? 0) };
}

export interface LikeResult {
  likes: number;
  liked: boolean;
}

/** Toggles the like for this IP and returns the authoritative count. */
export async function toggleBlogLike(
  id: string,
  ip: string,
): Promise<LikeResult | null> {
  const db = getDb();
  if (!db) return null;

  if (!validateId(id)) throw new TypeError("missing");
  if (isActionRateLimited(ip, "blog_like")) throw new RangeError("rate");

  incrementActionRateLimit(ip, "blog_like");
  if (!(await blogExists(id))) throw new TypeError("missing");

  const connection = await db.getConnection();
  try {
    await connection.beginTransaction();

    await connection.execute("INSERT IGNORE INTO blog (id) VALUES (?)", [id]);

    const [existing] = await connection.execute<RowDataPacket[]>(
      "SELECT 1 FROM blog_likes WHERE blog_id = ? AND ip = ?",
      [id, ip],
    );
    const wasLiked = existing.length > 0;

    if (wasLiked) {
      await connection.execute(
        "DELETE FROM blog_likes WHERE blog_id = ? AND ip = ?",
        [id, ip],
      );
    } else {
      await connection.execute(
        "INSERT INTO blog_likes (blog_id, ip) VALUES (?, ?)",
        [id, ip],
      );
    }

    const [countRows] = await connection.execute<RowDataPacket[]>(
      "SELECT COUNT(*) AS total FROM blog_likes WHERE blog_id = ?",
      [id],
    );
    await connection.execute("UPDATE blog SET likes = ? WHERE id = ?", [
      Number(countRows[0]?.total ?? 0),
      id,
    ]);

    await connection.commit();

    return { likes: Number(countRows[0]?.total ?? 0), liked: !wasLiked };
  } catch (error) {
    await connection.rollback();
    throw error;
  } finally {
    connection.release();
  }
}
