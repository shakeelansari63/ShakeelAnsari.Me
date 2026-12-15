import { createPool as createCallbackPool, type Pool as CallbackPool } from "mysql2";
import type { Pool } from "mysql2/promise";
import { env } from "./env";

/**
 * MySQL access via a small `mysql2` pool.
 *
 * Mirrors the old PDO setup:
 *   - no connection when `DB_HOST` is empty (degraded, file-only mode);
 *   - every session gets `max_execution_time = 30000` (30s query cap);
 *   - prepared statements only, never string-concatenated SQL.
 */

let pool: Pool | null | undefined;

export function getDb(): Pool | null {
  if (pool !== undefined) return pool;

  if (!env.dbHost) {
    pool = null;
    return null;
  }

  try {
    const base: CallbackPool = createCallbackPool({
      host: env.dbHost,
      port: Number.parseInt(env.dbPort, 10) || 3306,
      database: env.dbName || undefined,
      user: env.dbUser || undefined,
      password: env.dbPass || undefined,
      charset: "utf8mb4",
      connectionLimit: 5,
      waitForConnections: true,
      connectTimeout: 5000,
      // DATE/DATETIME columns stay strings, matching the PHP/PDO responses.
      dateStrings: true,
      multipleStatements: false,
    });

    base.on("connection", (connection) => {
      connection.query("SET SESSION max_execution_time = 30000", () => {});
    });

    pool = base.promise();
  } catch (error) {
    console.error("DB pool creation failed:", error);
    pool = null;
  }

  return pool;
}

export function isDbAvailable(): boolean {
  return getDb() !== null;
}

export function parseTags(value: unknown): string[] {
  if (Array.isArray(value)) return value.filter((tag): tag is string => typeof tag === "string");
  if (typeof value !== "string" || value.trim() === "") return [];
  try {
    const parsed = JSON.parse(value);
    return Array.isArray(parsed)
      ? parsed.filter((tag): tag is string => typeof tag === "string")
      : [];
  } catch {
    return [];
  }
}
