/**
 * Server-side environment access.
 *
 * Every value is optional: the app runs in a degraded, file-only mode when the
 * database (and/or admin credentials) are not configured — exactly like the
 * previous PHP backend. CI substitutes the `[{#SEO-...#}]` placeholders in the
 * source files; these environment variables are the runtime equivalent and win
 * when present.
 */

function pick(...values: Array<string | undefined>): string {
  for (const value of values) {
    const trimmed = value?.trim();
    if (trimmed) return trimmed;
  }
  return "";
}

function stripQuotes(value: string): string {
  if (
    (value.startsWith("'") && value.endsWith("'")) ||
    (value.startsWith('"') && value.endsWith('"'))
  ) {
    return value.slice(1, -1);
  }
  return value;
}

export const env = {
  appEnv: pick(process.env.APP_ENV, "production"),
  appUrl: stripQuotes(pick(process.env.APP_URL)),

  dbHost: stripQuotes(pick(process.env.DB_HOST)),
  dbPort: stripQuotes(pick(process.env.DB_PORT, "3306")),
  dbName: stripQuotes(pick(process.env.DB_NAME)),
  dbUser: stripQuotes(pick(process.env.DB_USER)),
  dbPass: stripQuotes(pick(process.env.DB_PASS)),

  adminUsername: pick(process.env.ADMIN_USERNAME),
  adminPassword: stripQuotes(pick(process.env.ADMIN_PASSWORD)),
  jwtSecret: stripQuotes(pick(process.env.JWT_SECRET)),

  trustedProxies: pick(process.env.TRUSTED_PROXIES)
    .split(",")
    .map((entry) => entry.trim())
    .filter(Boolean),
};

export const isDevelopment = env.appEnv === "development";
