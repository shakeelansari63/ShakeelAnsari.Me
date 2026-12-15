import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

/**
 * File-based rate limiting, ported 1:1 from `api/src/helpers.php`.
 *
 * Kept on disk (temp dir) so it survives between requests without adding a
 * Redis dependency, and so a single Node process is not required.
 */

function digest(value: string): string {
  return crypto.createHash("md5").update(value).digest("hex");
}

function attemptsFile(ip: string): string {
  return path.join(os.tmpdir(), `login_attempts_${digest(ip)}.lock`);
}

function actionRateFile(ip: string, action: string): string {
  return path.join(os.tmpdir(), `rate_limit_${action}_${digest(ip)}.lock`);
}

function readCount(file: string): number {
  try {
    return Number.parseInt(fs.readFileSync(file, "utf8").slice(0, 1024) || "0", 10) || 0;
  } catch {
    return 0;
  }
}

function fileAgeSeconds(file: string): number | null {
  try {
    return (Date.now() - fs.statSync(file).mtimeMs) / 1000;
  } catch {
    return null;
  }
}

export function isRateLimited(ip: string, max = 5, windowSeconds = 900): boolean {
  const file = attemptsFile(ip);
  const age = fileAgeSeconds(file);
  if (age === null) return false;

  if (age > windowSeconds) {
    try {
      fs.unlinkSync(file);
    } catch {
      // ignore
    }
    return false;
  }

  return readCount(file) >= max;
}

export function incrementAttempts(ip: string): void {
  const file = attemptsFile(ip);
  try {
    const current = readCount(file);
    fs.writeFileSync(file, String(current + 1));
  } catch {
    // ignore
  }
}

export function resetAttempts(ip: string): void {
  try {
    fs.unlinkSync(attemptsFile(ip));
  } catch {
    // ignore
  }
}

export function isActionRateLimited(
  ip: string,
  action: string,
  max = 60,
  windowSeconds = 60,
): boolean {
  const file = actionRateFile(ip, action);
  const age = fileAgeSeconds(file);
  if (age === null) return false;

  if (age > windowSeconds) {
    try {
      fs.unlinkSync(file);
    } catch {
      // ignore
    }
    return false;
  }

  return readCount(file) >= max;
}

export function incrementActionRateLimit(ip: string, action: string): void {
  const file = actionRateFile(ip, action);
  try {
    const current = readCount(file);
    fs.writeFileSync(file, String(current + 1));
  } catch {
    // ignore
  }
}
