import { isIP } from "node:net";
import { env } from "./env";

/**
 * Client IP resolution for rate limiting and view/like de-duplication.
 *
 * Next.js route handlers do not expose the socket address, so the client IP
 * comes from the proxy headers. The *right-most* valid entry is used because
 * that is the hop appended by the closest proxy — anything to its left can be
 * spoofed by the caller. `TRUSTED_PROXIES` lets you ignore the hosting proxy
 * itself when it adds multiple hops.
 */

function isPrivate(ip: string): boolean {
  if (isIP(ip) === 4) {
    const [first, second] = ip.split(".").map(Number);
    if (first === 10 || first === 127) return true;
    if (first === 192 && second === 168) return true;
    if (first === 172 && second >= 16 && second <= 31) return true;
    if (first === 169 && second === 254) return true;
    return false;
  }
  const normalized = ip.toLowerCase();
  return (
    normalized === "::1" ||
    normalized.startsWith("fc") ||
    normalized.startsWith("fd") ||
    normalized.startsWith("fe80")
  );
}

export function clientIp(request: Request): string {
  const forwarded = request.headers.get("x-forwarded-for") ?? "";
  const candidates = forwarded
    .split(",")
    .map((entry) => entry.trim())
    .filter((entry) => isIP(entry) !== 0);

  if (candidates.length > 0) {
    const trusted = new Set(env.trustedProxies);
    const usable = candidates.filter((ip) => !trusted.has(ip));
    const pool = usable.length > 0 ? usable : candidates;
    // Walk from the right: the last non-private hop is the real client.
    for (let index = pool.length - 1; index >= 0; index -= 1) {
      if (!isPrivate(pool[index])) return pool[index];
    }
    return pool[pool.length - 1];
  }

  const realIp = request.headers.get("x-real-ip")?.trim();
  if (realIp && isIP(realIp) !== 0) return realIp;

  return "127.0.0.1";
}
