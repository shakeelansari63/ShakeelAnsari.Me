import { isIP } from "node:net";
import type { RowDataPacket } from "mysql2";
import type { Pool } from "mysql2/promise";

/**
 * IP geolocation for the analytics dashboard — a port of
 * `resolveLocation()`/`lookupIpApi()`/`lookupHoskesGeoPlugin()` from
 * `api/src/helpers.php`.
 *
 * Results are cached in `ip_location` so the free providers are queried once
 * per IP. Failures are cached for 5 minutes (`??` country code) so an outage
 * does not turn every page load into an HTTP lookup.
 */

export interface Location {
  country: string;
  country_code: string;
  region: string;
  city: string;
}

const UNKNOWN: Location = {
  country: "Unknown",
  country_code: "??",
  region: "",
  city: "",
};

const LOCAL: Location = {
  country: "Local",
  country_code: "XX",
  region: "",
  city: "",
};

function isPrivateOrReserved(ip: string): boolean {
  if (ip === "::1" || ip === "localhost") return true;
  if (isIP(ip) === 4) {
    const [a, b] = ip.split(".").map(Number);
    return (
      a === 0 ||
      a === 10 ||
      a === 127 ||
      (a === 169 && b === 254) ||
      (a === 172 && b >= 16 && b <= 31) ||
      (a === 192 && b === 168) ||
      (a === 100 && b >= 64 && b <= 127) ||
      a >= 224
    );
  }
  if (isIP(ip) === 6) {
    const normalized = ip.toLowerCase();
    return (
      normalized === "::1" ||
      normalized.startsWith("fc") ||
      normalized.startsWith("fd") ||
      normalized.startsWith("fe80") ||
      normalized.startsWith("::ffff:127.")
    );
  }
  return true;
}

async function lookupIpApi(ip: string): Promise<Location | null> {
  try {
    const response = await fetch(
      `https://ip-api.com/json/${encodeURIComponent(ip)}?fields=status,country,countryCode,region,regionName,city`,
      { signal: AbortSignal.timeout(3000), cache: "no-store" },
    );
    if (!response.ok) return null;
    const data = (await response.json()) as Record<string, unknown>;
    if (data.status !== "success") return null;
    return {
      country: String(data.country ?? ""),
      country_code: String(data.countryCode ?? ""),
      region: String(data.regionName ?? data.region ?? ""),
      city: String(data.city ?? ""),
    };
  } catch {
    return null;
  }
}

async function lookupHoskesGeoPlugin(ip: string): Promise<Location | null> {
  try {
    const response = await fetch(
      `https://geoapi-hoskes.onrender.com/json.gp?ip=${encodeURIComponent(ip)}`,
      { signal: AbortSignal.timeout(3000), cache: "no-store" },
    );
    if (!response.ok) return null;
    const data = (await response.json()) as Record<string, unknown>;
    if (Number(data.hoskes_locplugin_status ?? 0) !== 200) return null;
    return {
      country: String(data.hoskes_locplugin_countryName ?? ""),
      country_code: String(data.hoskes_locplugin_countryCode ?? ""),
      region: String(data.hoskes_locplugin_region ?? ""),
      city: String(data.hoskes_locplugin_city ?? ""),
    };
  } catch {
    return null;
  }
}

async function cacheLocation(
  db: Pool,
  ip: string,
  location: Location,
): Promise<void> {
  try {
    await db.execute(
      `INSERT INTO ip_location (ip, country, country_code, region, city)
       VALUES (?, ?, ?, ?, ?)
       ON DUPLICATE KEY UPDATE
         country = VALUES(country),
         country_code = VALUES(country_code),
         region = VALUES(region),
         city = VALUES(city)`,
      [
        ip,
        location.country,
        location.country_code,
        location.region ?? "",
        location.city ?? "",
      ],
    );
  } catch (error) {
    console.error("Failed to cache IP location:", error);
  }
}

export async function resolveLocation(
  ip: string,
  db: Pool,
): Promise<Location> {
  if (isPrivateOrReserved(ip)) return LOCAL;

  try {
    const [rows] = await db.execute<RowDataPacket[]>(
      "SELECT country, country_code, region, city, updated_at FROM ip_location WHERE ip = ?",
      [ip],
    );
    const cached = rows[0];
    if (cached) {
      const location: Location = {
        country: String(cached.country ?? ""),
        country_code: String(cached.country_code ?? ""),
        region: String(cached.region ?? ""),
        city: String(cached.city ?? ""),
      };
      if (location.country_code !== "??") return location;

      const updatedAt = Date.parse(String(cached.updated_at ?? ""));
      if (Number.isFinite(updatedAt) && Date.now() - updatedAt < 300_000) {
        return location;
      }
    }
  } catch (error) {
    console.error("Failed to read IP location cache:", error);
  }

  const primary = await lookupIpApi(ip);
  if (primary) {
    await cacheLocation(db, ip, primary);
    return primary;
  }

  const secondary = await lookupHoskesGeoPlugin(ip);
  if (secondary) {
    await cacheLocation(db, ip, secondary);
    return secondary;
  }

  await cacheLocation(db, ip, UNKNOWN);
  return UNKNOWN;
}
