import crypto from "node:crypto";
import { SignJWT, jwtVerify } from "jose";
import { env } from "./env";

/**
 * Admin authentication — JWT (HS256) like the PHP backend, but with `jose`.
 * Tokens keep the same shape: `{ sub, iat, exp }` and a 24 hour lifetime.
 */

const TOKEN_LIFETIME_SECONDS = 24 * 60 * 60;

function secretKey(): Uint8Array | null {
  const secret = env.jwtSecret;
  if (!secret || secret.length < 16) {
    console.error("JWT_SECRET is missing or too short (minimum 16 characters)");
    return null;
  }
  return new TextEncoder().encode(secret);
}

export function adminConfigured(): boolean {
  return Boolean(env.adminUsername && env.adminPassword && env.jwtSecret.length >= 16);
}

function constantTimeEquals(a: string, b: string): boolean {
  const left = Buffer.from(a, "utf8");
  const right = Buffer.from(b, "utf8");
  if (left.length !== right.length) return false;
  return crypto.timingSafeEqual(left, right);
}

export function credentialsMatch(username: string, password: string): boolean {
  if (!env.adminUsername || !env.adminPassword) return false;
  const userMatches = constantTimeEquals(env.adminUsername, username);
  const passwordMatches = constantTimeEquals(env.adminPassword, password);
  return userMatches && passwordMatches;
}

export async function issueAdminToken(username: string): Promise<string | null> {
  const key = secretKey();
  if (!key) return null;

  const issuedAt = Math.floor(Date.now() / 1000);
  return new SignJWT({})
    .setProtectedHeader({ alg: "HS256", typ: "JWT" })
    .setSubject(username)
    .setIssuedAt(issuedAt)
    .setExpirationTime(issuedAt + TOKEN_LIFETIME_SECONDS)
    .sign(key);
}

export async function verifyAdmin(request: Request): Promise<boolean> {
  const key = secretKey();
  if (!key) return false;

  const header = request.headers.get("authorization") ?? "";
  if (!header.startsWith("Bearer ")) return false;

  try {
    await jwtVerify(header.slice(7), key, { algorithms: ["HS256"] });
    return true;
  } catch {
    return false;
  }
}
