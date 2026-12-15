import { NextResponse, type NextRequest } from "next/server";

/**
 * Canonical host + Content-Security-Policy middleware.
 *
 * Two things happen here, both previously implemented in Apache/PHP:
 *
 * 1. `www.` requests are permanently redirected to the bare domain. The
 *    canonical host is taken from configuration, not from the incoming `Host`
 *    header, so a spoofed host cannot be used for an open redirect.
 * 2. Every HTML response gets a nonce-based CSP. Next.js injects inline
 *    bootstrap scripts, so a nonce (plus `'strict-dynamic'` for the chunks
 *    those scripts load) is required instead of `'unsafe-inline'`. The nonce is
 *    forwarded on `x-nonce` so server components can tag their JSON-LD script.
 *
 * Static assets and prefetches skip the CSP work; a header on an immutable
 * asset response is pointless.
 */

function configuredHost(): string | null {
  const raw =
    process.env.SEO_DOMAIN?.trim() ||
    process.env.NEXT_PUBLIC_SEO_DOMAIN?.trim() ||
    "";

  // An unsubstituted `[{#SEO-DOMAIN#}]` placeholder (local builds) has no host
  // to canonicalise, so the redirect is skipped rather than guessed.
  if (!raw || raw.includes("{")) return null;

  return raw
    .replace(/^https?:\/\//i, "")
    .replace(/^www\./i, "")
    .replace(/\/.*$/, "")
    .toLowerCase();
}

export function middleware(request: NextRequest) {
  const host = configuredHost();
  const requestHost = request.headers.get("host")?.toLowerCase() ?? "";
  const isWww =
    host !== null &&
    requestHost.startsWith("www.") &&
    requestHost.replace(/^www\./, "") === host;

  if (isWww) {
    const url = request.nextUrl.clone();
    url.host = host;
    url.protocol = "https";
    url.port = "";
    return NextResponse.redirect(url, 308);
  }

  const nonce = Buffer.from(crypto.randomUUID()).toString("base64");
  const isDev = process.env.NODE_ENV === "development";

  const csp = [
    "default-src 'self'",
    isDev
      ? "script-src 'self' 'unsafe-eval' 'unsafe-inline'"
      : `script-src 'self' 'nonce-${nonce}' 'strict-dynamic'`,
    "style-src 'self' 'unsafe-inline'",
    "font-src 'self' data:",
    "img-src 'self' https: data: blob:",
    `connect-src 'self' https://api.github.com${isDev ? " ws: http://localhost:*" : ""}`,
    "worker-src 'self' blob:",
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
    "frame-ancestors 'none'",
    ...(isDev ? [] : ["upgrade-insecure-requests"]),
  ].join("; ");

  const requestHeaders = new Headers(request.headers);
  requestHeaders.set("x-nonce", nonce);
  requestHeaders.set("Content-Security-Policy", csp);

  const response = NextResponse.next({ request: { headers: requestHeaders } });
  response.headers.set("Content-Security-Policy", csp);
  return response;
}

export const config = {
  matcher: [
    /*
     * Everything except Next.js static files, the favicon, and image
     * optimisation requests.
     */
    {
      source: "/((?!_next/static|_next/image|favicon.svg).*)",
      missing: [
        { type: "header", key: "next-router-prefetch" },
        { type: "header", key: "purpose", value: "prefetch" },
      ],
    },
  ],
};
