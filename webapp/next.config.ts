import type { NextConfig } from "next";

/**
 * Next.js configuration for shakeelansari.me.
 *
 * Keep this as an exported **object** — Hostinger wraps the file to force
 * `output: "standalone"`, and a function config would break that wrapper.
 * See https://docs.hostinger.com/node.js/overview-1/next
 */
const nextConfig: NextConfig = {
  reactStrictMode: true,
  poweredByHeader: false,
  // `mysql2` ships native/optional requires; keep it out of the bundler.
  serverExternalPackages: ["mysql2"],
  // The markdown content is mirrored into `webapp/content` by
  // scripts/sync-content.mjs. Teach the output-file tracer about it so
  // `output: "standalone"` deployments keep the files at runtime.
  outputFileTracingIncludes: {
    "/**": ["./content/**/*"],
  },
  // Hostinger sets `output: "standalone"` itself. Locally we opt in with
  // BUILD_STANDALONE=1 to produce the same artifact (used by the Docker test).
  ...(process.env.BUILD_STANDALONE === "1"
    ? { output: "standalone" as const }
    : {}),
  async headers() {
    return [
      {
        source: "/:path*",
        headers: [
          { key: "X-Frame-Options", value: "DENY" },
          { key: "X-Content-Type-Options", value: "nosniff" },
          {
            key: "Referrer-Policy",
            value: "strict-origin-when-cross-origin",
          },
          {
            key: "Permissions-Policy",
            value: "camera=(), microphone=(), geolocation=()",
          },
          ...(process.env.NODE_ENV === "production"
            ? [
                {
                  key: "Strict-Transport-Security",
                  value: "max-age=63072000; includeSubDomains; preload",
                },
              ]
            : []),
        ],
      },
    ];
  },
};

export default nextConfig;
