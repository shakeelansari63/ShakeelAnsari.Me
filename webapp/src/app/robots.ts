import type { MetadataRoute } from "next";
import { absoluteUrl, origin } from "@/lib/seo";

// Resolve `SEO_DOMAIN` per request (Hostinger injects env vars at build and
// runtime; dynamic keeps local previews consistent without rebuilding).
export const dynamic = "force-dynamic";

/**
 * `/robots.txt`
 *
 * The site is fully crawlable; only the admin console is disallowed.
 */
export default function robots(): MetadataRoute.Robots {
  return {
    rules: [
      {
        userAgent: "*",
        allow: "/",
        disallow: ["/admin"],
      },
    ],
    sitemap: absoluteUrl("/sitemap.xml"),
    // `Host` expects a bare host name, so drop the scheme.
    host: origin().replace(/^https?:\/\//, ""),
  };
}
