import type { Metadata } from "next";
import { seo as publicSeo } from "@/data/seo";

/**
 * Server-side SEO helpers.
 *
 * Next.js owns the document head: pages export `generateMetadata` and the
 * values are rendered on the server and kept up to date during client
 * navigation. There is no client-side head manager, hidden crawler copy, or
 * hand-written `<head>` here — only the documented Metadata API plus JSON-LD
 * where structured data adds value.
 *
 * Resolution order for text values: optional `SEO_*` server env →
 * `NEXT_PUBLIC_SEO_*` → the `[{#SEO-...#}]` placeholder that CI substitutes.
 */

function pick(...values: Array<string | undefined>): string {
  for (const value of values) {
    const trimmed = value?.trim();
    if (trimmed) return trimmed;
  }
  return "";
}

function normaliseDomain(value: string): string {
  return value.replace(/^https?:\/\//i, "").replace(/\/+$/, "");
}

export interface SiteInfo {
  name: string;
  title: string;
  description: string;
  avatar: string;
  github: string;
  linkedin: string;
  twitterUser: string;
  /** Bare host without scheme, e.g. `shakeelansari.me`. */
  domain: string;
  /** Origin without a trailing slash, e.g. `https://shakeelansari.me`. */
  origin: string;
}

export function site(): SiteInfo {
  const domain = normaliseDomain(
    pick(
      process.env.SEO_DOMAIN,
      process.env.NEXT_PUBLIC_SEO_DOMAIN,
      publicSeo.domain,
      process.env.APP_URL,
    ),
  );

  return {
    name: pick(process.env.SEO_NAME, publicSeo.name),
    title: pick(process.env.SEO_TITLE, publicSeo.title),
    description: pick(process.env.SEO_DESC, publicSeo.description),
    avatar: pick(process.env.SEO_AVATAR_URL, publicSeo.avatarUrl),
    github: pick(process.env.SEO_GITHUB_URL, publicSeo.githubUrl),
    linkedin: pick(process.env.SEO_LINKEDIN_URL, publicSeo.linkedinUrl),
    twitterUser: pick(process.env.SEO_TWITTER_USER, publicSeo.twitterUser),
    domain,
    origin: `https://${domain}`,
  };
}

/**
 * `metadataBase` requires a parseable URL. Unsubstituted `[{#SEO-DOMAIN#}]`
 * placeholders (local builds before CI substitutes them) fall back to
 * `APP_URL`, so `next build` and local previews still emit usable URLs.
 */
export function metadataBaseUrl(): URL {
  try {
    return new URL(site().origin);
  } catch {
    return new URL(pick(process.env.APP_URL, "http://localhost:3000"));
  }
}

/** Resolved origin, guaranteed to be a valid URL prefix. */
export function origin(): string {
  return metadataBaseUrl().origin;
}

/** Absolute URL for a site-rooted path. */
export function absoluteUrl(pathname: string): string {
  const base = origin();
  if (!pathname || pathname === "/") return `${base}/`;
  return `${base}${pathname.startsWith("/") ? pathname : `/${pathname}`}`;
}

/** Absolute URL for an image that may be relative to the site root. */
export function absoluteImage(image?: string): string {
  if (!image) return absoluteUrl(site().avatar);
  if (/^https?:\/\//i.test(image)) return image;
  return absoluteUrl(image);
}

export type OgType = "website" | "article";

export interface MetadataOptions {
  /** Plain page title — the root layout adds the `— Site Name` suffix. */
  title: string;
  description?: string;
  /** Site-rooted path used for the canonical URL, e.g. `/blog/my-post`. */
  path?: string;
  type?: OgType;
  image?: string;
  robots?: "index, follow" | "noindex, follow" | "noindex, nofollow";
  keywords?: string[];
  publishedTime?: string;
}

/**
 * Builds a `Metadata` object the way the Next docs describe: canonical via
 * `alternates`, social cards via `openGraph`/`twitter`, and `robots` as an
 * explicit opt-out where a page should not be indexed.
 */
export function buildMetadata(options: MetadataOptions): Metadata {
  const info = site();
  const description = options.description || info.description;
  const canonical = absoluteUrl(options.path ?? "/");
  const image = absoluteImage(options.image);

  return {
    title: options.title,
    description,
    keywords: options.keywords?.filter(Boolean),
    alternates: { canonical },
    robots: options.robots ?? "index, follow",
    openGraph: {
      title: options.title,
      description,
      url: canonical,
      siteName: info.name,
      type: options.type ?? "website",
      images: [{ url: image }],
      ...(options.type === "article" && options.publishedTime
        ? { publishedTime: options.publishedTime }
        : {}),
    },
    twitter: {
      card: "summary_large_image",
      title: options.title,
      description,
      images: [image],
      site: info.twitterUser ? `@${info.twitterUser}` : undefined,
      creator: info.twitterUser ? `@${info.twitterUser}` : undefined,
    },
  };
}

/** Serialises JSON-LD without allowing a `</script>` breakout. */
export function serializeJsonLd(data: Record<string, unknown>): string {
  return JSON.stringify(data).replace(/</g, "\\u003c");
}

export function jsonLdPerson(): Record<string, unknown> {
  const info = site();
  return {
    "@context": "https://schema.org",
    "@type": "Person",
    name: info.name,
    url: absoluteUrl("/"),
    jobTitle: info.title,
    sameAs: [
      info.github,
      info.linkedin,
      info.twitterUser ? `https://twitter.com/${info.twitterUser}` : "",
    ].filter(Boolean),
  };
}

export function jsonLdBlogPosting(post: {
  title: string;
  excerpt: string;
  date: string;
  image: string;
  canonical: string;
}): Record<string, unknown> {
  const info = site();
  const author = {
    "@type": "Person",
    name: info.name,
    url: absoluteUrl("/"),
  };

  return {
    "@context": "https://schema.org",
    "@type": "BlogPosting",
    headline: post.title,
    description: post.excerpt || info.description,
    datePublished: post.date,
    image: post.image || absoluteImage(info.avatar),
    url: post.canonical,
    author,
    publisher: author,
  };
}

export function jsonLdLearningResource(chapter: {
  title: string;
  excerpt: string;
  canonical: string;
}): Record<string, unknown> {
  const info = site();
  return {
    "@context": "https://schema.org",
    "@type": "LearningResource",
    name: chapter.title,
    description: chapter.excerpt || info.description,
    url: chapter.canonical,
    inLanguage: "en",
    learningResourceType: "Tutorial",
    author: { "@type": "Person", name: info.name },
  };
}

export function jsonLdProduct(product: {
  title: string;
  excerpt: string;
  image: string;
  tags: string[];
  canonical: string;
}): Record<string, unknown> {
  const info = site();
  const data: Record<string, unknown> = {
    "@context": "https://schema.org",
    "@type": "Product",
    name: product.title,
    description: product.excerpt || info.description,
    image: product.image || absoluteImage(info.avatar),
    url: product.canonical,
    brand: { "@type": "Brand", name: info.name },
  };

  if (product.tags.length > 0) {
    data.keywords = product.tags.join(", ");
  }

  return data;
}

/** Canonical path for a blog/product/learn URL. */
export function canonicalPath(prefix: string, ...segments: string[]): string {
  return [prefix, ...segments.map((segment) => encodeURIComponent(segment))].join(
    "/",
  );
}
