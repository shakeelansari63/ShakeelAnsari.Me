import type { MetadataRoute } from "next";
import { listBlogsFromFiles } from "@/lib/blog";
import {
  listChaptersFromFiles,
  listSubjectsFromFiles,
} from "@/lib/learn";
import { listProductIds } from "@/lib/products";
import { absoluteUrl } from "@/lib/seo";

/**
 * `/sitemap.xml` — parity with the old `api/public/sitemap.php`.
 *
 * Blog posts and learning content are read from the markdown sources (which is
 * what the database is synced from), so the sitemap works in degraded mode too.
 */
export const dynamic = "force-dynamic";

export default function sitemap(): MetadataRoute.Sitemap {
  const entries: MetadataRoute.Sitemap = [
    {
      url: absoluteUrl("/"),
      changeFrequency: "weekly",
      priority: 1,
    },
    {
      url: absoluteUrl("/blog"),
      changeFrequency: "weekly",
      priority: 0.9,
    },
    {
      url: absoluteUrl("/expo"),
      changeFrequency: "monthly",
      priority: 0.8,
    },
    {
      url: absoluteUrl("/learn"),
      changeFrequency: "monthly",
      priority: 0.8,
    },
  ];

  for (const post of listBlogsFromFiles()) {
    entries.push({
      url: absoluteUrl(`/blog/${encodeURIComponent(post.id)}`),
      lastModified: post.date || undefined,
      changeFrequency: "monthly",
      priority: 0.9,
    });
  }

  for (const subject of listSubjectsFromFiles()) {
    entries.push({
      url: absoluteUrl(`/learn/${encodeURIComponent(subject.id)}`),
      changeFrequency: "monthly",
      priority: 0.6,
    });

    for (const chapter of listChaptersFromFiles(subject.id)) {
      entries.push({
        url: absoluteUrl(
          `/learn/${encodeURIComponent(subject.id)}/${encodeURIComponent(
            chapter.chapter_id,
          )}`,
        ),
        changeFrequency: "monthly",
        priority: 0.5,
      });
    }
  }

  for (const id of listProductIds()) {
    entries.push({
      url: absoluteUrl(`/product/${encodeURIComponent(id)}`),
      changeFrequency: "monthly",
      priority: 0.6,
    });
  }

  return entries;
}
