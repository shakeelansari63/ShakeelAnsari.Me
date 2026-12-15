import type { Metadata } from "next";
import { notFound } from "next/navigation";
import BlogPage from "@/views/BlogPage";
import { getBlogPage } from "@/lib/blog";
import { buildMetadata, site } from "@/lib/seo";
import { settings } from "@/data/settings";

export const dynamic = "force-dynamic";

export function generateMetadata(): Metadata {
  const defaults = site();
  return buildMetadata({
    title: "Blogs",
    description: `Read blogs by ${defaults.name} on data engineering, AI, and software development.`,
    path: "/blog",
  });
}

export default async function BlogsRoute() {
  if (!settings.showBlogs) notFound();

  const initial = await getBlogPage(1, 6);
  return <BlogPage initial={initial} />;
}
