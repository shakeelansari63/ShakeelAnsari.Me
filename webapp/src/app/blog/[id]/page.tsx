import type { Metadata } from "next";
import { notFound } from "next/navigation";
import BlogReaderPage from "@/views/BlogReaderPage";
import JsonLd from "@/components/seo/JsonLd";
import {
  getBlog,
  getBlogContent,
  getRelatedBlogs,
  type RelatedBlog,
} from "@/lib/blog";
import {
  absoluteImage,
  absoluteUrl,
  canonicalPath,
  jsonLdBlogPosting,
  buildMetadata,
} from "@/lib/seo";
import { settings } from "@/data/settings";

export const dynamic = "force-dynamic";

interface RouteProps {
  params: Promise<{ id: string }>;
}

export async function generateMetadata({ params }: RouteProps): Promise<Metadata> {
  const { id } = await params;
  const post = await getBlog(id);
  if (!post) {
    return { title: "Blog not found", robots: { index: false, follow: true } };
  }

  return buildMetadata({
    title: post.title,
    description: post.excerpt,
    path: canonicalPath("/blog", post.id),
    type: "article",
    image: post.bannerImage,
    keywords: post.tags,
    publishedTime: post.date,
  });
}

export default async function BlogPostRoute({ params }: RouteProps) {
  const { id } = await params;
  if (!settings.showBlogs) notFound();

  const post = await getBlog(id);
  if (!post) notFound();

  const [content, related] = await Promise.all([
    getBlogContent(post.id),
    getRelatedBlogs(post.id),
  ]);

  // The PHP related endpoint returned a subset of BlogPost; the UI only uses
  // the presentational fields, so widen it here without inventing counts.
  const relatedPosts = related.map((item: RelatedBlog) => ({
    ...item,
    tags: [],
    views: 0,
    likes: 0,
  }));

  const canonical = absoluteUrl(canonicalPath("/blog", post.id));
  const image = post.bannerImage ? absoluteImage(post.bannerImage) : "";

  return (
    <>
      <JsonLd
        data={jsonLdBlogPosting({
          title: post.title,
          excerpt: post.excerpt,
          date: post.date,
          image,
          canonical,
        })}
      />
      <BlogReaderPage post={post} content={content} related={relatedPosts} />
    </>
  );
}
