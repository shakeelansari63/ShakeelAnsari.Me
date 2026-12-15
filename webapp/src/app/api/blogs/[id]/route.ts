import { getBlog } from "@/lib/blog";
import { absoluteImage, absoluteUrl, canonicalPath, jsonLdBlogPosting } from "@/lib/seo";
import { apiError, json } from "@/lib/http";

export const dynamic = "force-dynamic";

interface RouteProps {
  params: Promise<{ id: string }>;
}

/** `GET /api/blogs/{id}` */
export async function GET(_request: Request, { params }: RouteProps) {
  const { id } = await params;
  const post = await getBlog(id);
  if (!post) return apiError("Blog not found", 404);

  const canonical = absoluteUrl(canonicalPath("/blog", post.id));

  return json({
    ...post,
    jsonLd: jsonLdBlogPosting({
      title: post.title,
      excerpt: post.excerpt,
      date: post.date,
      image: post.bannerImage ? absoluteImage(post.bannerImage) : "",
      canonical,
    }),
  });
}
