import { getRelatedBlogs } from "@/lib/blog";
import { json } from "@/lib/http";

export const dynamic = "force-dynamic";

interface RouteProps {
  params: Promise<{ id: string }>;
}

/** `GET /api/blogs/{id}/related` */
export async function GET(_request: Request, { params }: RouteProps) {
  const { id } = await params;
  return json({ data: await getRelatedBlogs(id) });
}
