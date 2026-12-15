import { getBlogPage } from "@/lib/blog";
import { json } from "@/lib/http";

export const dynamic = "force-dynamic";

/** `GET /api/blogs?page=&limit=` — DB first, markdown fallback. */
export async function GET(request: Request) {
  const { searchParams } = new URL(request.url);

  const rawPage = Number.parseInt(searchParams.get("page") ?? "1", 10);
  const rawLimit = Number.parseInt(searchParams.get("limit") ?? "5", 10);
  const page = Number.isFinite(rawPage) ? Math.max(1, rawPage) : 1;
  const limit = Number.isFinite(rawLimit)
    ? Math.max(1, Math.min(50, rawLimit))
    : 5;

  return json(await getBlogPage(page, limit));
}
