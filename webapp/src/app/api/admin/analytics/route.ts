import { getAnalytics } from "@/lib/analytics";
import { verifyAdmin } from "@/lib/auth";
import { getDb } from "@/lib/db";
import { apiError, json } from "@/lib/http";

export const dynamic = "force-dynamic";

/** `POST /api/admin/analytics` */
export async function POST(request: Request) {
  if (!getDb()) return apiError("Database not available", 503);
  if (!(await verifyAdmin(request))) return apiError("Unauthorized", 401);

  let blogId: string | null = null;
  try {
    const body = (await request.json()) as { blog_id?: unknown };
    if (typeof body.blog_id === "string" && body.blog_id !== "") {
      blogId = body.blog_id;
    }
  } catch {
    blogId = null;
  }

  try {
    const payload = await getAnalytics(blogId);
    if (!payload) return apiError("Database not available", 503);
    return json(payload);
  } catch (error) {
    console.error("Analytics query failed:", error);
    return apiError("Database error", 500);
  }
}
