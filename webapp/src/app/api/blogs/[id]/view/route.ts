import path from "node:path";
import { recordBlogView } from "@/lib/blog-stats";
import { clientIp } from "@/lib/client-ip";
import { apiError, json } from "@/lib/http";

export const dynamic = "force-dynamic";

interface RouteProps {
  params: Promise<{ id: string }>;
}

/** `POST /api/blogs/{id}/view` */
export async function POST(request: Request, { params }: RouteProps) {
  const id = path.basename((await params).id);
  const ip = clientIp(request);

  try {
    const result = await recordBlogView(id, ip);
    if (!result) return apiError("Database not available", 503);
    return json(result);
  } catch (error) {
    if (error instanceof RangeError) return apiError("Too many requests", 429);
    if (error instanceof TypeError) return apiError("Blog not found", 404);
    console.error("Failed to record blog view:", error);
    return apiError("Database error", 500);
  }
}
