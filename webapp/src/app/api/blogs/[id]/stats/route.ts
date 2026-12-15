import { readBlogStats } from "@/lib/blog-stats";
import { clientIp } from "@/lib/client-ip";
import { apiError, json } from "@/lib/http";
import path from "node:path";

export const dynamic = "force-dynamic";

interface RouteProps {
  params: Promise<{ id: string }>;
}

/** `GET /api/blogs/{id}/stats` */
export async function GET(request: Request, { params }: RouteProps) {
  const stats = await readBlogStats(
    path.basename((await params).id),
    clientIp(request),
  );
  if (!stats) return apiError("Database not available", 503);

  return json(stats);
}
