import path from "node:path";
import { blogsDir, isFile, safePathSegment } from "@/lib/content";
import { apiError, imageResponse, mimeFor } from "@/lib/http";

export const dynamic = "force-dynamic";

interface RouteProps {
  params: Promise<{ id: string; name: string }>;
}

/** `GET /api/blogs/{id}/images/{name}` */
export async function GET(_request: Request, { params }: RouteProps) {
  const { id, name } = await params;

  const blogId = safePathSegment(id);
  const fileName = safePathSegment(name);
  if (!blogId || !fileName) return apiError("Image not found", 404);

  const file = path.join(blogsDir(), blogId, fileName);
  if (!isFile(file)) return apiError("Image not found", 404);

  const mime = mimeFor(fileName);
  if (!mime) return apiError("Image not found", 404);

  return imageResponse(file, mime);
}
