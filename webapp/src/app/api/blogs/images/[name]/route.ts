import { apiError } from "@/lib/http";

/**
 * Legacy shared-folder image URLs (`/api/blogs/images/{name}`) were retired in
 * favour of per-blog folders. Keep answering 410 so old cached content gets a
 * definitive signal instead of a 404.
 */
export function GET() {
  return apiError("Image not found", 410);
}
