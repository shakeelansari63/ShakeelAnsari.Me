import fs from "node:fs";
import path from "node:path";
import { productsDir, validateId } from "@/lib/content";
import { apiError, imageResponse, mimeFor } from "@/lib/http";

export const dynamic = "force-dynamic";

interface RouteProps {
  params: Promise<{ id: string; name: string }>;
}

/** `GET /api/products/{id}/images/{name}` */
export async function GET(_request: Request, { params }: RouteProps) {
  const id = path.basename((await params).id);
  const name = path.basename((await params).name);

  if (
    !validateId(id, /^[a-zA-Z0-9_-]+$/) ||
    !validateId(name, /^[a-zA-Z0-9_.-]+$/)
  ) {
    return apiError("Invalid path", 400);
  }

  const file = path.join(productsDir(), id, "images", name);
  if (!fs.existsSync(file) || !fs.statSync(file).isFile()) {
    return apiError("Image not found", 404);
  }

  return imageResponse(file, mimeFor(name) ?? "application/octet-stream");
}
