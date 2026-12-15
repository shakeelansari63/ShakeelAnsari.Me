import fs from "node:fs";
import path from "node:path";
import { learnDir } from "@/lib/content";
import { imageResponse, mimeFor } from "@/lib/http";

export const dynamic = "force-dynamic";

interface RouteProps {
  params: Promise<{ folder: string; name: string }>;
}

const SAFE_FOLDER = /^[a-zA-Z0-9_-]+$/;
const SAFE_NAME = /^[a-zA-Z0-9_.-]+$/;

/**
 * `GET /api/learn/images/{folder}/{name}`
 *
 * Serves a subject image, or the shared default thumbnail when the file is
 * missing. Symlinks are resolved and must stay inside the folder's `images/`
 * directory, so a crafted name cannot escape it.
 */
export async function GET(_request: Request, { params }: RouteProps) {
  const { folder, name } = await params;

  const imagesDir = path.join(learnDir(), folder, "images");
  const defaultThumbnail = path.join(learnDir(), "_default_thumbnail.svg");

  const isValid =
    SAFE_FOLDER.test(folder) &&
    SAFE_NAME.test(name) &&
    !name.includes("..") &&
    !name.startsWith(".") &&
    mimeFor(name) !== null;

  if (!isValid) {
    return new Response("", { status: 400 });
  }

  let resolvedImagesDir: string | null = null;
  try {
    resolvedImagesDir = fs.realpathSync(imagesDir);
  } catch {
    resolvedImagesDir = null;
  }

  let file: string | null = null;
  if (resolvedImagesDir) {
    try {
      const candidate = fs.realpathSync(path.join(resolvedImagesDir, name));
      if (
        candidate.startsWith(resolvedImagesDir + path.sep) &&
        fs.statSync(candidate).isFile()
      ) {
        file = candidate;
      }
    } catch {
      file = null;
    }
  }

  if (file === null) {
    file = defaultThumbnail;
  }

  if (!fs.existsSync(file)) {
    return new Response("", { status: 404 });
  }

  const mime = mimeFor(file) ?? "image/svg+xml";
  return imageResponse(file, mime);
}
