import fs from "node:fs";
import { NextResponse } from "next/server";

/** JSON response with the same `{ error }` shape the PHP API used. */
export function json(data: unknown, status = 200): NextResponse {
  const response = NextResponse.json(data, { status });
  response.headers.set("Cache-Control", "no-store");
  return response;
}

export function apiError(message: string, status = 400): NextResponse {
  return json({ error: message }, status);
}

const MIME_TYPES: Record<string, string> = {
  jpg: "image/jpeg",
  jpeg: "image/jpeg",
  png: "image/png",
  gif: "image/gif",
  svg: "image/svg+xml",
  webp: "image/webp",
  bmp: "image/bmp",
};

export function mimeFor(file: string): string | null {
  const extension = file.split(".").pop()?.toLowerCase() ?? "";
  return MIME_TYPES[extension] ?? null;
}

/**
 * Streams an image from disk. Content is immutable per URL (the file name is
 * part of the content path), so it can be cached for a day.
 */
export function imageResponse(file: string, mime: string): NextResponse {
  const body = fs.readFileSync(file);
  return new NextResponse(new Uint8Array(body), {
    status: 200,
    headers: {
      "Content-Type": mime,
      "Cache-Control": "public, max-age=86400",
    },
  });
}
