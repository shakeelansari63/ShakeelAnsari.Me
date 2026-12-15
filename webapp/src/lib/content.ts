import fs from "node:fs";
import path from "node:path";

/**
 * Content helpers — a direct port of `api/src/helpers.php`.
 *
 * Markdown content lives in `blogs/`, `products/` and `tutorial/` at the
 * repository root and is mirrored into `webapp/content/` by
 * `scripts/sync-content.mjs` before every build, so the same code works in
 * dev, in a normal `next build` and in Hostinger's standalone bundle.
 */

const CONTENT_MARKERS = ["blogs", "tutorial", "products"];

let cachedContentRoot: string | null = null;

/** Directory that contains `blogs/`, `products/` and `tutorial/`. */
export function contentRoot(): string {
  if (cachedContentRoot) return cachedContentRoot;

  const candidates = [
    process.env.CONTENT_ROOT,
    path.join(process.cwd(), "content"),
    path.join(process.cwd(), "..", "content"),
    process.cwd(),
    path.resolve(process.cwd(), ".."),
    path.resolve(process.cwd(), "..", ".."),
  ].filter((candidate): candidate is string => Boolean(candidate));

  for (const candidate of candidates) {
    if (
      CONTENT_MARKERS.some((marker) =>
        fs.existsSync(path.join(candidate, marker)),
      )
    ) {
      cachedContentRoot = candidate;
      return candidate;
    }
  }

  cachedContentRoot = path.join(process.cwd(), "content");
  return cachedContentRoot;
}

export function blogsDir(): string {
  return path.join(contentRoot(), "blogs");
}

export function learnDir(): string {
  return path.join(contentRoot(), "tutorial");
}

export function productsDir(): string {
  return path.join(contentRoot(), "products");
}

export interface Frontmatter {
  title: string;
  excerpt: string;
  description: string;
  image: string;
  date: string;
  readTime: string;
  tags: string[];
  bannerImage: string;
  content: string;
}

export function parseFrontmatter(raw: string): Frontmatter {
  const meta: Frontmatter = {
    title: "",
    excerpt: "",
    description: "",
    image: "",
    date: "",
    readTime: "",
    tags: [],
    bannerImage: "",
    content: raw,
  };

  const match = /^---\s*\n([\s\S]*?)\n---\s*\n([\s\S]*)$/.exec(raw);
  if (!match) return meta;

  const frontmatter = match[1];
  meta.content = match[2].trim();

  for (const line of frontmatter.split("\n")) {
    const field = /^(\w+):\s*(.+)$/.exec(line.trim());
    if (!field) continue;
    const key = field[1];
    const value = field[2].trim();

    if (key === "tags") {
      meta.tags = value.split(",").map((tag) => tag.trim());
    } else if (key in meta && key !== "tags" && key !== "content") {
      (meta as unknown as Record<string, string>)[key] = value;
    }
  }

  return meta;
}

export function validateId(
  id: string,
  pattern: RegExp = /^[a-zA-Z0-9_@.\-/]+$/,
): boolean {
  return pattern.test(id);
}

/**
 * Normalize a DB/content-derived path segment and reject traversal.
 * Returns null for empty, ".", "..", or anything outside the safe charset.
 */
export function safePathSegment(value: string): string | null {
  const normalized = value.replace(/\\/g, "/").trim();
  if (normalized === "" || normalized === "." || normalized === "..") return null;
  if (normalized.includes("/")) return null;
  if (!validateId(normalized, /^[a-zA-Z0-9_@.-]+$/)) return null;
  return normalized;
}

export function rewriteImageUrls(content: string, blogId = ""): string {
  if (blogId !== "" && validateId(blogId)) {
    const id = path.basename(blogId);
    let output = content.replace(
      /\]\((?!https?:\/\/|\/|#|data:)([^)\s]+)\)/g,
      `](/api/blogs/${id}/images/$1)`,
    );
    output = output.split(`](/api/blogs/${id}/images/images/`).join(
      `](/api/blogs/${id}/images/`,
    );
    return output;
  }
  return content.replace(/\]\((images\/)/g, "](/api/blogs/$1");
}

export function rewriteLearnImageUrls(content: string, folder: string): string {
  if (!validateId(folder, /^[a-zA-Z0-9_-]+$/)) return content;
  return content.replace(
    /\]\(images\//g,
    `](/api/learn/images/${path.basename(folder)}/`,
  );
}

export function rewriteProductImageUrls(content: string, id: string): string {
  return content.replace(/\]\((images\/)/g, `](/api/products/${id}/$1`);
}

export function resolveBlogFile(id: string, mdFile?: string | null): string | null {
  if (!validateId(id)) return null;
  const safeId = path.basename(id);
  const candidates: string[] = [];

  if (mdFile) {
    const normalized = mdFile.replace(/\\/g, "/");
    if (
      !normalized.includes("..") &&
      !normalized.startsWith("/") &&
      validateId(normalized, /^[a-zA-Z0-9_@.\-/]+$/)
    ) {
      candidates.push(
        path.join(blogsDir(), path.basename(path.dirname(normalized)), path.basename(normalized)),
      );
      candidates.push(path.join(blogsDir(), normalized));
    }
  }

  candidates.push(path.join(blogsDir(), safeId, "blog.md"));
  // Legacy flat layout fallback
  candidates.push(path.join(blogsDir(), `${safeId}.md`));

  for (const file of candidates) {
    if (isFile(file)) return file;
  }
  return null;
}

export function resolveBlogBanner(id: string, banner: string): string {
  if (
    banner === "" ||
    banner.includes("://") ||
    banner.startsWith("/")
  ) {
    return banner;
  }
  if (!validateId(id)) return banner;
  // Frontmatter holds just the filename; images live in the blog folder
  return `/api/blogs/${path.basename(id)}/images/${path.basename(banner)}`;
}

export function isPlaceholderMeta(value: string): boolean {
  const trimmed = value.trim();
  return trimmed === "" || /^\.{2,}$/.test(trimmed);
}

export function resolveProductImage(id: string, image: string): string {
  const trimmed = image.trim();
  if (isPlaceholderMeta(trimmed)) return "";
  if (trimmed.includes("://") || trimmed.startsWith("/")) return trimmed;
  if (!validateId(id, /^[a-zA-Z0-9_-]+$/)) return "";

  const safeId = path.basename(id);
  const name = path.basename(trimmed.replace(/\\/g, "/"));
  if (!validateId(name, /^[a-zA-Z0-9_.-]+$/)) return "";
  if (!isFile(path.join(productsDir(), safeId, "images", name))) return "";

  return `/api/products/${encodeURIComponent(safeId)}/images/${encodeURIComponent(name)}`;
}

export interface ProductMeta {
  id: string;
  title: string;
  description: string;
  image: string;
  tags: string[];
  content: string;
}

export function productMeta(id: string): ProductMeta | null {
  if (!validateId(id, /^[a-zA-Z0-9_-]+$/)) return null;
  const safeId = path.basename(id);
  const file = path.join(productsDir(), safeId, "index.md");
  if (!isFile(file)) return null;

  const raw = fs.readFileSync(file, "utf8");
  const meta = parseFrontmatter(raw);
  const content = meta.content ?? "";

  let title = (meta.title ?? "").trim();
  if (isPlaceholderMeta(title)) {
    const image = /!\[([^\]]+)\]\([^)]*\)/.exec(content);
    const heading = /^#{1,6}\s+(.+)$/m.exec(content);
    if (image) {
      title = image[1].trim();
    } else if (heading) {
      title = heading[1].trim();
    } else {
      title = ucwords(safeId.replace(/[-_]/g, " "));
    }
  }

  let description = (meta.description ?? "").trim();
  if (isPlaceholderMeta(description)) {
    description = markdownExcerpt(content);
  }

  let image = resolveProductImage(safeId, meta.image ?? "");
  if (image === "") {
    const markdownImage = /!\[[^\]]*\]\(([^)\s]+)\)/.exec(content);
    if (markdownImage) image = resolveProductImage(safeId, markdownImage[1]);
  }

  const tags = (meta.tags ?? []).filter((tag) => !isPlaceholderMeta(tag));

  return { id: safeId, title, description, image, tags, content };
}

export function markdownExcerpt(content: string, length = 160): string {
  let text = content.replace(/!\[[^\]]*\]\([^)]*\)/gs, " ");
  text = text.replace(/\[([^\]]*)\]\([^)]*\)/gs, "$1");
  text = text.replace(/```[\s\S]*?```/g, " ");
  text = text.replace(/`[^`]*`/g, " ");
  text = text.replace(/[#>*_~\-|[\]]+/g, " ");
  text = text.replace(/\s+/gu, " ").trim();

  if (text.length > length) {
    text = `${text.slice(0, length).replace(/[.,;: ]+$/, "")}…`;
  }
  return text;
}

export function ucwords(value: string): string {
  return value.replace(/\b\w/g, (character) => character.toUpperCase());
}

/** Case-insensitive listing of a directory, returning names only. */
export function listDirectories(directory: string): string[] {
  try {
    return fs
      .readdirSync(directory, { withFileTypes: true })
      .filter((entry) => entry.isDirectory())
      .map((entry) => entry.name)
      .sort();
  } catch {
    return [];
  }
}

export function listFiles(directory: string): string[] {
  try {
    return fs
      .readdirSync(directory, { withFileTypes: true })
      .filter((entry) => entry.isFile())
      .map((entry) => entry.name)
      .sort();
  } catch {
    return [];
  }
}

export function isFile(file: string): boolean {
  try {
    return fs.statSync(file).isFile();
  } catch {
    return false;
  }
}

export const MIME_TYPES: Record<string, string> = {
  jpg: "image/jpeg",
  jpeg: "image/jpeg",
  png: "image/png",
  gif: "image/gif",
  svg: "image/svg+xml",
  webp: "image/webp",
  bmp: "image/bmp",
};
