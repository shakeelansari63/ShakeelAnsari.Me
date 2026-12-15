import fs from "node:fs";
import path from "node:path";
import type { RowDataPacket } from "mysql2";
import { getDb, parseTags } from "./db";
import {
  blogsDir,
  isFile,
  listDirectories,
  listFiles,
  parseFrontmatter,
  resolveBlogBanner,
  resolveBlogFile,
  rewriteImageUrls,
  validateId,
} from "./content";

export interface BlogListItem {
  id: string;
  title: string;
  excerpt: string;
  date: string;
  readTime: string;
  tags: string[];
  bannerImage: string;
  views: number;
  likes: number;
}

export interface BlogPageResult {
  data: BlogListItem[];
  page: number;
  limit: number;
  total: number;
  totalPages: number;
}

export interface RelatedBlog {
  id: string;
  title: string;
  excerpt: string;
  date: string;
  readTime: string;
}

function mapRow(row: RowDataPacket): BlogListItem {
  return {
    id: String(row.id),
    title: String(row.title ?? ""),
    excerpt: String(row.excerpt ?? ""),
    date: String(row.date ?? ""),
    readTime: String(row.read_time ?? ""),
    tags: parseTags(row.tags),
    bannerImage: resolveBlogBanner(String(row.id), String(row.banner_image ?? "")),
    views: Number(row.views ?? 0),
    likes: Number(row.likes ?? 0),
  };
}

/** Blog list from MySQL. Returns null when the database is unavailable. */
export async function queryBlogPosts(
  page: number,
  limit: number,
): Promise<BlogPageResult | null> {
  const db = getDb();
  if (!db) return null;

  try {
    const [countRows] = await db.query<RowDataPacket[]>(
      "SELECT COUNT(*) AS total FROM blog WHERE deleted = 0",
    );
    const total = Number(countRows[0]?.total ?? 0);

    const blogs: BlogListItem[] = [];
    if (total > 0) {
      const offset = (page - 1) * limit;
      const [rows] = await db.execute<RowDataPacket[]>(
        `SELECT id, title, excerpt, date, read_time, tags, banner_image, views, likes
         FROM blog
         WHERE deleted = 0
         ORDER BY date DESC, id ASC
         LIMIT ? OFFSET ?`,
        [limit, offset],
      );
      for (const row of rows) blogs.push(mapRow(row));
    }

    return {
      data: blogs,
      page,
      limit,
      total,
      totalPages: total > 0 ? Math.ceil(total / limit) : 1,
    };
  } catch (error) {
    console.error("Failed to load blog posts:", error);
    return null;
  }
}

interface MarkdownBlog {
  id: string;
  file: string;
}

function markdownBlogFiles(): MarkdownBlog[] {
  const directory = blogsDir();
  const entries: MarkdownBlog[] = [];

  for (const folder of listDirectories(directory)) {
    const file = path.join(directory, folder, "blog.md");
    if (isFile(file)) entries.push({ id: folder, file });
  }

  // Legacy flat layout fallback
  if (entries.length === 0) {
    for (const name of listFiles(directory)) {
      if (!name.endsWith(".md")) continue;
      entries.push({ id: name.replace(/\.md$/, ""), file: path.join(directory, name) });
    }
  }

  return entries.filter((entry) => validateId(entry.id));
}

/** Blog list built from the markdown folders (degraded mode / SSR fallback). */
export function listBlogsFromFiles(): BlogListItem[] {
  const items: BlogListItem[] = [];

  for (const entry of markdownBlogFiles()) {
    try {
      const meta = parseFrontmatter(fs.readFileSync(entry.file, "utf8"));
      items.push({
        id: entry.id,
        title: meta.title,
        excerpt: meta.excerpt,
        date: meta.date,
        readTime: meta.readTime,
        tags: meta.tags.filter(Boolean),
        bannerImage: resolveBlogBanner(entry.id, meta.bannerImage),
        views: 0,
        likes: 0,
      });
    } catch (error) {
      console.error(`Failed to read ${entry.file}:`, error);
    }
  }

  return items.sort((a, b) =>
    a.date === b.date ? a.id.localeCompare(b.id) : b.date.localeCompare(a.date),
  );
}

/**
 * Same contract as `GET /api/blogs`: DB first, markdown fallback so the
 * server-rendered HTML is never empty when MySQL is not configured.
 */
export async function getBlogPage(
  page: number,
  limit: number,
): Promise<BlogPageResult> {
  const fromDb = await queryBlogPosts(page, limit);
  if (fromDb) return fromDb;

  const all = listBlogsFromFiles();
  const total = all.length;
  const offset = (page - 1) * limit;

  return {
    data: all.slice(offset, offset + limit),
    page,
    limit,
    total,
    totalPages: total > 0 ? Math.ceil(total / limit) : 1,
  };
}

/** Metadata row for one blog: DB first, markdown fallback. */
export async function getBlog(id: string): Promise<BlogListItem | null> {
  if (!validateId(id)) return null;

  const db = getDb();
  if (db) {
    try {
      const [rows] = await db.execute<RowDataPacket[]>(
        `SELECT id, title, excerpt, date, read_time, tags, banner_image, views, likes
         FROM blog WHERE id = ? AND deleted = 0`,
        [id],
      );
      if (rows[0]) return mapRow(rows[0]);
    } catch (error) {
      console.error(`Failed to load blog ${id}:`, error);
    }
  }

  const file = resolveBlogFile(id);
  if (!file) return null;

  try {
    const meta = parseFrontmatter(fs.readFileSync(file, "utf8"));
    return {
      id,
      title: meta.title,
      excerpt: meta.excerpt,
      date: meta.date,
      readTime: meta.readTime,
      tags: meta.tags.filter(Boolean),
      bannerImage: resolveBlogBanner(id, meta.bannerImage),
      views: 0,
      likes: 0,
    };
  } catch (error) {
    console.error(`Failed to read blog file for ${id}:`, error);
    return null;
  }
}

/** Rewritten markdown body for a blog, or null when the file is missing. */
export async function getBlogContent(id: string): Promise<string | null> {
  if (!validateId(id)) return null;

  let mdFile: string | null = null;
  const db = getDb();
  if (db) {
    try {
      const [rows] = await db.execute<RowDataPacket[]>(
        "SELECT md_file FROM blog WHERE id = ?",
        [id],
      );
      const value = rows[0]?.md_file;
      if (typeof value === "string" && value !== "") mdFile = value;
    } catch (error) {
      console.error(`Failed to load blog file name for ${id}:`, error);
    }
  }

  const file = resolveBlogFile(id, mdFile);
  if (!file) return null;

  try {
    return rewriteImageUrls(parseFrontmatter(fs.readFileSync(file, "utf8")).content, id);
  } catch (error) {
    console.error(`Failed to read blog content for ${id}:`, error);
    return null;
  }
}

/**
 * Degraded-mode related posts: tag overlap from the markdown frontmatter,
 * otherwise a random selection of other posts.
 */
function relatedBlogsFromFiles(id: string): RelatedBlog[] {
  const current = listBlogsFromFiles().find((post) => post.id === id);
  const others = listBlogsFromFiles().filter((post) => post.id !== id);
  if (others.length === 0) return [];

  const tags = new Set(current?.tags ?? []);
  const matching = tags.size
    ? others.filter((post) => post.tags.some((tag) => tags.has(tag)))
    : [];

  const pool = matching.length > 0 ? matching : others;
  const limit = matching.length > 0 ? 3 : 2;
  const shuffled = [...pool].sort(() => Math.random() - 0.5).slice(0, limit);

  return shuffled.map((post) => ({
    id: post.id,
    title: post.title,
    excerpt: post.excerpt,
    date: post.date,
    readTime: post.readTime,
  }));
}

/** Related posts, matching `GET /api/blogs/{id}/related`. */
export async function getRelatedBlogs(id: string): Promise<RelatedBlog[]> {
  const db = getDb();
  if (!db) return relatedBlogsFromFiles(id);

  try {
    const [rows] = await db.execute<RowDataPacket[]>(
      "SELECT tags FROM blog WHERE id = ? AND deleted = 0",
      [id],
    );
    if (!rows[0]) return [];

    const tagsJson = String(rows[0].tags ?? "[]");
    const related: RelatedBlog[] = [];

    const mapRelated = (row: RowDataPacket): RelatedBlog => ({
      id: String(row.id),
      title: String(row.title ?? ""),
      excerpt: String(row.excerpt ?? ""),
      date: String(row.date ?? ""),
      readTime: String(row.read_time ?? ""),
    });

    if (tagsJson !== "[]" && tagsJson !== "null") {
      const [matches] = await db.execute<RowDataPacket[]>(
        `SELECT id, title, excerpt, date, read_time
         FROM blog
         WHERE deleted = 0 AND id != ? AND JSON_OVERLAPS(tags, ?)
         ORDER BY RAND()
         LIMIT 3`,
        [id, tagsJson],
      );
      for (const row of matches) related.push(mapRelated(row));
    }

    if (related.length === 0) {
      const [fallback] = await db.execute<RowDataPacket[]>(
        `SELECT id, title, excerpt, date, read_time
         FROM blog
         WHERE deleted = 0 AND id != ?
         ORDER BY RAND()
         LIMIT 2`,
        [id],
      );
      for (const row of fallback) related.push(mapRelated(row));
    }

    return related;
  } catch (error) {
    console.error(`Failed to load related blogs for ${id}:`, error);
    return relatedBlogsFromFiles(id);
  }
}

export async function blogExists(id: string): Promise<boolean> {
  if (resolveBlogFile(id) !== null) return true;

  const db = getDb();
  if (!db) return false;

  try {
    const [rows] = await db.execute<RowDataPacket[]>(
      "SELECT 1 FROM blog WHERE id = ? AND deleted = 0",
      [id],
    );
    return rows.length > 0;
  } catch {
    return false;
  }
}
