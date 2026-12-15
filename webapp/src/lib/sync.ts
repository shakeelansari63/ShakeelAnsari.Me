import fs from "node:fs";
import path from "node:path";
import { getDb } from "./db";
import {
  blogsDir,
  isFile,
  learnDir,
  listDirectories,
  listFiles,
  parseFrontmatter,
  validateId,
  ucwords,
} from "./content";

/**
 * Markdown → MySQL sync, ported from `api/src/admin-routes.php`.
 *
 * Both functions return `null` when MySQL is not configured; the route
 * handlers answer 503 in that case, exactly like the PHP endpoints.
 */

function placeholders(count: number): string {
  return new Array(count).fill("?").join(",");
}

function markdownBlogFiles(): { id: string; file: string; mdFile: string }[] {
  const directory = blogsDir();
  const nested = listDirectories(directory)
    .map((folder) => ({
      folder,
      file: path.join(directory, folder, "blog.md"),
    }))
    .filter((entry) => isFile(entry.file));

  if (nested.length === 0) {
    return listFiles(directory)
      .filter((name) => name.endsWith(".md"))
      .map((name) => ({
        id: name.replace(/\.md$/, ""),
        file: path.join(directory, name),
        mdFile: name,
      }));
  }

  return nested.map((entry) => ({
    id: entry.folder,
    file: entry.file,
    mdFile: `${entry.folder}/blog.md`,
  }));
}

export async function syncBlogs(): Promise<{ count: number } | null> {
  const db = getDb();
  if (!db) return null;

  const files = markdownBlogFiles();
  const ids: string[] = [];
  let parsed = 0;

  for (const entry of files) {
    if (!validateId(entry.id)) continue;
    const id = path.basename(entry.id);

    const raw = fs.readFileSync(entry.file, "utf8");
    const meta = parseFrontmatter(raw);

    // Store just the filename; the serving path is resolved per blog folder.
    let banner = meta.bannerImage;
    if (banner !== "" && !banner.includes("://") && !banner.startsWith("/")) {
      banner = path.basename(banner);
    }

    await db.execute(
      `INSERT INTO blog (id, title, excerpt, date, read_time, tags, banner_image, md_file, deleted)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
       ON DUPLICATE KEY UPDATE
         title = VALUES(title),
         excerpt = VALUES(excerpt),
         date = VALUES(date),
         read_time = VALUES(read_time),
         tags = VALUES(tags),
         banner_image = VALUES(banner_image),
         md_file = VALUES(md_file),
         deleted = 0`,
      [
        id,
        meta.title,
        meta.excerpt,
        meta.date || null,
        meta.readTime,
        JSON.stringify(meta.tags),
        banner,
        entry.mdFile,
      ],
    );

    ids.push(id);
    parsed += 1;
  }

  if (parsed === 0) {
    throw new Error("No markdown files found");
  }

  await db.execute(
    `UPDATE blog SET deleted = 1 WHERE id NOT IN (${placeholders(ids.length)})`,
    ids,
  );

  return { count: parsed };
}

const CATALOG_EXTENSIONS = ["png", "jpg", "jpeg", "webp", "bmp"];

function thumbnailFile(folderPath: string): string {
  const imagesDir = path.join(folderPath, "images");
  for (const extension of CATALOG_EXTENSIONS) {
    if (isFile(path.join(imagesDir, `thumbnail.${extension}`))) {
      return `thumbnail.${extension}`;
    }
  }
  return "_default_thumbnail.svg";
}

export async function syncLearn(): Promise<{
  subjects: number;
  chapters: number;
} | null> {
  const db = getDb();
  if (!db) return null;

  const directory = learnDir();
  if (!fs.existsSync(directory)) {
    throw new Error("Learn directory not found");
  }

  const subjectFolders = listDirectories(directory);
  const subjectIds: string[] = [];
  const chaptersBySubject = new Map<string, string[]>();
  let syncedSubjects = 0;
  let syncedChapters = 0;

  for (const folder of subjectFolders) {
    const folderPath = path.join(directory, folder);
    const match = /^(\d+)-(.*)$/.exec(folder);
    const sortOrder = match ? Number.parseInt(match[1], 10) : 0;
    // Subject titles are raw folder words (the chapters are `ucwords`-ed);
    // this matches the original PHP sync so DB and markdown titles agree.
    const title = (match ? match[2] : folder).replace(/[-_]/g, " ").trim();
    const id = folder.toLowerCase();

    await db.execute(
      `INSERT INTO learn_subjects (id, title, folder, sort_order, thumbnail)
       VALUES (?, ?, ?, ?, ?)
       ON DUPLICATE KEY UPDATE
         title = VALUES(title),
         folder = VALUES(folder),
         sort_order = VALUES(sort_order),
         thumbnail = VALUES(thumbnail)`,
      [id, title, folder, sortOrder, thumbnailFile(folderPath)],
    );

    subjectIds.push(id);
    const chapterIds: string[] = [];
    syncedSubjects += 1;

    for (const name of listFiles(folderPath).filter((file) => file.endsWith(".md"))) {
      const chapterId = name.replace(/\.md$/, "");
      const chapterMatch = /^ch(\d+)-(.*)$/.exec(chapterId);
      const chapterSort = chapterMatch ? Number.parseInt(chapterMatch[1], 10) : 0;
      const chapterTitle = ucwords(
        (chapterMatch ? chapterMatch[2] : chapterId)
          .replace(/[-_]/g, " ")
          .trim(),
      );

      await db.execute(
        `INSERT INTO learn_chapters (subject_id, chapter_id, title, md_file, sort_order)
         VALUES (?, ?, ?, ?, ?)
         ON DUPLICATE KEY UPDATE
           title = VALUES(title),
           md_file = VALUES(md_file),
           sort_order = VALUES(sort_order)`,
        [id, chapterId, chapterTitle, name, chapterSort],
      );

      chapterIds.push(chapterId);
      syncedChapters += 1;
    }

    chaptersBySubject.set(id, chapterIds);
  }

  if (subjectIds.length > 0) {
    await db.execute(
      `DELETE FROM learn_chapters WHERE subject_id NOT IN (${placeholders(subjectIds.length)})`,
      subjectIds,
    );
    await db.execute(
      `DELETE FROM learn_subjects WHERE id NOT IN (${placeholders(subjectIds.length)})`,
      subjectIds,
    );
  }

  for (const [subjectId, chapterIds] of chaptersBySubject) {
    if (chapterIds.length > 0) {
      await db.execute(
        `DELETE FROM learn_chapters WHERE subject_id = ? AND chapter_id NOT IN (${placeholders(chapterIds.length)})`,
        [subjectId, ...chapterIds],
      );
    } else {
      await db.execute("DELETE FROM learn_chapters WHERE subject_id = ?", [
        subjectId,
      ]);
    }
  }

  return { subjects: syncedSubjects, chapters: syncedChapters };
}
