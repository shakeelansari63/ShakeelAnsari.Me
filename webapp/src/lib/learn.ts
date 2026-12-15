import fs from "node:fs";
import path from "node:path";
import type { RowDataPacket } from "mysql2";
import { getDb } from "./db";
import {
  isFile,
  learnDir,
  listDirectories,
  listFiles,
  markdownExcerpt,
  parseFrontmatter,
  rewriteLearnImageUrls,
  safePathSegment,
  ucwords,
  validateId,
} from "./content";

export interface LearnSubject {
  id: string;
  title: string;
  folder: string;
  sort_order: number;
  thumbnail: string;
}

export interface LearnChapter {
  id: number;
  chapter_id: string;
  title: string;
  sort_order: number;
}

export interface ChapterLink {
  chapter_id: string;
  title: string;
}

export interface ChapterContent {
  title: string;
  content: string;
  prev: ChapterLink | null;
  next: ChapterLink | null;
}

const CATALOG_EXTENSIONS = ["png", "jpg", "jpeg", "webp", "bmp"];

/** `001-Python` -> `Python`, matching the sync script's display titles. */
export function subjectTitleFromFolder(folder: string): string {
  const match = /^\d+-(.*)$/.exec(folder);
  const raw = match ? match[1] : folder;
  return ucwords(raw.replace(/[-_]/g, " ").trim());
}

export function chapterTitleFromFile(chapterId: string): string {
  const match = /^ch\d+-(.*)$/.exec(chapterId);
  const raw = match ? match[1] : chapterId;
  return ucwords(raw.replace(/[-_]/g, " ").trim());
}

function chapterSortOrder(chapterId: string): number {
  const match = /^ch(\d+)-/.exec(chapterId);
  return match ? Number.parseInt(match[1], 10) : 0;
}

/** Case-insensitive lookup of a subject folder in `tutorial/`. */
function findSubjectFolder(subjectId: string): string | null {
  for (const folder of listDirectories(learnDir())) {
    if (folder.toLowerCase() === subjectId.toLowerCase()) {
      return safePathSegment(folder);
    }
  }
  return null;
}

export function listSubjectsFromFiles(): LearnSubject[] {
  const subjects: LearnSubject[] = [];

  for (const folder of listDirectories(learnDir())) {
    const folderSegment = safePathSegment(folder);
    if (!folderSegment) continue;

    const match = /^(\d+)-(.*)$/.exec(folder);
    const thumbnail = CATALOG_EXTENSIONS.map((extension) =>
      isFile(path.join(learnDir(), folder, "images", `thumbnail.${extension}`))
        ? `thumbnail.${extension}`
        : null,
    ).find(Boolean);

    subjects.push({
      id: folder.toLowerCase(),
      title: match ? ucwords(match[2].replace(/[-_]/g, " ").trim()) : ucwords(folder.replace(/[-_]/g, " ")),
      folder: folderSegment,
      sort_order: match ? Number.parseInt(match[1], 10) : 0,
      thumbnail: thumbnail ?? "_default_thumbnail.svg",
    });
  }

  return subjects.sort((a, b) =>
    a.sort_order === b.sort_order
      ? a.id.localeCompare(b.id)
      : b.sort_order - a.sort_order,
  );
}

export async function getLearnSubjects(): Promise<LearnSubject[]> {
  const db = getDb();
  if (db) {
    try {
      const [rows] = await db.query<RowDataPacket[]>(
        `SELECT id, title, folder, sort_order, thumbnail
         FROM learn_subjects
         ORDER BY sort_order DESC, id ASC`,
      );
      if (rows.length > 0) {
        return rows.map((row) => ({
          id: String(row.id),
          title: String(row.title ?? ""),
          folder: String(row.folder ?? ""),
          sort_order: Number(row.sort_order ?? 0),
          thumbnail: String(row.thumbnail ?? "_default_thumbnail.svg"),
        }));
      }
    } catch (error) {
      console.error("Failed to load learn subjects:", error);
    }
  }

  return listSubjectsFromFiles();
}

export async function getLearnSubject(
  subjectId: string,
): Promise<{ id: string; title: string; folder: string } | null> {
  if (!validateId(subjectId)) return null;

  const db = getDb();
  if (db) {
    try {
      const [rows] = await db.execute<RowDataPacket[]>(
        "SELECT id, title, folder FROM learn_subjects WHERE id = ?",
        [subjectId],
      );
      const row = rows[0];
      if (row) {
        const folder = safePathSegment(String(row.folder ?? ""));
        if (folder) {
          return { id: String(row.id), title: String(row.title ?? ""), folder };
        }
      }
    } catch (error) {
      console.error(`Failed to load learn subject ${subjectId}:`, error);
    }
  }

  const folder = findSubjectFolder(subjectId);
  if (!folder) return null;

  return {
    id: subjectId,
    title: subjectTitleFromFolder(folder),
    folder,
  };
}

export function listChaptersFromFiles(subjectId: string): LearnChapter[] {
  const folder = findSubjectFolder(subjectId);
  if (!folder) return [];

  return listFiles(path.join(learnDir(), folder))
    .filter((name) => name.endsWith(".md"))
    .map((name, index) => {
      const chapterId = name.replace(/\.md$/, "");
      return {
        id: index + 1,
        chapter_id: chapterId,
        title: chapterTitleFromFile(chapterId),
        sort_order: chapterSortOrder(chapterId),
      };
    })
    .sort((a, b) =>
      a.sort_order === b.sort_order
        ? a.id - b.id
        : a.sort_order - b.sort_order,
    );
}

export async function getSubjectChapters(
  subjectId: string,
): Promise<LearnChapter[]> {
  if (!validateId(subjectId)) return [];

  const db = getDb();
  if (db) {
    try {
      const [rows] = await db.execute<RowDataPacket[]>(
        `SELECT id, chapter_id, title, sort_order
         FROM learn_chapters
         WHERE subject_id = ?
         ORDER BY sort_order ASC, id ASC`,
        [subjectId],
      );
      if (rows.length > 0) {
        return rows.map((row) => ({
          id: Number(row.id),
          chapter_id: String(row.chapter_id),
          title: String(row.title ?? ""),
          sort_order: Number(row.sort_order ?? 0),
        }));
      }
    } catch (error) {
      console.error(`Failed to load chapters for ${subjectId}:`, error);
    }
  }

  return listChaptersFromFiles(subjectId);
}

function chapterFile(subjectId: string, chapterId: string): string | null {
  const folder = findSubjectFolder(subjectId);
  if (!folder) return null;

  for (const name of listFiles(path.join(learnDir(), folder))) {
    if (!name.endsWith(".md")) continue;
    if (name.replace(/\.md$/, "") === chapterId) {
      return path.join(learnDir(), folder, name);
    }
  }
  return null;
}

export async function getChapterContent(
  subjectId: string,
  chapterId: string,
): Promise<ChapterContent | null> {
  if (!validateId(subjectId) || !validateId(chapterId)) return null;

  const db = getDb();
  if (db) {
    try {
      const [rows] = await db.execute<RowDataPacket[]>(
        `SELECT c.id, c.md_file, c.title, c.sort_order, s.folder
         FROM learn_chapters c
         JOIN learn_subjects s ON s.id = c.subject_id
         WHERE c.subject_id = ? AND c.chapter_id = ?`,
        [subjectId, chapterId],
      );
      const row = rows[0];
      if (row) {
        const folder = safePathSegment(String(row.folder ?? ""));
        const mdFile = safePathSegment(String(row.md_file ?? ""));
        if (folder && mdFile) {
          const file = path.join(learnDir(), folder, mdFile);
          if (isFile(file)) {
            const neighbourSql = (operator: ">" | "<", direction: "ASC" | "DESC") =>
              `SELECT chapter_id, title
               FROM learn_chapters
               WHERE subject_id = ? AND (sort_order ${operator} ? OR (sort_order = ? AND id ${operator} ?))
               ORDER BY sort_order ${direction}, id ${direction}
               LIMIT 1`;

            const [prevRows] = await db.execute<RowDataPacket[]>(
              neighbourSql("<", "DESC"),
              [subjectId, Number(row.sort_order), Number(row.sort_order), Number(row.id)],
            );
            const [nextRows] = await db.execute<RowDataPacket[]>(
              neighbourSql(">", "ASC"),
              [subjectId, Number(row.sort_order), Number(row.sort_order), Number(row.id)],
            );

            return formatChapter(
              String(row.title ?? ""),
              fs.readFileSync(file, "utf8"),
              folder,
              toChapterLink(prevRows[0]),
              toChapterLink(nextRows[0]),
            );
          }
        }
      }
    } catch (error) {
      console.error(`Failed to load chapter ${subjectId}/${chapterId}:`, error);
    }
  }

  const file = chapterFile(subjectId, chapterId);
  if (!file) return null;

  const folder = path.basename(path.dirname(file));
  const chapters = listChaptersFromFiles(subjectId);
  const index = chapters.findIndex((chapter) => chapter.chapter_id === chapterId);
  const prev = index > 0 ? chapters[index - 1] : null;
  const next = index >= 0 && index < chapters.length - 1 ? chapters[index + 1] : null;

  return formatChapter(
    chapterTitleFromFile(chapterId),
    fs.readFileSync(file, "utf8"),
    folder,
    prev ? { chapter_id: prev.chapter_id, title: prev.title } : null,
    next ? { chapter_id: next.chapter_id, title: next.title } : null,
  );
}

function toChapterLink(row?: RowDataPacket): ChapterLink | null {
  if (!row) return null;
  return { chapter_id: String(row.chapter_id), title: String(row.title ?? "") };
}

function formatChapter(
  title: string,
  raw: string,
  folder: string,
  prev: ChapterLink | null,
  next: ChapterLink | null,
): ChapterContent {
  const meta = parseFrontmatter(raw);
  return {
    title: title || meta.title || chapterTitleFromFile(""),
    content: rewriteLearnImageUrls(meta.content, folder),
    prev,
    next,
  };
}

/** Excerpt for metadata: first chapter with content, or the chapter body. */
export function subjectExcerpt(folder: string): string {
  for (const name of listFiles(path.join(learnDir(), folder))) {
    if (!name.endsWith(".md")) continue;
    try {
      return markdownExcerpt(
        fs.readFileSync(path.join(learnDir(), folder, name), "utf8"),
      );
    } catch {
      // try the next chapter
    }
  }
  return "";
}

export function chapterExcerpt(content: string): string {
  return markdownExcerpt(parseFrontmatter(content).content);
}
