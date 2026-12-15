#!/usr/bin/env node
/**
 * Mirrors the markdown content directories into the app so that a Next.js
 * build — and the `output: "standalone"` bundle Hostinger produces — always
 * contains them.
 *
 * Layout it produces:
 *
 *   webapp/content/blogs/...      <- ../blogs
 *   webapp/content/products/...   <- ../products
 *   webapp/content/tutorial/...   <- ../tutorial
 *
 * The content directories stay at the repository root (that is where content
 * is authored) and `webapp/content` is generated, so it is git-ignored.
 *
 * Runs automatically before `next dev` and `next build`. When the sources are
 * not available — for example a build that only uploaded `webapp/` — an
 * existing `content/` directory is reused instead of failing.
 */
import { cpSync, existsSync, rmSync, mkdirSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const appRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
// `CONTENT_SOURCE_DIR` lets a container image (where the app does not sit next
// to the authored content) point at the mounted/copied content root.
const repoRoot = process.env.CONTENT_SOURCE_DIR
  ? resolve(process.env.CONTENT_SOURCE_DIR)
  : resolve(appRoot, "..");
const contentRoot = join(appRoot, "content");

const DIRS = ["blogs", "products", "tutorial"];

function copyDirectory(name) {
  const source = join(repoRoot, name);
  const target = join(contentRoot, name);

  if (!existsSync(source)) {
    return { name, copied: false, reason: "source missing" };
  }

  rmSync(target, { recursive: true, force: true });
  cpSync(source, target, { recursive: true, dereference: true });
  return { name, copied: true };
}

mkdirSync(contentRoot, { recursive: true });

const results = DIRS.map(copyDirectory);
const copied = results.filter((entry) => entry.copied);
const missing = results.filter((entry) => !entry.copied);

for (const entry of missing) {
  const target = join(contentRoot, entry.name);
  if (existsSync(target)) {
    console.log(`[content] kept existing content/${entry.name} (${entry.reason})`);
  } else {
    console.warn(`[content] WARNING: content/${entry.name} is missing (${entry.reason})`);
  }
}

if (copied.length > 0) {
  console.log(`[content] synced ${copied.map((entry) => entry.name).join(", ")} -> content/`);
}

if (copied.length === 0 && missing.length === DIRS.length) {
  const anyContent = DIRS.some((name) => existsSync(join(contentRoot, name)));
  if (!anyContent) {
    console.error(
      "[content] No content available. Expected ../blogs, ../products and ../tutorial " +
        "next to the app (or a pre-built content/ directory).",
    );
    process.exit(1);
  }
}
