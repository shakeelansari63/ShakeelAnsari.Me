# API Development Skill

## Context
This project is a **PHP 8.1+ REST API** using **Slim Framework 4** with naked **PDO** for database access and **JWT** for admin auth. There is **no ORM, no Node.js backend, no Express/Fastify**.

## Architecture Rules

### Route Organization
- Routes live in `/api/src/` as standalone PHP files, **not** classes.
- Each route file follows the pattern:
  ```php
  return function (App $app, ?PDO $pdo) {
      $app->get('/api/blogs', function (Request $request, Response $response) use ($pdo) {
          // ...
          return jsonResponse($response, $data);
      });
  };
  ```
- Route files are `require`-d from `api/public/index.php` and receive `($app, $pdo)`.
- Split routes by domain: `blogs-routes.php`, `learn-routes.php`, `products-routes.php`, `admin-routes.php`.

### Response Format
- All responses use the `jsonResponse()` helper from `helpers.php`:
  ```php
  jsonResponse($response, $data, $statusCode);
  ```
- Always use `JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE` flags.

### Database Access
- **No ORM.** Use raw PDO with **named/prepared parameters** (`?` placeholders).
- Connection is via `App\DB::connect()` which returns `null` in degraded mode (DB_HOST empty).
- Every DB query must be in try/catch. If PDO is null, return 503 or graceful fallback.
- All PDO connections run with: `SET SESSION max_execution_time = 30000`.
- PHP runtime caps at `max_execution_time = 60` seconds — keep loops chunked.

### Authentication (JWT)
- Admin endpoints **must** gate-check with `verifyAdmin(Request $request): bool`.
- The function extracts Bearer token from `Authorization` header, decodes with `JWT_SECRET` env var using HS256.
- Login uses `hash_equals()` for credential comparison.
- Rate limiting for login: 5 attempts per 15 min per IP (file-based).

### Security Rules
- Use `basename()` when dealing with file paths to prevent directory traversal.
- Use `hash_equals()` for string comparison of secrets.
- Parameterize ALL SQL queries — never interpolate user input. Use prepared statements with `?` placeholders via `$pdo->prepare()` — never `$pdo->quote()` string interpolation.
- CORS middleware handles OPTIONS preflight and sets `Access-Control-Allow-Origin`, `Access-Control-Allow-Headers`, `Access-Control-Allow-Methods`, `Content-Security-Policy`.
- `Access-Control-Allow-Origin` must fall back to `http://localhost:5173` in dev, never `*`.
- `APP_ENV` defaults to `production`, not `development`.
- **Conditional WHERE clauses:** When building dynamic SQL that conditionally appends `WHERE` clauses (e.g., analytics blog filter), insert the clause BEFORE `GROUP BY`/`ORDER BY`. Use `preg_replace('/\b(GROUP\s+BY)\b/i', 'WHERE ... $1', $base, 1)` to insert at the correct position.
- **JWT:** Guard with `jwtSecret()` — reject empty or <16-char `JWT_SECRET`. Login must check for empty credentials early. Use `verifyAdmin(Request $request): bool` with HS256 decode.
- **Input validation:** Use `validateId(string $id, string $pattern): bool` with regex pattern checks on ALL route parameters (learn subjects, chapters, images; products, images; blogs).
- **Trusted proxies:** In `clientIp()`, restrict `X-Forwarded-For` trust to `TRUSTED_PROXIES` env var only. Reject private/reserved IPs from the header (`FILTER_FLAG_NO_PRIV_RANGE | FILTER_FLAG_NO_RES_RANGE`).
- **IP geolocation:** Always use `https://` for ip-api.com with a 3-second timeout via `stream_context_create`.
- **Rate limiting:** Login rate limiter file operations must use `flock(LOCK_EX)` for atomic read-modify-write and `flock(LOCK_SH)` for reads.

### Image Serving
- Blog images: serve from `blogs/images/` at `/api/blogs/images/{name}`.
- Learn images: serve from `tutorial/{folder}/images/` at `/api/learn/images/{folder}/{name}`.
- Product images: serve from `products/{id}/images/` at `/api/products/{id}/images/{name}`.
- Read the file, detect MIME type, set `Content-Type` header, output with `fpassthru()`.

### Relative Image Paths in Markdown
- Tutorial chapter markdown can use `![alt](images/foo.png)`; the chapter content endpoint rewrites it to `/api/learn/images/{folder}/foo.png` via `rewriteLearnImageUrls()` in `helpers.php`. Authors should not hardcode `/api/...` in chapter markdown.

### Learn (Tutorial) Endpoints
- `GET /learn/subjects` → `{ data: [{ id, title, folder, sort_order, thumbnail }] }`, ordered by `sort_order DESC, id ASC`.
- `GET /learn/subjects/{id}/chapters` → `{ data: [{ id, chapter_id, title, sort_order }] }`, ordered by `sort_order ASC, id ASC`. `chapter_id` is the URL segment (`ch005-more-c-scale`).
- `GET /learn/subjects/{subjectId}/chapters/{chapterId}/content` → `{ title, content, prev, next, jsonLd }`. `content` has image URLs rewritten; `jsonLd` is a `LearningResource` object built with `jsonLdLearningResource()`; `prev`/`next` are `{ chapter_id, title }` or `null` and are computed in the same request from the chapter's `sort_order`/`id` (matching the list ordering), so the reader can render its previous/next bar without a second call. Adding fields here is backward compatible — keep the key names in sync with `ChapterContent` in `ui/src/services/api.ts`.
- `GET /learn/images/{folder}/{name}` serves chapter images from `tutorial/{folder}/images/`; unknown/missing files fall back to `_default_thumbnail.svg`.
- Products rewrite `](images/` inline in `products-routes.php`; blogs use `rewriteImageUrls()` with a `blogId`.

### Markdown Content (Sync Logic)
**Blog sync algorithm:**
1. Scan `blogs/*.md` for markdown files.
2. Parse YAML frontmatter using `parseFrontmatter()` helper — extracts title, excerpt, date, readTime, tags, bannerImage, content.
3. Upsert into `blog` table (`INSERT ... ON DUPLICATE KEY UPDATE`).
4. Soft-delete (set `deleted = 1`) any blog IDs not in file listing.

**Learn sync algorithm:**
1. Scan subdirectories of `tutorial/` (pattern: `{sort_order}-{title}`).
2. Upsert each into `learn_subjects`.
3. Scan `*.md` files in each folder (pattern: `ch{sort_order}-{title}.md`).
4. Upsert each into `learn_chapters`.
5. Remove subjects/chapters not in current scan.
6. Detect `images/thumbnail.*` for subject card thumbnail.

### GitHub Contribution Calendar (`github-routes.php`)
- `GET /api/github/contributions?user={u}` (rolling ~365 days), `&year={YYYY}`, or `&from={Y}&to={Y}` (merged range, span capped at 20 years).
- Fetches `https://github.com/users/{u}/contributions` server-side (the page sends no CORS headers — browsers cannot read it) and parses day cells + `tool-tip` counts with `DOMXPath`. Parsing adapted from `rschristian/github-contribution-calendar-api` (MIT, © Ryan Christian) — keep the attribution header.
- Response mirrors gh-calendar's shape: `{ total, contributions: [[{ date, intensity, count }]] }` + `Cache-Control: public, max-age=3600`.
- File cache per `user|year` in `sys_get_temp_dir()` (`github_contrib_*.json`, 24h TTL via `filemtime`; stale copy is served if GitHub is unreachable). Cold multi-year loads are sequential with a 2.5s timeout per year and a 45s overall budget (under the 60s PHP cap).
- No DB dependency — works in degraded mode. Username must match GitHub's rules (`^[a-zA-Z0-9](?:[a-zA-Z0-9]|-(?=[a-zA-Z0-9])){0,38}$`); invalid `user`/`year`/range → 400, GitHub/parse failure → 502, budget exceeded → 503.
- Consumers: `fetchContributionCounts()` (ProfileStats + ActivityGraph heatmap) and `fetchStreakStats()` (StreakStatsCard streak algorithm lives in `ui/src/services/stats.ts`).

### Product Metadata (`products/{id}/index.md`)
- Products are static markdown folders: `products/{id}/index.md` + `products/{id}/images/`.
- Each `index.md` starts with YAML frontmatter: `title`, `description`, `image`, `tags` (comma-separated). `image` is relative to the product's `images/` folder (e.g. `images/thumb.png`).
- `productMeta(string $id): ?array` (in `helpers.php`) is the single source for product SEO/API metadata. It parses frontmatter, falls back to the first image alt / heading for `title`, `markdownExcerpt()` for `description`, and the first body image for `image`. Placeholder values (`...`) are ignored so they never leak into `<head>`.
- `resolveProductImage(string $id, string $image)` converts a frontmatter filename to `/api/products/{id}/images/{name}` only when the file exists; absolute URLs and root-relative paths pass through.
- `GET /api/products/{id}/content` returns `{ title, excerpt, image, tags, content, jsonLd }` (`excerpt` is the frontmatter `description`; `jsonLd` is a `Product` object). The SPA uses the same metadata for Helmet tags.

### Helpers (from `api/src/helpers.php`)
- `parseFrontmatter(string $content): array` — parses `---` delimited YAML frontmatter.
- `productMeta(string $id): ?array` — product frontmatter + content fallbacks (title, description, image, tags, content).
- `resolveProductImage(string $id, string $image): string` — safe product image path resolution.
- `markdownExcerpt(string $content, int $length = 160): string` — plain-text excerpt from markdown.
- `safePathSegment(string $value): ?string` — normalizes a DB/content-derived path segment (basename + safe charset) and rejects traversal.
- `isPlaceholderMeta(string $value): bool` — treats empty / `...` frontmatter values as unset.
- `rewriteImageUrls(string $content): string` — rewrites `](images/` to `](/api/blogs/` (for blogs) or `/api/products/{id}/` (for products).
- `isRateLimited(string $ip): bool` — file-based rate limiting check.
- `incrementAttempts(string $ip): void` — increment login counter.
- `resetAttempts(string $ip): void` — reset login counter.
- `clientIp(Request $request): string` — extract client IP (respects X-Forwarded-For).
- `resolveLocation(string $ip, PDO $pdo): object` — IP geolocation via ip-api.com with DB caching.
- `jsonResponse($response, $data, $status): ResponseInterface` — standard JSON response.

### Server-Rendered SEO Shell (`api/public/page.php`)
- In production the SPA fallback is **not** `index.html` — the root `.htaccess` rewrites non-file, non-`/api` GETs to `api/public/page.php`, which renders a per-URL HTML document (unique `<title>`, description, canonical, OG/Twitter, JSON-LD **and a server-rendered body**) around the same built React bundle. React mounts over the server body; Helmet takes over during client-side navigation.
- The root `.htaccess` 301-redirects the `www.` variant of `[{#SEO-DOMAIN#}]` to the bare domain. The host is whitelisted via that placeholder (CI substitutes it) rather than trusting an arbitrary `www.*` Host header (which would be an open-redirect edge case). Canonical URLs and the sitemap are non-www; keep the placeholder intact.
- `page.php` loads the built `ui/dist/index.html` from `../../index.html`, strips its SEO tags via `stripSeoTags()`, and injects fresh tags via `seoHead()` from `api/src/seo-helpers.php`. **Preserve the `<script>`/`<link>` asset tags** in the template — never rebuild them by hand.
- Route resolution mirrors `ui/src/App.tsx` (`/`, `/blog`, `/blog/{id}`, `/expo`, `/product/{id}`, `/learn`, `/learn/{subject}`, `/learn/{subject}/{chapter}`, `/stats`, `/admin`). Unknown routes → 404 status + `noindex, follow`; `/admin` → `noindex, nofollow`.
- Content is read **from the same sources** as the API: `blog` DB table (fallback `blogs/{id}.md` frontmatter), `learn_subjects`/`learn_chapters` + `tutorial/{folder}/*.md`, and `products/{id}/index.md` frontmatter via `productMeta()`. Reuse `parseFrontmatter()`, `validateId()`, `BLOGS_DIR`/`LEARN_DIR`/`PRODUCTS_DIR` from `helpers.php`. Always `basename()`+`validateId()` route segments (traversal safety).
- **Products have no DB metadata.** `title`, `description`, `image`, and `tags` come from `products/{id}/index.md` YAML frontmatter. `image` values are resolved through `resolveProductImage()` and made absolute with `seoDomain()` before being used in `og:image` / JSON-LD. Tags become `<meta name="keywords">` and JSON-LD `keywords`.
- `seo-helpers.php` builders: `seoDefaults()`, `seoHead()`, `stripSeoTags()`, `jsonLdPerson()`, `jsonLdBlogPosting()`, `jsonLdLearningResource()`, `jsonLdProduct()`. Escaping: `htmlspecialchars(..., ENT_QUOTES)` for all head text, `json_encode` for JSON-LD.
- `seoHead()` tags carry `data-rh="true"` — including the JSON-LD `<script>` — so `react-helmet-async` adopts/replaces/removes them on mount instead of appending duplicates. Keep the tag set in sync with `ui/src/components/shared/SeoHead.tsx`.
- `/stats` is `noindex, follow` and is intentionally **excluded** from `sitemap.php`; `/admin` is `noindex, nofollow`.
- `seoExpoHtml()` renders the client-only Expo list via `expoProjectEntries()`; keep it in sync with `ui/src/data/expo.ts`.
- **`.env` quoting is load-bearing:** values with spaces/symbols must be double-quoted in `api/.env.template` (`SEO_NAME="{#SEO_NAME#}"`). phpdotenv `safeLoad()` only swallows `InvalidPathException` — an unquoted value crashes **every** PHP entrypoint (`index.php`, `page.php`, `sitemap.php`).

### Server-Rendered Body (`api/src/seo-content.php`)
- `page.php` is not only a `<head>` shell. After resolving the route it calls `seoFallbackBody($route, $pdo, $seo)` and injects the returned semantic HTML **inside `<div id="root">`** before the React bundle loads. Crawlers and no-JS clients therefore receive the real article / chapter / product / listing content instead of an empty root node. This is the project's primary indexing fix — do not remove it.
- Rendering uses `league/commonmark`'s `GithubFlavoredMarkdownConverter` (GFM tables, strikethrough, autolinks) with `html_input => "escape"` and `allow_unsafe_links => false`. Escaping raw HTML intentionally matches `react-markdown`, which has no `rehype-raw`; the server and client show the same text.
- `seo-content.php` mirrors the API data sources: blog rows from the `blog` table (file-scan fallback), `learn_subjects`/`learn_chapters` (folder-scan fallback), chapter markdown via `rewriteLearnImageUrls()`, and product markdown via `productMeta()` + `/api/products/{id}/images/` rewriting. When you add a content source or frontmatter field, update both the route handler and this renderer.
- DB/glob-derived `folder` and `md_file` values are normalized with `safePathSegment()` (single path segment, safe charset; rejects `.`, `..`, and path separators) before path concatenation. Use it for any new file path. `seoContentLink()` only emits links for `/`, `#`, `http://`, and `https://`.
- The fallback is **replaced by React** because `main.tsx` uses `createRoot(...).render(...)`. Do **not** switch to `hydrateRoot` without implementing real SSR — the fallback markup is semantic HTML, not React's component tree, so hydration would mismatch.
- The injected wrapper is `<main class="seo-fallback">`; keep that class name. `ui/public/seo-fallback.js` uses `html.seo-js .seo-fallback` to hide it pre-paint for JS-enabled visitors while leaving it visible to no-JS crawlers.
- Any new public route must be added in three places: `ui/src/App.tsx`, `page.php` route resolution, and `seoFallbackBody()` in `seo-content.php`.
- Rendering failures are caught and logged; the shell must always render (returning `""` only skips the body fallback). Never let a content error turn into a 500 page.
- `composer.json` requires `league/commonmark`; the deploy pipeline's `composer install` ships it in `api/vendor/`.
- **JSON-LD is server-built.** `GET /api/blogs/{id}`, `GET /api/products/{id}/content`, and the chapter content endpoint include a `jsonLd` field. `SeoHead.tsx` renders it client-side, and the shell's `<script data-rh="true">` is replaced/removed by Helmet during navigation. Do not rebuild the `BlogPosting`/`Product`/`LearningResource` shapes in TypeScript — the server is the source of truth.

### Coding Style
- No classes for route handlers — pure functions.
- Variables in `camelCase`.
- Error responses return JSON with `error` key.
- When DB is unavailable, return 503 with descriptive message.
- Use type hints where possible (`?PDO`, `Request`, `Response`, `string`, `int`).

### What NOT to Do
- ❌ Never write Node.js backend code (Express, Fastify, etc.).
- ❌ Never use an ORM (Eloquent, Doctrine, etc.).
- ❌ Never hardcode backend URLs in frontend code — use Vite proxy.
- ❌ Never modify `[{#SEO-*#}]` placeholders — they are CI/CD pipeline tokens.
- ❌ Never duplicate JSON-LD builders in TypeScript — content endpoints return the server-built `jsonLd`.
- ❌ Never commit `.env` files or secrets.
- ❌ Never introduce long-running loops without chunking (PHP max_execution_time = 60s).
