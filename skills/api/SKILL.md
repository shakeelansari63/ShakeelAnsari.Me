# API / Server Development Skill

## Context
Server code lives in `webapp/src/lib/` and Next.js Route Handlers live in `webapp/src/app/api/**/route.ts`. There is **no PHP** anymore (the old `api/` directory was removed). The server runs in Node.js (Next App Router), with optional MySQL via `mysql2`.

## Architecture Rules

### Route handlers
- API paths keep the old `/api/*` contracts so browser code and URL patterns stay stable:
  - `GET/POST /api/blogs...` (list, `[id]`, `[id]/content`, `[id]/related`, `[id]/stats`, `[id]/view`, `[id]/like`, `[id]/images/[name]`, legacy `blogs/images/[name]` → 410)
  - `GET /api/learn/subjects`, `.../[subjectId]/chapters`, `.../[subjectId]/chapters/[chapterId]/content`, `GET /api/learn/images/[folder]/[name]`
  - `GET /api/products/[id]/content`, `GET /api/products/[id]/images/[name]`
  - `POST /api/admin/login`, `/api/admin/sync-blogs`, `/api/admin/sync-learn`, `POST /api/admin/analytics`
  - `GET /api/github/contributions`
- Export `const dynamic = "force-dynamic"` for handlers that read files/DB/request state.
- Responses use `@/lib/http` helpers: `json(data, status)` (`Cache-Control: no-store`), `apiError(message, status)`, `imageResponse(file, mime)`, `mimeFor(file)`. Errors keep the `{ "error": "..." }` shape.
- Params are async promises: `const { id } = await params;` (Next 15). Use `path.basename` and `validateId`/`safePathSegment` from `@/lib/content` before building any file path; guard symlink escape in image routes.
- Never expose file paths outside `contentRoot()` or return raw exception details to clients; log server-side.

### Server libs (`webapp/src/lib/`)
- `content.ts`: canonical frontmatter parsing, word count/read time, image URL rewriting, product metadata, path validation.
- `env.ts`: reads `process.env` (`DB_*`, `ADMIN_*`, `JWT_SECRET`, `SEO_*`, `APP_URL`, `TRUSTED_PROXIES`). Empty `DB_HOST` means degraded mode.
- `db.ts`: lazily creates a `mysql2` pool; every connection runs `SET SESSION max_execution_time = 30000`; returns `null` when unconfigured/unavailable so callers can fall back or answer 503.
- `blog.ts`: blog list/detail/content/related, DB-first with markdown fallback for read paths. `getBlogPage`, `getBlog`, `getRelatedBlogs`.
- `learn.ts`: subjects/chapters/content, markdown fallback, prev/next links; `learn` content lives in `tutorial/`.
- `products.ts` / `content.ts`: product content from markdown.
- `blog-stats.ts`: view tracking (8-hour window `floor(hour/8)*8`, `INSERT IGNORE`, recount from `blog_views`) and like toggle (transaction, recount from `blog_likes`); invalid ID throws `TypeError`, rate limit throws `RangeError`.
- `analytics.ts`: admin analytics aggregation, exact response shape expected by the dashboard (`viewsByDate`, `viewsByDateBlog`, `likesByDate`, `viewsByCountry`, `likesByCountry`, `topBlogs`, totals, `uniqueVisitors`).
- `geo.ts`: IP geolocation with `ip_location` DB cache; private/reserved IPs → Local (`XX`); failures cached as `??` for 5 minutes.
- `sync.ts`: markdown → MySQL sync for blogs and learn; must match frontmatter/folder parsing exactly.
- `auth.ts`: JWT HS256 via `jose`, 24h lifetime, `{ sub, iat, exp }`, `JWT_SECRET` ≥ 16 chars; `verifyAdmin(request)` checks `Authorization: Bearer ...`.
- `rate-limit.ts`: file-based limits in `os.tmpdir()` under `login_attempts_*`/`rate_limit_*` lock files: login 5 attempts / 15 min / IP, view/like 60 / min / IP.
- `client-ip.ts`: resolves client IP from proxy headers for rate limiting/dedupe.
- `github-contributions.ts`: scrapes GitHub contribution calendar HTML (no CORS on GitHub), caches per user/year in temp files for 24h, parses total + tooltips + `td.ContributionCalendar-day[data-date]`, returns `{ total, contributions: weeks[7] }`; route sets `Cache-Control: public, max-age=3600`.
- `seo.ts`: site info resolution, `buildMetadata`, canonical/absolute URL helpers, JSON-LD builders, `serializeJsonLd`. Shared by pages, API and sitemap.
- `http.ts`: response helpers above.

### Database & schema
- Schema is `webapp/db/schema.sql` (tables: `blog`, `blog_views`, `blog_likes`, `learn_subjects`, `learn_chapters`, `ip_location`). Any schema change must be reflected there.
- Use parameterized queries (`db.execute(sql, params)`) — never interpolate user input. Identifier/placeholder lists (`IN (?,?,...)`) are built from counts, not values.
- Keep query limits: 30s MySQL `max_execution_time`, bounded sync loops, no long-running request work.
- Degraded mode is first-class: blog/learn/product/content pages and API reads fall back to markdown; stats/view/like/sync/analytics return 503 `{"error":"Database not available"}`.

### Admin & security
- All `/api/admin/*` endpoints except `/login` require `verifyAdmin` (401 `Unauthorized`). Check DB availability (503) before auth to match old behavior.
- Login uses constant-time comparison (`crypto.timingSafeEqual`) and is rate-limited by IP; returns `{ token }`.
- Secrets/env come from environment variables (Hostinger hPanel in production; `webapp/.env` locally). Never log secrets or hardcode credentials.
- `next.config.ts` must stay a plain exported object (Hostinger wraps it and forces `output: "standalone"`); `BUILD_STANDALONE=1` opts in locally for the Docker test. `serverExternalPackages: ["mysql2"]` and `outputFileTracingIncludes` for `./content/**/*` are required.
- When adding a public page, update `src/app/sitemap.ts`; when changing API/UI contract, update TypeScript models in `webapp/src/models/types.ts` and browser client in `webapp/src/services/api.ts`.
