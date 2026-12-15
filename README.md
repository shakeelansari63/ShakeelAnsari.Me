# shakeelansari.me

Personal portfolio website for [shakeelansari.me](https://shakeelansari.me) — a single Next.js full-stack app with server-rendered pages, API route handlers, markdown content, and an optional MySQL database.

## Tech Stack

| Layer    | Technology                                                     |
|----------|----------------------------------------------------------------|
| App      | Next.js 15 (App Router, React 19), TypeScript                   |
| UI       | Ant Design (AntD) v5, Tailwind CSS v3, Recharts, Mermaid        |
| Data     | Markdown files (`blogs/`, `products/`, `tutorial/`) + MySQL (optional) |
| Auth     | JWT (HS256 via `jose`), file-based rate limiting                 |
| Deploy   | Hostinger Node.js app (`next`), GitHub Actions for build checks |

## Project Structure

```
webapp/                     – the Next.js app (UI + API in one codebase)
├── src/
│   ├── app/                – App Router: pages, layouts, metadata, sitemap, robots
│   │   ├── api/            – Route handlers (blogs, learn, products, admin, github)
│   │   ├── blog/           – /blog and /blog/[id]
│   │   ├── learn/          – /learn, /learn/[subjectId], /learn/[subjectId]/[chapterId]
│   │   ├── product/[id]/   – Product detail pages
│   │   ├── expo/, stats/, admin/
│   │   ├── layout.tsx      – Root metadata, fonts, providers
│   │   └── globals.css
│   ├── components/         – React components (Home, Blog, BlogReader, Expo, Admin, shared)
│   ├── views/              – Client-side page bodies rendered with server data
│   ├── context/            – Theme store (next-themes, dark/light persisted)
│   ├── services/           – Browser API client
│   ├── models/             – TypeScript interfaces
│   ├── lib/                – Server-only code: content parsing, DB, sync, SEO, auth
│   ├── data/               – Static profile/skills/work/expo data and SEO defaults
│   └── middleware.ts       – Canonical-host redirect + CSP nonce
├── scripts/sync-content.mjs – Mirrors root content dirs into webapp/content/
├── db/schema.sql           – MySQL schema
├── public/                 – Static assets (favicon)
├── .env.example            – Environment template
├── next.config.ts          – Next config (security headers, standalone opt-in)
└── package.json

blogs/                      – Blog posts, one folder per post (`{id}/blog.md` + images)
products/                   – Product pages (`{id}/index.md` + images)
tutorial/                   – Tutorial content (`001-Python/ch*.md`, images, default thumbnail)
test-prod.dockerfile        – Multi-stage Podman image for the local production test
Taskfile.yaml               – go-task tasks (dev, build, typecheck, production test)
.github/workflows/deploy.yml – Build/verify pipeline + Hostinger deploy trigger
```

Markdown content stays at the repository root (that is where it is authored). `webapp/scripts/sync-content.mjs` copies it into `webapp/content/` before `dev`/`build`, so Hostinger builds with `webapp` as the root directory still have the content.

---

## Running Locally

### Prerequisites

- Node.js 20+ (CI/Hostinger use Node 22)
- [Task](https://taskfile.dev/) (go-task)
- MySQL server (optional; the app works in degraded, file-only mode)
- Podman (optional — for `task test-prod`)

### 1. Setup

```bash
task setup          # npm install in webapp/
```

Or manually:

```bash
cd webapp && npm install
```

### 2. Configure Environment

```bash
cp webapp/.env.example webapp/.env
```

Edit `webapp/.env`:

| Variable           | Description                                                    |
|--------------------|----------------------------------------------------------------|
| `APP_ENV`          | `development` or `production`                                 |
| `APP_URL`          | Site URL (e.g. `http://localhost:3000`)                       |
| `ADMIN_USERNAME`   | Admin panel login username                                    |
| `ADMIN_PASSWORD`   | Admin panel login password                                    |
| `JWT_SECRET`       | Secret key for JWT tokens (minimum 16 characters)             |
| `DB_HOST`          | MySQL host (leave empty to skip DB / run degraded)            |
| `DB_PORT`          | MySQL port (default `3306`)                                   |
| `DB_NAME`          | MySQL database name                                           |
| `DB_USER`          | MySQL user                                                    |
| `DB_PASS`          | MySQL password                                                |
| `SEO_NAME`         | Full name (page titles, JSON-LD)                              |
| `SEO_TITLE`        | Job title / tagline                                           |
| `SEO_DOMAIN`       | Domain without protocol (e.g. `shakeelansari.me`)             |
| `SEO_DESC`         | Long meta description                                         |
| `SEO_DESC_SHORT`   | Short description                                             |
| `SEO_GITHUB_URL`   | Full GitHub profile URL                                       |
| `SEO_LINKEDIN_URL` | Full LinkedIn profile URL                                     |
| `SEO_TWITTER_USER` | Twitter/X username                                            |
| `SEO_AVATAR_URL`   | Avatar image URL (OG image)                                   |
| `TRUSTED_PROXIES`  | Comma-separated proxy IPs allowed to supply `X-Forwarded-For` (optional) |

All values are optional. When a `SEO_*` value is unset, the app falls back to the `[{#SEO-...#}]` placeholder tokens in `webapp/src/data/seo.ts` (CI substitutes those for the old deployment; keeping them means the source stays domain-agnostic).

### 3. Database Setup (Optional)

```bash
mysql -u root -p your_database_name < webapp/db/schema.sql
```

Creates six tables: `blog`, `blog_views`, `blog_likes`, `learn_subjects`, `learn_chapters`, `ip_location`.

Without a database the app runs in degraded mode: pages render from markdown files, and DB-only actions (views, likes, admin sync, analytics) answer `503 {"error":"Database not available"}`.

### 4. Start Development Server

```bash
task start          # next dev on http://localhost:3000
```

`task start` syncs content and starts one Next.js process that serves both pages and `/api/*`.

### 5. Sync Blog Posts & Tutorials

With a database configured:

1. Visit `http://localhost:3000/admin`
2. Log in with `ADMIN_USERNAME` / `ADMIN_PASSWORD`
3. Click **Sync Blogs** to ingest/update posts from `blogs/`
4. Click **Sync Learning** to ingest/update subjects/chapters from `tutorial/`

### Adding a blog post

Create one folder per post — the folder name is the post ID:

```
blogs/my-new-post/
├── blog.md          # frontmatter (title, excerpt, date, bannerImage, readTime, tags) + content
├── banner.png       # banner image (referenced by filename in `bannerImage:`)
└── diagram.png      # content images, referenced by bare filename: ![alt](diagram.png)
```

Bare image names are rewritten to `/api/blogs/{id}/images/{name}` at render time. Re-run **Sync Blogs** after adding/editing when using the database.

### 6. Local Production Test (`task test-prod`)

```bash
task test-prod            # build image + run standalone server on http://localhost:8081
task test-prod PORT=9000  # different port
```

1. `test-prod.dockerfile` is a multi-stage image: dependencies (`npm ci`), build (`npm run build`, which syncs the root markdown content and sets `BUILD_STANDALONE=1`), and a runtime stage that starts Next.js's standalone `server.js` as an unprivileged user.
2. Environment variables are passed at runtime with `--env-file webapp/.env` (never baked into the image). For MySQL running on the host, use `DB_HOST=host.containers.internal`.
3. Requires [Podman](https://podman.io/) and `webapp/.env` (copy from `webapp/.env.example`).

### Defensive Timeouts

- **MySQL query timeout** — `SET SESSION max_execution_time = 30000` (30 seconds) is executed on every connection in `webapp/src/lib/db.ts`.
- **Upstream fetch timeouts** — geolocation lookups and GitHub contribution fetches use explicit `AbortSignal.timeout()` caps.

---

## Deployment (Hostinger Node.js)

Hostinger runs the site as a Next.js app (`app_type: next`): it installs dependencies, runs `npm run build`, applies `output: "standalone"` itself, and starts the bundled server. No PHP, Apache rewrite rules, or FTP uploads are involved.

### hPanel settings

| Field            | Value                       |
|------------------|-----------------------------|
| Application type | `next`                      |
| Root directory   | `webapp`                    |
| Build command    | `build` (`npm run build`)   |
| Output directory | `.next`                     |
| Node.js version  | 22 (20+ supported; see `engines`) |
| Package manager  | npm (uses `webapp/package-lock.json`) |

Connect the GitHub repository to the Hostinger site once (hPanel → Websites → Add Website → Git repository) and pushes to `main` deploy automatically (Hostinger's push-to-deploy webhook).

### Environment variables on Hostinger

Set the same keys from `webapp/.env.example` under **hPanel → Websites → \<site\> → Environment variables**. Values are injected into both the build and runtime; SEO values (`SEO_*`, `APP_URL`) are read per request so changing them does not require code changes.

### Database on Hostinger

Create a MySQL database in hPanel and import `webapp/db/schema.sql`, then set `DB_HOST`, `DB_NAME`, `DB_USER`, `DB_PASS`, `ADMIN_USERNAME`, `ADMIN_PASSWORD`, `JWT_SECRET`.

### GitHub Actions

`.github/workflows/deploy.yml` runs on push to `main`:

1. **Build & verify** — `npm ci`, `npm run typecheck`, `npm run build` in `webapp/`.
2. **Deploy** — optionally triggers a Hostinger build of the pushed commit via the Hostinger CLI (`hostinger up --source git --domain <domain>`). This step runs only when the `HOSTINGER_API_TOKEN` secret is set; otherwise Hostinger's own push-to-deploy webhook performs the same build.

| Secret / Variable       | Description                                          |
|-------------------------|------------------------------------------------------|
| `HOSTINGER_API_TOKEN`   | (optional) Hostinger API token for triggering builds |
| `DEPLOY_DOMAIN` (variable) | Site domain, defaults to `shakeelansari.me`        |

Database/admin secrets live in Hostinger's environment variables, not in GitHub Actions, because the production build and runtime happen there.

---

## Features

- **Homepage** — GitHub profile card, contribution heatmap, language breakdown, streak/stat cards, project listing, work experience timeline
- **Stats page (`/stats`)** — Standalone GitHub stats view
- **Blog** — Markdown blog with pagination, syntax highlighting, Mermaid diagrams, view tracking (IP-deduped per 8-hour window), like toggle, Web Share API, tag-based related posts
- **Learn/Tutorials** — Multi-subject tutorial platform with chapters and thumbnails
- **Expo** — Project showcase with product detail pages from `products/`
- **Admin** — JWT-authenticated panel with rate limiting (5 attempts / 15 min / IP), blog and learn sync, analytics dashboard (views/likes by date/country, top blogs)
- **UI/UX** — Ant Design + Tailwind, persisted dark/light theme (`next-themes`), scroll-shrink toolbar, lazy image loading, responsive navigation, custom 404 page
- **SEO** — Next.js Metadata API with per-page `generateMetadata` (title, description, canonical, Open Graph/Twitter) and JSON-LD (`Person`, `BlogPosting`, `LearningResource`, `Product`), rendered on the server in the initial HTML; dynamic `/sitemap.xml` and `/robots.txt`; `noindex` on admin/404; nonce-based CSP and security headers via `middleware.ts`/`next.config.ts`
- **Content without a database** — pages fall back to markdown files; MySQL-only features degrade with `503`

## API Endpoints

| Method | Path                              | Description                              |
|--------|-----------------------------------|------------------------------------------|
| GET    | `/api/blogs`                      | Paginated blog list                      |
| GET    | `/api/blogs/{id}`                 | Single blog metadata                     |
| GET    | `/api/blogs/{id}/content`         | Blog markdown content                    |
| GET    | `/api/blogs/{id}/stats`           | Views, likes, liked status               |
| POST   | `/api/blogs/{id}/view`            | Record a view                            |
| POST   | `/api/blogs/{id}/like`            | Toggle like                              |
| GET    | `/api/blogs/{id}/related`         | Tag-overlap related posts ("Also read")  |
| GET    | `/api/blogs/{id}/images/{name}`   | Blog image asset (per-post folder)       |
| GET    | `/api/blogs/images/{name}`        | Retired shared image URLs (410)          |
| GET    | `/api/learn/subjects`             | List tutorial subjects                   |
| GET    | `/api/learn/subjects/{subjectId}/chapters` | List chapters for a subject     |
| GET    | `/api/learn/subjects/{subjectId}/chapters/{chapterId}/content` | Chapter markdown content |
| GET    | `/api/learn/images/{folder}/{name}` | Tutorial image asset (default thumbnail fallback) |
| GET    | `/api/products/{id}/content`      | Product detail page markdown content     |
| GET    | `/api/products/{id}/images/{name}`  | Product image asset                    |
| POST   | `/api/admin/login`                | Admin authentication (JWT)               |
| POST   | `/api/admin/sync-blogs`           | Sync blog markdown files to DB           |
| POST   | `/api/admin/sync-learn`           | Sync tutorial markdown files to DB       |
| POST   | `/api/admin/analytics`            | Blog analytics (optional `blog_id` filter) |
| GET    | `/api/github/contributions`       | GitHub contribution calendar proxy       |

## SEO & Customization

SEO is handled by Next.js's built-in Metadata API: root defaults and page templates in `webapp/src/app/layout.tsx`, per-route `generateMetadata` in each `page.tsx`, JSON-LD rendered as server components (with CSP nonce), plus `sitemap.ts` and `robots.ts`. There is no client-side head manager or crawler-only fallback markup.

Values resolve server-side in this order: `SEO_*` environment variable → `[{#SEO-...#}]` placeholder token in `webapp/src/data/seo.ts` → (for URLs) `APP_URL` fallback. The placeholders are kept intact in source so the CI substitution workflow still works if used.

### SEO Placeholders

| Placeholder | Purpose | Example Value |
|---|---|---|
| `[{#SEO-NAME#}]` | Full name (page titles, meta, JSON-LD) | `Shakeel Ansari` |
| `[{#SEO-TITLE#}]` | Job title / tagline | `Data, AI & Full-Stack Engineer` |
| `[{#SEO-DOMAIN#}]` | Domain name (without protocol) | `shakeelansari.me` |
| `[{#SEO-DESC#}]` | Meta description (long) | `Personal portfolio showcasing...` |
| `[{#SEO-DESC-SHORT#}]` | Short description | `Data, AI & Full-Stack Engineer. Portfolio, blogs, and projects.` |
| `[{#SEO-GITHUB-URL#}]` | Full GitHub profile URL | `https://github.com/shakeelansari63` |
| `[{#SEO-LINKEDIN-URL#}]` | Full LinkedIn profile URL | `https://www.linkedin.com/in/shakeelansari63/` |
| `[{#SEO-TWITTER-USER#}]` | Twitter/X username | `shakeelansari63` |
| `[{#SEO-AVATAR-URL#}]` | Avatar image URL (OG image) | `https://avatars.githubusercontent.com/shakeelansari63` |

Set the `SEO_*` values in `webapp/.env` locally and in Hostinger's environment variables in production. If you prefer not to use env vars, replacing the tokens in `webapp/src/data/seo.ts` also works.

### Static Data (edit directly)

| File | What to edit |
|---|---|
| `webapp/src/data/profile.ts` | GitHub username, social links, email, timezone |
| `webapp/src/data/settings.ts` | Feature toggles — `showExpo`, `showBlogs`, `showTutorial`, `themeColor` |
| `webapp/src/data/skills.ts` | Skills list |
| `webapp/src/data/work.ts` | Work experience / job history |
| `webapp/src/data/expo.ts` | Portfolio projects (name, description, URLs) |
| `webapp/public/favicon.svg` | SVG favicon |
| `webapp/src/app/layout.tsx` | Site-wide metadata defaults and fonts |

---

## ❤️ Credits

This work wouldn't be possible without the hard work of following repos' amazing owners.

- [`@ant-design/ant-design`](https://github.com/ant-design/ant-design)
- [`@said7388/github-portfolio`](https://github.com/said7388/github-portfolio)
- [`@vn7n24fzkq/github-profile-summary-cards`](https://github.com/vn7n24fzkq/github-profile-summary-cards)
- [`@anuraghazra/github-readme-stats`](https://github.com/anuraghazra/github-readme-stats)
- [`@denvercoder1/github-readme-streak-stats`](https://github.com/denvercoder1/github-readme-streak-stats)
- [`@rschristian/github-contribution-calendar-api`](https://github.com/rschristian/github-contribution-calendar-api)
- [`@cjosue15/ngx-heatmap-calendar`](https://github.com/cjosue15/ngx-heatmap-calendar)

Go ahead give them some stars as well.
