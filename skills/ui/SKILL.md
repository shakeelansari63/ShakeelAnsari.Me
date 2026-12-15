# UI Development Skill

## Context
The app is a **Next.js 15 App Router** project in `webapp/` using **React 19**, **TypeScript**, **Ant Design (AntD) v5**, and **Tailwind CSS v3** utilities (Preflight disabled; AntD ships its own reset). No PrimeFlex/PrimeReact, no Redux, no class components, no `react-router`.

## Architecture Rules

### Server/Client split
- **Pages are Server Components** in `webapp/src/app/**/page.tsx`. They read content/data via server libs (`@/lib/blog`, `@/lib/learn`, `@/lib/content`) and pass serializable props to a client view in `webapp/src/views/`.
- Views and interactive components are Client Components: they start with `"use client"`.
- Do not add `fetch('/api/...')` calls in a page just to load its own initial data; call the server lib directly. Keep `/api/*` route handlers for browser interactions (pagination, stats, likes, admin) and external consumers.
- `webapp/scripts/sync-content.mjs` mirrors root `blogs/`, `products/`, `tutorial/` into `webapp/content/` (git-ignored) before `dev`/`build`; server code reads from `@/lib/content` helpers, never hardcodes paths.

### Routing & feature flags
- Routes: `/`, `/blog`, `/blog/[id]`, `/expo`, `/product/[id]`, `/learn`, `/learn/[subjectId]`, `/learn/[subjectId]/[chapterId]`, `/stats`, `/admin`, plus `not-found.tsx`.
- Feature flags in `webapp/src/data/settings.ts` (`showBlogs`, `showExpo`, `showTutorial`) gate routes via `notFound()` in the route files and hide toolbar items.
- Any new public route must also be included in `webapp/src/app/sitemap.ts` (and omitted/gated where appropriate).
- Navigation uses `next/navigation`: `useRouter().push(...)`, `usePathname()`, `<Link>` for crawlable links. Never import `react-router-dom`.

### SEO (Next.js Metadata API only)
- Page metadata lives in `generateMetadata()` exported from the server `page.tsx` (or `metadata` for static pages), built with `buildMetadata(...)` from `@/lib/seo`.
- Root defaults and `%s — Name` title template live in `webapp/src/app/layout.tsx`.
- Structured data is rendered as server JSON-LD through `@/components/seo/JsonLd` (adds the CSP nonce). Builders (`jsonLdPerson`, `jsonLdBlogPosting`, `jsonLdLearningResource`, `jsonLdProduct`) live in `@/lib/seo`.
- `sitemap.ts` and `robots.ts` are generated at `webapp/src/app/`. Admin and 404 pages are `noindex`.
- Do **not** reintroduce client-side head managers, hidden crawler fallback HTML, or `[{#SEO-...#}]` tokens outside `webapp/src/data/seo.ts`. Values resolve env-first (`SEO_*`) then placeholder token; `metadataBase` falls back to `APP_URL` when the token is unsubstituted.

### Component conventions
- Functional components with hooks only. Define a `Props` interface for each component.
- Styling: Tailwind utilities for layout/spacing, AntD components for UI widgets (`Card`, `Button`, `Skeleton`, `Drawer`, `Pagination`, `Modal`). Use CSS variables `var(--ant-color-text)` etc. and `var(--font-*)` for fonts; avoid new custom CSS when a utility works. SCSS modules are acceptable for component-specific animation (see `ToolBar.module.scss`).
- Theme: `@/context/ThemeContext` wraps `next-themes` with `attribute={["class","data-theme"]}` and exposes `{ theme, toggleTheme }`. `Providers` (`webapp/src/app/providers.tsx`) owns `ConfigProvider` tokens and dark/light algorithm. Never read/toggle `localStorage` directly for theme.
- Browser-only APIs (`localStorage`, `window`, `document`, `navigator`) must only run inside `useEffect` or event handlers — not during render. See `views/AdminPage.tsx` for the localStorage pattern.
- Server-only imports (`node:fs`, `node:path`, `mysql2`, `@/lib/db`, auth, etc.) must never be imported by client components. Keep them behind server libs and route handlers.
- `@ant-design/v5-patch-for-react-19` is imported once in `providers.tsx`; `AntdRegistry` wraps the app in `layout.tsx` for SSR style extraction. Do not remove either.
- Content rendering goes through `MarkdownRenderer` (react-markdown + remark-gfm, custom code blocks, mermaid, guitar tab/chord blocks, lazy images). Link renderer opens external links in a new tab with `noopener noreferrer`.
- Personal/static data lives in `webapp/src/data/*` — edit directly, no API needed.

### Security / headers
- `webapp/src/middleware.ts` sets a per-request nonce CSP (dev allows `unsafe-eval/inline`), canonical-host `www.` redirect when `SEO_DOMAIN` is configured, and forwards `x-nonce`.
- Static security headers (`X-Frame-Options`, `nosniff`, `Referrer-Policy`, `Permissions-Policy`, HSTS in prod) live in `next.config.ts`.

### Performance
- Keep client views small; heavy libs (Recharts, Mermaid) should stay in client components/lazy imports. Server-render initial content (blog list/page, article markdown, learn lists, product content) so crawlers and first paint get full HTML.
- Images inside markdown use `LazyImage`; external GitHub API calls from the browser are fine for profile/projects/stats.

### Checks
- `npm run typecheck` and `npm run build` in `webapp/`; `npm run dev` starts the single dev server (content sync + next dev).
