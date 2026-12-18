# UI Development Skill

## Context
This is a **React 18 SPA** with **TypeScript**, **Vite**, **Ant Design (AntD) v5**, and **Tailwind CSS v3** utilities. No PrimeFlex/PrimeReact. No Redux. No class components.

## Architecture Rules

### Routing & Code Splitting
- Routes are defined in `ui/src/App.tsx` using `react-router-dom` v7 (`BrowserRouter`).
- **All pages except `MainPage` must use `React.lazy()` + `Suspense`** with `Spin` or `Skeleton` fallback:
  ```tsx
  const BlogPage = React.lazy(() => import('./pages/BlogPage'));
  ```
- Route visibility is gated by feature flags from `ui/src/data/settings.ts`:
  - `settings.showBlogs` → `/blog`, `/blog/:id`
  - `settings.showExpo` → `/expo`, `/product/:id`
  - `settings.showTutorial` → `/learn`, `/learn/:subjectId`, `/learn/:subjectId/:chapterId`
- Use `historyApiFallback: true` in `vite.config.js` for SPA fallback (already configured).
- Catch-all `*` route renders `NotFoundPage`.

### Component Conventions
- **Functional components only** with hooks. No class components.
- Define an interface for component props (named `Props` or `{ComponentName}Props`).
- Use `useState` + `useEffect` for state management — no Redux, Zustand, or Context API for global state.
- API calls use `.then()` pattern inside `useEffect`, not async/await in effects. Loading tracked with boolean state:
  ```tsx
  const [loading, setLoading] = useState(true);
  const [data, setData] = useState<Type | null>(null);

  useEffect(() => {
      apiFunction()
          .then(setData)
          .finally(() => setLoading(false));
  }, []);
  ```
- **Tutorial reader navigation:** `ChapterReaderPage` renders `components/Learn/ChapterNavigation.tsx` directly above `<PageFooter />`. It takes `prev`/`next` from the chapter content response and shows one row with the two chapters pushed to opposite corners (`justify-between`), using `DoubleLeftOutlined` / `DoubleRightOutlined`, `Button type="text"`, and `line-clamp-2` on titles so long names never stretch the row. Button colour must stay `var(--ant-color-primary)`, the same value as the page's "Back to Subject" button. The reader passes `style={{ marginTop: 8, paddingTop: 0 }}` to `PageFooter` so the default `mt-8 pt-6` spacing does not leave a large gap under the navigation (`PageFooter` accepts an inline `style` override). It renders nothing when both neighbours are `null`; navigating inside the same page must reset `loading`/`notFound` before refetching.
- Every API call must be wrapped in try/catch and return safe fallback values on failure.

### Styling Rules
- **Use Tailwind CSS utilities FIRST** for layouts and styling (`tailwind.config.js` content covers `index.html` + `src/**/*.{ts,tsx}`):
  - Flex/Grid: `flex`, `flex-col`, `items-center`, `justify-between`, `flex-wrap`, `grid`, `col-span-*`
  - Spacing: `m-*`, `mt/mb/ml/mr/mx/my-*`, `p-*`, `px/py-*`, `gap-*`, `space-y-*`
  - Typography: `text-sm/base/lg/xl/2xl/3xl`, `font-bold`, `text-center`, `line-clamp-2`, `truncate`
  - Display/responsive: `block`, `hidden`, `md:`/`lg:` variants
- **Tailwind Preflight is DISABLED** (`corePlugins.preflight: false`) — AntD ships its own reset. Do not re-enable it.
- **Use Ant Design ConfigProvider theme tokens** for consistent design (colors, spacing, border-radius, etc.)
- **Use custom SCSS (`App.scss`) ONLY when Tailwind utilities cannot achieve the desired effect** (animations, keyframes, complex selectors, deep overrides).
- **Inline styles ONLY for:**
  - Dynamic values (e.g., `style={{ width: `${percent}%` }}`)
  - Component prop style overrides (e.g., `style={{ borderRadius: '8px' }}`)
  - Theme-driven colors (e.g., `settings.themeColor`, `isLight ? ... : ...`), since AntD CSS vars are not enabled
- **No PrimeFlex / PrimeReact** — never use or reintroduce them.
- **Use Ant Design Icons** from `@ant-design/icons` — never use other icon libraries.

### Ant Design Component Patterns
| Component | Usage Pattern |
|-----------|--------------|
| Button | `<Button type="primary" danger={false} htmlType="button" />` |
| Card | `<Card hoverable className="h-100" style={{ borderRadius: 12 }} />` |
| Layout | `<Layout><Sider /><Layout><Header /><Content /><Footer /></Layout></Layout>` |
| Skeleton | `<Skeleton active avatar paragraph={{ rows: 3 }} />` |
| Tag | `<Tag color="blue">React</Tag>` |
| Drawer | `<Drawer open={open} onClose={handler} placement="right" width={500} />` |
| Input | `<Input value={val} onChange={e => setVal(e.target.value)} allowClear />` |
| Input.Password | `<Input.Password value={val} onChange={e => setVal(e.target.value)} />` |
| message / notification | `message.success('Done')` / `notification.open({ message: 'Title', description: '...' })` |
| Table | `<Table columns={columns} dataSource={data} rowKey="id" pagination={{ pageSize: 10 }} />` |
| Modal | `<Modal open={open} onOk={handleOk} onCancel={handleCancel} title="Title" />` |
| Select | `<Select options={options} placeholder="Select" allowClear />` |
| Avatar | `<Avatar src={url} alt="Name" shape="circle" size="large" />` |
| Breadcrumb | `<Breadcrumb items={items} />` |
| Pagination | `<Pagination total={total} pageSize={10} showSizeChanger />` |

### TypeScript Models (`ui/src/models/types.ts`)
All API response types are defined here. Key interfaces:
- `BlogPost` — id, title, excerpt, content?, date, readTime, tags, bannerImage?, views, likes
- `LearnSubject` — id, title, folder, sort_order, thumbnail
- `LearnChapter` — id, chapter_id, title, sort_order
- `ChapterContent` / `ChapterLink` (in `services/api.ts`) — chapter `title`, rendered `content`, and `prev`/`next` `{ chapter_id, title } | null` for the reader navigation bar
- `AnalyticsData` — viewsByDate, likesByDate, viewsByCountry, likesByCountry, topBlogs, etc.
- `GitProfile` — avatar_url, bio, company, location, followers, following, public_repos, hireable, name, login, html_url
- `GitProject` — id, name, description, html_url, stargazers_count, language, fork
- `ExpoProject` — title, description, techStack, githubUrl, liveUrl, image?
- `WorkExperience` — company, roles[{title, period, description?}]

### API Service Layer (`ui/src/services/api.ts`)
- All API paths are relative (`/api/blogs`, `/api/learn/subjects`, etc.) — never hardcode full URLs.
- Every function is a `fetch` wrapper with try/catch returning typed fallback (empty array, null, etc.).
- Each function has a typed return matching its API response.
- Use `fetch` directly — no Axios or other HTTP libraries.

### SEO / Head Management (`react-helmet-async`)
- The app uses `react-helmet-async` for per-page `<title>`, meta tags (OG, Twitter, description), and robots directives **during client-side navigation**.
- **Production initial HTML** is server-rendered per-URL by `api/public/page.php` (root `.htaccess` rewrites non-file GETs to it). Crawlers that don't execute JS receive a unique server `<head>` (title, description, canonical, OG/Twitter, JSON-LD) **and a server-rendered `<main class="seo-fallback">` body** from the API content sources. React mounts over that body and Helmet takes over during client navigation — keep client and server titles consistent (both `${title} — ${seo.name}`).
- The fallback body is built by `api/src/seo-content.php` from the same DB/markdown sources as the API. Any new public route must be reflected in three places: `App.tsx`, `page.php`, and `seoFallbackBody()`.
- The fallback is hidden pre-paint by `ui/public/seo-fallback.js` + the `html.seo-js .seo-fallback { display: none; }` rule in `ui/index.html`. The script runs in `<head>` before `<body>` is parsed, paints the saved/system theme background, and removes `seo-js` after 6s if React never mounted. No-JS clients never get `seo-js`, so they still see the fallback. Do not hide `.seo-fallback` unconditionally.
- `main.tsx` must keep `createRoot(...).render(...)`. Do **not** switch to `hydrateRoot` unless real SSR is implemented — the server fallback is semantic HTML, not React's component output, so hydration would fail.
- **Use `SeoHead`, not raw `<Helmet>`.** Every page renders exactly one `<SeoHead ... />` from `ui/src/components/shared/SeoHead.tsx`. It emits the full tag set (title, description, robots, canonical, OG, Twitter, optional keywords). `seoHead()` in `api/src/seo-helpers.php` emits the same tags with `data-rh="true"`, so `react-helmet-async` adopts/replaces them on mount instead of appending a duplicate set.
- **JSON-LD comes from the API.** `SeoHead` accepts `jsonLd` and renders `<script type="application/ld+json">` (escaping `<` to `\u003c`). Content pages pass the `jsonLd` field from `fetchBlogPost()`, `fetchProductContent()`, or `fetchChapterContent()`; `MainPage` builds the small `Person` object locally. Do not duplicate the `BlogPosting`/`Product`/`LearningResource` builders in TypeScript — the server is the source of truth.
- The server JSON-LD script has `data-rh="true"`, so Helmet replaces/removes it during navigation; pages without JSON-LD render no script, which removes the previous route's script.
- **Setup:** `main.tsx` wraps the app in `<HelmetProvider>`.
- **Config:** Placeholder values live in `ui/src/data/seo.ts` mirroring the `[{#SEO-*#}]` tokens that CI/CD replaces at build time.
  - Import `seo` from `"../data/seo"` and use `seo.name`, `seo.domain`, etc. — never hardcode these values.
- **Pattern:**
  ```tsx
  import SeoHead from "../components/shared/SeoHead";
  import { seo } from "../data/seo";

  <SeoHead
    title={`Page — ${seo.name}`}
    description="..."
  />
  ```
- For pages with dynamic data (e.g. `BlogReaderPage`), compute the values reactively and pass them:
  ```tsx
  const metaTitle = post ? `${post.title} — ${seo.name}` : `Blog — ${seo.name}`;

  <SeoHead
    title={metaTitle}
    description={post?.excerpt || seo.description}
    type="article"
    image={post?.bannerImage}
  />
  ```
- `ProductPage` passes `type="product"`, `image={image}`, and `keywords={tags.join(', ')}`; `SeoHead` makes relative `/api/...` images absolute and matches the server's `og:image`/`twitter:image`. Keep the title format `${title} — ${seo.name}` identical to `page.php`.
- Pass `robots="noindex, nofollow"` for `/admin`; `SeoHead` overrides the default `index, follow`.
- **Do NOT** use `document.title = ...` directly — `SeoHead` handles it.
- **Do NOT** render `<Helmet>` directly in pages — use `<SeoHead>`; it is the single source of client head tags.
- The `[{#SEO-*#}]` placeholders in `ui/index.html` remain as the build template for `page.php`; `page.php` overrides the head at runtime from `api/.env` `SEO_*` vars.

### Static Data Layer (`ui/src/data/`)
These files are intentionally static (no API calls):
- `profile.ts` — central user profile object re-exporting skills, work, expo, social links.
- `settings.ts` — feature toggles `{ showExpo, showBlogs, showTutorial }`.
- `skills.ts` — string array of skill names.
- `work.ts` — work experience timeline entries.
- `expo.ts` — portfolio project entries.
- `seo.ts` — SEO placeholder values (`[{#SEO-*#}]` tokens).
- **Do NOT create API endpoints for these** — they are intentionally client-side only.

### Markdown Rendering
- `MarkdownRenderer` wraps `react-markdown` with `remark-gfm`.
- **Headerless tables:** GFM tables always render a header row. To place images/links side by side without a visible header, use truly empty header cells (`| | |`) — `App.scss` hides `thead` when every `<th>` is empty (`thead:has(> tr > th:empty):not(:has(> tr > th:not(:empty)))`) and removes the final row's grey bottom border. Do not use `&nbsp;` in those cells, since `th:empty` will not match it. Tables with real captions keep their border.
  ```markdown
  | | |
  |:-:|:-:|
  | ![One](images/one.png) | ![Two](images/two.png) |
  ```
- Markdown images render through `LazyImage`, whose outer wrapper is a block `<div>`. Two images in the same Markdown paragraph therefore stack vertically; use the headerless-table pattern above for side-by-side images.
- Code blocks use `react-syntax-highlighter` with PrismLight (registered languages: tsx, typescript, python, sql, bash, json, yaml, php, go, scala).
- Mermaid diagrams detected via `language-mermaid` code class → rendered with `MermaidRenderer`.
- **Custom guitar fences** detected in `MarkdownRenderer` before `CodeBlock` (the fence regex is `language-([\w-]+)`, hyphens included). Parsers live in `ui/src/services/guitar.ts`; components are `GuitarTab` / `GuitarChord`. Both degrade to a raw-text fallback on malformed input. They receive `isLight` and use `getGuitarPalette(isLight)` for explicit colours — AntD CSS variables are not enabled, so do **not** use `var(--ant-color-*)` in these components.
  - `guitar-tab` — six tablature lines labelled `e B G D A E` (top → bottom), em-dash (`—`) filler for empty strings, optional lyric line above.
    ````markdown
    ```guitar-tab
    lyrics: Happy Birthday To You
    tabs: e(0), e(0), e(2), e(0), |, e(5), e(4), |
    ```
    ````
    Comma-separated steps run left → right. Each step is `String(label)` where the label is rendered verbatim (`0`, `12`, `5/7`, `5h7`, `7b9`, `x`). A single string can hold several sequential notes: `e(0, 2, 4)` expands to `e(0), e(2), e(4)`. Join simultaneous notes on different strings with `+` (`G(5)+D(5)`); every note in a `+` group must have exactly one label, so `e(0, 2)+B(3)` is rejected. Use `-` for an empty column and `|` for a bar line. A `-` or `_` label inside a string's label list inserts a delay (partial gap): `e(4, 5, -, 6)` renders a slightly wider pause between 5 and 6; delays are not allowed inside `+` groups. One fence = one lyric/tab system; stack fences for a longer song.
    Colour coding: `buildTabLines` returns tokenised `rows` (`string` / `note` / `plain` tokens) and `GuitarTab` paints `string` and `note` tokens with `palette.strings[string]` at `fontWeight: 600` — `e` red, `B` orange, `G` yellow, `D` green, `A` blue, `E` purple. Bars and filler stay `plain` (`palette.text`, normal weight) so the labels stand out. The lyric line above the tab uses `palette.lyrics`, the same orange as Markdown `**bold**` (`#ea580c` light / `#fdba74` dark) — keep those two values in sync. Light theme uses darker shades (`#dc2626`, `#c2410c`, `#a16207`, `#15803d`, `#1d4ed8`, `#7e22ce`); dark theme uses brighter ones (`#f87171`, `#fb923c`, `#facc15`, `#4ade80`, `#60a5fa`, `#c084fc`). The `pre` is monospace, so the 600 weight keeps every glyph at the same advance width and the columns stay aligned.
    Layout: `FILLER = '—'` fills empty cells. Every note cell reserves one space on each side of the label (`— 0 —`), so the filler never touches the fret number; consecutive em dashes meet across cell boundaries and read as one continuous string. `|` cells keep the filler tight. Cell width is `max(4, longestLabel + 2)` characters, so rows always have equal length. A `delay` step emits `FILLER.repeat(max(1, floor(cellWidth / 2)))` on every row — a partial gap smaller than the full-cell `rest`. The `pre` uses `lineHeight: 0.9` so the six lines pack tightly — consecutive `|` glyphs touch vertically by design, while the fret numbers and the left-hand string labels keep a small vertical gap. Ant Design's reset includes `pre { overflow: auto }`, which silently turns the tab `<pre>` into its own scroll box (it scrolls 1–2px vertically because of the tight line-height while the lyric line stays still); always set `overflow: 'visible'` on the tab `<pre>` so the panel wrapper is the only scroll owner. The wrapper sets `overflowX: 'auto'` **and** `overflowY: 'hidden'` explicitly: `overflow-x: auto` alone makes the `visible` overflow-y compute to `auto`, and Chrome counts the tight line-height's glyph ink as overflow, adding a stray vertical scrollbar. The panel's `0.85rem` padding absorbs the ink overshoot, so nothing is clipped. Keep the plain `lines` array in sync — it is the uncoloured fallback used by tests.
  - `guitar-chord` — lyrics with chords placed above the following syllable. No character counting. Uses the same panel (`palette.panelBg` / `panelBorder`) and accent (`palette.lyrics`) as `guitar-tab`, with chord names at weight 700 in the orange accent and lyric text in `palette.text`; a fence with no markers renders as orange lyric text.
    ````markdown
    ```guitar-chord
    lyrics: [G]Dekhu Tujhe Main [Em]Ya [C]Dekhun
    ```
    ````
    Chord names may be anything (`G`, `Em`, `Am7`, `C#m7`, `G/B`). Consecutive markers (`[C][G]text`) merge into one position. A fence without markers renders as plain lyrics. Segments carry no injected margin — the lyric text's own whitespace provides spacing — so a marker may split a word (`naz[C]aara`) without showing a gap inside it. A fence with chords but no lyric characters at all (instrumental, e.g. `[G] [Em] [C] [D]`) renders as a single spaced chord row. In a fence that does contain lyrics, a trailing marker such as `Happy Birthday[C]` renders a non-breaking space in the lyric row so the chord stays on the chord row instead of dropping to the second line.

- Images rendered via `LazyImage` (lazy loading + skeleton + fade-in).
- Tables, blockquotes, and headings use custom styled components.

### Performance Constraints
- Keep third-party additions separate or lazy-loaded — do not bloat the main vendor bundle.
- Route elements must be `React.lazy()` wrapped (except MainPage).
- Images should use lazy loading (`LazyImage` component).
- Use Ant Design's tree-shaking imports (import from `antd/es/...` or `antd/lib/...`) for smaller bundles.

### Critical Guardrails
- ❌ **Never modify `[{#SEO-*#}]` placeholders** in `ui/index.html` or anywhere in source. These are replaced by CI/CD pipeline.
- ❌ **No `document.title = ...`** — use `<Helmet>` from `react-helmet-async` instead.
- ❌ **No manual `document.createElement('meta')`** — use `<Helmet>` with `<meta>` children.
- ❌ **No PrimeFlex / PrimeReact** — use Tailwind utilities + Ant Design components.
- ❌ **No Tailwind Preflight** — keep `corePlugins.preflight: false` (AntD owns the reset).
- ❌ **No Redux/Zustand** — use local state with hooks.
- ❌ **No class components** — use functional components with hooks.
- ❌ **No hardcoded backend URLs** — always use relative paths `/api/*`.
- ❌ **No Axios** — use native `fetch`.
- ❌ **No other icon libraries** — use `@ant-design/icons` only.

(End of file)