# CI/CD & Deployment Skill

## Context
The site is deployed to **Hostinger Node.js hosting** as a Next.js app (`app_type: next`). Hostinger installs dependencies, runs `npm run build` with `output: "standalone"` forced, and starts the bundled server. There is no PHP/Apache/FTP deployment anymore.

## Repository layout relevant to CI
```
webapp/                     # Next.js app root (Hostinger "root directory")
├── package.json / package-lock.json
├── next.config.ts          # MUST export a plain object (Hostinger wraps it)
├── scripts/sync-content.mjs # copies ../blogs, ../products, ../tutorial -> webapp/content
├── db/schema.sql           # MySQL schema (import in hPanel)
├── .env.example            # env template (never commit .env)
└── src/...
blogs/, products/, tutorial/ # authored markdown content at repo root
test-prod.dockerfile        # multi-stage Node image mirroring Hostinger build
Taskfile.yaml               # task setup/start/build/typecheck/test-prod
.github/workflows/deploy.yml
```

## GitHub Actions (`.github/workflows/deploy.yml`)
- Triggers on push to `main` and `workflow_dispatch`.
- Job `build`: Node 22, `npm ci` in `webapp/`, `npm run typecheck`, `npm run build`. `npm run build` runs `scripts/sync-content.mjs` first, so the root markdown dirs must remain in the repo.
- Job `deploy`: if the `HOSTINGER_API_TOKEN` secret is present, installs the Hostinger CLI and runs:
  `hostinger up --source git --domain "$DEPLOY_DOMAIN" --yes --format json`
  which triggers a Hostinger build of the pushed commit and waits for it. Without the token the step is skipped; Hostinger's connected-Git push-to-deploy webhook performs the build.
- SEO values are plain `env` entries in the workflow (kept in sync with Hostinger env vars). The same keys must also be configured on the Hostinger site under **Environment variables**, because build + runtime happen there. `webapp/src/data/seo.ts` keeps `[{#SEO-...#}]` placeholders as fallbacks; don't replace the tokens with static strings.
- Database/admin secrets (`DB_*`, `ADMIN_*`, `JWT_SECRET`) live in Hostinger environment variables, not in GitHub Actions.

## Hostinger setup notes
- Framework/application type: `next`; Root directory: `webapp`; Build command: `build`; Output directory: `.next`; Node 20+ (22 recommended, matches `engines`).
- Hostinger rewrites/wraps `next.config.ts` to add `output: "standalone"`. **Keep `next.config.ts` exporting a plain object** — a function config loses settings and fails with "Next.js build produced no standalone server or static output". Supported config filenames: `next.config.js|mjs|ts|mts` in that precedence.
- Env vars set in hPanel are injected at both build and runtime.
- `outputFileTracingIncludes: { "/**": ["./content/**/*"] }` in `next.config.ts` ensures markdown content is present in the standalone bundle. `scripts/sync-content.mjs` supports `CONTENT_SOURCE_DIR` for container builds.
- 15-minute build limit on Hostinger; keep the build lean.

## Docker test image (`test-prod.dockerfile` / `task test-prod`)
- Multi-stage: `node:22-alpine` deps (`npm ci`) → build (copies `webapp/` + `blogs/products/tutorial` to `/content`, sets `CONTENT_SOURCE_DIR=/content` and `BUILD_STANDALONE=1`, runs `npm run build`) → runtime running `.next/standalone/server.js` as non-root on port 3000.
- Static assets copied to `./.next/static`, `public/` copied too; standalone output contains the traced `content/`.
- Env is passed at runtime via `--env-file webapp/.env` (not baked in). Use `DB_HOST=host.containers.internal` for host MySQL.
- `Taskfile.yaml` wraps everything with `PODMAN="env -u LD_LIBRARY_PATH podman"` to avoid the Flatpak Zed `LD_LIBRARY_PATH` issue on this machine. Tasks: `setup`/`deps`, `start`/`dev`, `build`, `typecheck`, `test-prod`, `test-prod-image`.

## Guardrails
- Do not commit `webapp/.env`, `webapp/content/`, `.next/`, or `node_modules/` (ignored in `webapp/.gitignore`; `.dockerignore` keeps the image context lean).
- Canonical `www.` → bare-domain redirect is handled in `webapp/src/middleware.ts` using `SEO_DOMAIN` (skipped if the placeholder is unsubstituted); security headers live in `next.config.ts`.
- Dynamic `robots.txt` and `sitemap.xml` come from `app/robots.ts` and `app/sitemap.ts`; no static copies in `public/`.
