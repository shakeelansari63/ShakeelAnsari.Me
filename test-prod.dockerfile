# syntax=docker/dockerfile:1
#
# Local production-parity image (used by `task test-prod`).
#
# Everything is built inside the image, the same way Hostinger builds the app:
# `npm ci` -> `npm run build` -> run Next.js in its standalone server mode.
# Nothing is compiled or assembled on the host.
#
# Environment variables are NOT baked in. Pass them at runtime, e.g.
#
#   podman run --rm -p 8081:3000 --env-file webapp/.env test-portfolio-prod
#
# MySQL is reachable from the container as `host.containers.internal`
# (podman) or `host.docker.internal` (docker) instead of `localhost`.

# ---- Stage 1: dependencies (cached on the lockfile) ----
FROM docker.io/library/node:22-alpine AS deps
WORKDIR /app
COPY webapp/package.json webapp/package-lock.json ./
RUN npm ci

# ---- Stage 2: build the Next.js app ----
FROM docker.io/library/node:22-alpine AS build
WORKDIR /app
ENV NEXT_TELEMETRY_DISABLED=1

COPY --from=deps /app/node_modules ./node_modules
COPY webapp/ ./

# Markdown content is authored at the repo root and mirrored into
# `webapp/content` by scripts/sync-content.mjs during `npm run build`.
COPY blogs /content/blogs
COPY products /content/products
COPY tutorial /content/tutorial
ENV CONTENT_SOURCE_DIR=/content

# Hostinger forces `output: "standalone"`; opt in here so the image ships the
# same artifact.
ENV BUILD_STANDALONE=1
RUN npm run build

# ---- Stage 3: runtime (standalone server, unprivileged user) ----
FROM docker.io/library/node:22-alpine AS runtime
WORKDIR /app
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    PORT=3000 \
    HOSTNAME=0.0.0.0

RUN addgroup -S nodeapp && adduser -S -G nodeapp nodeapp

# `standalone/` already contains server.js, the traced node_modules and
# `content/` (via outputFileTracingIncludes); static assets are not traced.
COPY --from=build --chown=nodeapp:nodeapp /app/.next/standalone ./
COPY --from=build --chown=nodeapp:nodeapp /app/.next/static ./.next/static
COPY --from=build --chown=nodeapp:nodeapp /app/public ./public

USER nodeapp
EXPOSE 3000

CMD ["node", "server.js"]
