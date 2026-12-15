"use client";

import { createContext, useContext, type ReactNode } from "react";
import type { SiteInfo } from "../lib/seo";

/**
 * Client-side view of the resolved SEO values.
 *
 * Server components get `site()` from `lib/seo`, but client components cannot
 * read non-public server env vars. The root layout resolves the values once
 * and passes them down through this context, so UI text (e.g. the footer
 * domain) shows the real value instead of the `[{#SEO-DOMAIN#}]` placeholder.
 */
const SeoContext = createContext<SiteInfo | null>(null);

export function SeoProvider({
  value,
  children,
}: {
  value: SiteInfo;
  children: ReactNode;
}) {
  return <SeoContext.Provider value={value}>{children}</SeoContext.Provider>;
}

export function useSeo(): SiteInfo {
  const context = useContext(SeoContext);
  if (!context) {
    throw new Error("useSeo must be used within a SeoProvider");
  }
  return context;
}
