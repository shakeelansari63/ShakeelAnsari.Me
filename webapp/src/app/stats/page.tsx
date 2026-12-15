import type { Metadata } from "next";
import StatsPage from "@/views/StatsPage";
import { buildMetadata, site } from "@/lib/seo";

export function generateMetadata(): Metadata {
  return buildMetadata({
    title: "Stats",
    description: `GitHub Stats of ${site().name}`,
    path: "/stats",
    robots: "noindex, follow",
  });
}

export default function StatsRoute() {
  return <StatsPage />;
}
