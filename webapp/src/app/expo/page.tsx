import type { Metadata } from "next";
import { notFound } from "next/navigation";
import ExpoPage from "@/views/ExpoPage";
import { buildMetadata, site } from "@/lib/seo";
import { settings } from "@/data/settings";

export function generateMetadata(): Metadata {
  const defaults = site();
  return buildMetadata({
    title: "Expo",
    description: `Projects and experiments by ${defaults.name}.`,
    path: "/expo",
  });
}

export default function ExpoRoute() {
  if (!settings.showExpo) notFound();

  return <ExpoPage />;
}
